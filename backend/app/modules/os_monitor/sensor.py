"""Host OS telemetry and host-local detection rules.

This module owns what used to live inline in main.py. It reports what it can
actually see and lowers its own confidence when OS permissions hide data, so
that fusion can discount an incomplete view instead of treating silence as
reassurance.
"""

from __future__ import annotations

import os
import platform
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from ... import config
from ...ml.telemetry_anomaly import score_anomaly
from ...ml.telemetry_features import build_os_features
from ...schema import Finding, ModuleSignal

# psutil raises AccessDenied per-item on Windows when the caller does not hold
# SeDebugPrivilege. Tracked rather than swallowed so the API can be honest about
# collection coverage.
COLLECTION_NOTES: dict[str, str] = {}


def reset_notes() -> None:
    COLLECTION_NOTES.clear()


def _notes(message: str) -> None:
    if message not in COLLECTION_NOTES:
        COLLECTION_NOTES[message] = message


def virtual_memory() -> psutil.svmem:
    return psutil.virtual_memory()


def disk_usage() -> psutil._common.diskusage:
    return psutil.disk_usage(str(Path.home().anchor or "/"))


def collect_processes(limit: int = 100) -> dict[str, Any]:
    """Processes visible to the current user, sorted by resident memory."""
    limit = max(1, min(limit, 300))
    items: list[dict[str, Any]] = []
    denied = 0
    for proc in psutil.process_iter(
        ["pid", "name", "username", "memory_info", "status", "create_time"]
    ):
        try:
            info = proc.info
            mem = info.get("memory_info")
            items.append(
                {
                    "pid": info.get("pid"),
                    "name": info.get("name") or "Unknown",
                    "username": info.get("username") or "Unavailable",
                    "memory_mb": round(mem.rss / (1024 ** 2), 1) if mem else 0.0,
                    "status": info.get("status") or "unknown",
                    "created_at": (
                        datetime.fromtimestamp(info["create_time"], timezone.utc).isoformat()
                        if info.get("create_time")
                        else None
                    ),
                }
            )
        except psutil.AccessDenied:
            denied += 1
            continue
        except (psutil.NoSuchProcess, psutil.ZombieProcess, OSError):
            continue
    if denied:
        _notes(
            f"{denied} process entries were hidden by OS permissions; the process list is partial."
        )
    items.sort(key=lambda x: x["memory_mb"], reverse=True)
    return {
        "items": items[:limit],
        "count": len(items),
        "hidden_by_permissions": denied,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def collect_listeners() -> dict[str, Any]:
    """Local TCP sockets in the LISTEN state."""
    items: list[dict[str, Any]] = []
    denied = 0
    try:
        connections = psutil.net_connections(kind="inet")
    except (psutil.AccessDenied, OSError):
        _notes(
            "Socket enumeration was denied by the OS. Listening-port evidence is incomplete."
        )
        return {
            "items": items,
            "count": 0,
            "hidden_by_permissions": None,
            "collection_blocked": True,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    for conn in connections:
        if conn.status != psutil.CONN_LISTEN or not conn.laddr:
            continue
        pid = conn.pid
        name = "Unknown / access restricted"
        if pid:
            try:
                name = psutil.Process(pid).name()
            except psutil.AccessDenied:
                denied += 1
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                pass
        items.append(
            {
                "ip": conn.laddr.ip,
                "port": conn.laddr.port,
                "pid": pid,
                "process": name,
                "protocol": "TCP",
                "note": "Listening socket; context is needed to determine whether it is risky.",
            }
        )
    if denied:
        _notes(
            f"{denied} listening sockets could not be attributed to a process name."
        )
    items.sort(key=lambda x: x["port"])
    return {
        "items": items,
        "count": len(items),
        "hidden_by_permissions": denied,
        "collection_blocked": False,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def collect_overview() -> dict[str, Any]:
    vm = virtual_memory()
    disk = disk_usage()
    try:
        cpu = psutil.cpu_percent(interval=0.15)
    except Exception:
        cpu = 0.0
        _notes("CPU sampling failed; CPU utilisation is reported as 0.0, not as a low reading.")
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_percent": round(cpu, 1),
        "memory_percent": round(vm.percent, 1),
        "memory_used_gb": round((vm.total - vm.available) / (1024 ** 3), 2),
        "memory_total_gb": round(vm.total / (1024 ** 3), 2),
        "disk_percent": round(disk.percent, 1),
        "process_count": len(psutil.pids()),
        "boot_time": datetime.fromtimestamp(psutil.boot_time(), timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "collection_notes": list(COLLECTION_NOTES.values()),
    }


def _is_wildcard(ip: str) -> bool:
    return ip in {"0.0.0.0", "::", "*"}


def analyse(listeners: dict[str, Any] | None = None) -> ModuleSignal:
    """Run host-local rules and return a signal. Never writes an incident."""
    if listeners is None:
        listeners = collect_listeners()

    overview = collect_overview()
    findings: list[Finding] = []
    notes: list[str] = []

    cpu = overview["cpu_percent"]
    if cpu >= config.OS_CPU_ALERT_PERCENT:
        findings.append(
            Finding(
                rule_id="OS.CPU.SUSTAINED_HIGH",
                title="Sustained high CPU utilisation",
                detail=(
                    "A high CPU sample alone is not evidence of compromise; cryptomining "
                    "is one of several explanations. Review the owning process and compare "
                    "against a known baseline before escalating."
                ),
                observation={
                    "cpu_percent": cpu,
                    "threshold": config.OS_CPU_ALERT_PERCENT,
                    "sample_window_seconds": 0.15,
                },
                weight=0.55,
            )
        )

    mem = overview["memory_percent"]
    if mem >= config.OS_MEMORY_ALERT_PERCENT:
        findings.append(
            Finding(
                rule_id="OS.MEMORY.PRESSURE",
                title="Memory pressure near exhaustion",
                detail="Commonly caused by legitimate workloads. Relevant to detection mainly "
                "as it can mask other signals or indicate injected memory.",
                observation={
                    "memory_percent": mem,
                    "threshold": config.OS_MEMORY_ALERT_PERCENT,
                },
                weight=0.5,
            )
        )

    disk = overview["disk_percent"]
    if disk >= config.OS_DISK_ALERT_PERCENT:
        findings.append(
            Finding(
                rule_id="OS.DISK.NEAR_FULL",
                title="System volume nearly full",
                detail="Usual causes are logs, updates, or caches. Relevant to detection mainly "
                "because it can block logging of other events.",
                observation={
                    "disk_percent": disk,
                    "threshold": config.OS_DISK_ALERT_PERCENT,
                },
                weight=0.35,
            )
        )

    if listeners.get("collection_blocked"):
        notes.append(
            "Socket enumeration was denied, so no exposed-bind rule could be evaluated. "
            "Absence of findings here does not mean absence of exposed services."
        )

    for entry in listeners.get("items", []):
        port = entry["port"]
        ip = entry["ip"]
        if _is_wildcard(ip) and port in config.OS_EXPOSED_BIND_PORTS:
            severe = port in (445, 3389, 23)
            findings.append(
                Finding(
                    rule_id="OS.BIND.WILDCARD_EXPOSED_PORT",
                    title=f"Service bound to every interface on port {port}",
                    detail="A wildcard bind on an administrative or file-sharing port reaches the "
                    "network rather than only this machine. Frequently intended, so this is "
                    "corroboration-grade context, not an attack indicator.",
                    observation={
                        "port": port,
                        "bind_address": ip,
                        "process": entry["process"],
                        "pid": entry["pid"],
                        "service_class": "administrative" if severe else "common",
                    },
                    weight=0.75 if severe else 0.45,
                )
            )

        proc_name = (entry.get("process") or "").lower()
        stem = proc_name.removesuffix(".exe")
        if stem in config.OS_PROCESS_NAME_DENYLIST:
            findings.append(
                Finding(
                    rule_id="OS.PROCESS.DENYLISTED_CREDENTIAL_TOOL",
                    title=f"Process name matches a known credential-access tool: {entry['process']}",
                    detail="Names alone are trivially renamed by an attacker, so a name match is "
                    "weak evidence and normally needs corroboration from another module.",
                    observation={
                        "process": entry["process"],
                        "pid": entry["pid"],
                        "port": port,
                        "match_type": "process_name_only",
                    },
                    weight=0.9,
                )
            )
        elif (
            stem in config.OS_SYSTEM_NAME_MASQUERADE_HINTS
            and not _runs_from_system_path(entry["process"])
        ):
            findings.append(
                Finding(
                    rule_id="OS.PROCESS.SYSTEM_NAME_OFF_SYSTEM_PATH",
                    title=f"System-looking process name without a system-path signature",
                    detail="A name such as svchost.exe running outside a system directory is a "
                    "classic masquerade pattern. Windows path checks are approximate here and "
                    "must be confirmed by a reviewer.",
                    observation={
                        "process": entry["process"],
                        "pid": entry["pid"],
                        "expected_path_contains": os.sep + "System32" + os.sep,
                        "path_check": "name-only approximation",
                    },
                    weight=0.8,
                )
            )

    score = min(1.0, sum(f.weight for f in findings) / 2.2)
    ml_features = build_os_features(overview, listeners)
    ml_result = (
        None
        if listeners.get("collection_blocked")
        else score_anomaly(config.MODULE_OS, ml_features)
    )
    if ml_result is not None and ml_result["is_anomaly"]:
        findings.append(
            Finding(
                rule_id="OS.ML.BASELINE_ANOMALY",
                title="Host telemetry differs from its learned baseline",
                detail=(
                    "An Isolation Forest trained on collected benign host telemetry "
                    "flagged this sample as an outlier. An anomaly is not evidence of "
                    "malicious activity."
                ),
                observation={
                    "anomaly_value": round(ml_result["anomaly_value"], 6),
                    "decision_threshold": round(
                        ml_result["decision_threshold"], 6
                    ),
                    "risk_score": round(ml_result["risk_score"], 4),
                    "baseline_samples": ml_result["baseline_samples"],
                },
                weight=0.0,
            )
        )
        score = max(score, ml_result["risk_score"])

    # Confidence is lower when collection was incomplete, so an incomplete view
    # cannot produce a confident verdict on its own.
    confidence = 0.9
    if listeners.get("collection_blocked"):
        confidence -= 0.45
    elif listeners.get("hidden_by_permissions"):
        confidence -= 0.15
    if listeners.get("hidden_by_permissions"):
        notes.append(
            f"{listeners['hidden_by_permissions']} sockets could not be attributed to a "
            "process name; ownership rules were evaluated with less evidence."
        )
    if overview.get("collection_notes"):
        notes.extend(overview["collection_notes"])

    return ModuleSignal(
        module=config.MODULE_OS,
        subject=f"host:{overview['hostname']}",
        findings=findings,
        score=score,
        confidence=max(0.0, round(confidence, 4)),
        collector="psutil live collection",
        notes=notes,
        telemetry={
            "hostname": overview["hostname"],
            "cpu_percent": overview["cpu_percent"],
            "memory_percent": overview["memory_percent"],
            "disk_percent": overview["disk_percent"],
            "process_count": overview["process_count"],
            "listener_count": listeners.get("count", 0),
            "ml_features": ml_features,
            "ml_model": ml_result,
        },
    )


def _runs_from_system_path(_process_name: str) -> bool:
    """Placeholder for path-based masquerade checks.

    Deliberately returns True (treat as benign) because psutil cannot reliably
    read the image path of processes we do not own on Windows. Returning False
    for every system-named process would manufacture findings that reviewers
    cannot act on. Replace with a real path check before claiming this rule.
    """
    return True