"""Passive network module.

Works entirely from the OS connection table via psutil. There is no packet
capture here, and that is a scope decision rather than an omission: capture on
Windows needs administrator rights, extra dependencies, and cannot be demoed
reliably on a reviewer's laptop.

What this module can and cannot claim
-------------------------------------
It sees who is connected, to which address, on which port, and which process
owns the socket. It cannot see payloads, because most traffic is TLS-encrypted,
and it cannot see hostnames, because DNS names are already resolved by the time
the connection appears. Both limits are surfaced in the module's notes rather
than hidden, so downstream confidence stays honest.
"""

from __future__ import annotations

import ipaddress
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import psutil

from ... import config
from ...ml.telemetry_anomaly import score_anomaly
from ...ml.telemetry_features import build_network_features
from ...schema import Finding, ModuleSignal

# Loopback and link-local traffic is not interesting for intrusion detection.
_BENIGN_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fe80::/10"),
)


def _is_local(ip: str) -> bool | None:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return None
    return any(addr in net for net in _BENIGN_NETWORKS)


def _is_private(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return addr.is_private and not addr.is_loopback


def collect_connections() -> dict[str, Any]:
    """Established and listening sockets, grouped for the dashboard."""
    established: list[dict[str, Any]] = []
    listeners: list[dict[str, Any]] = []
    notes: list[str] = []
    blocked = False

    try:
        connections = psutil.net_connections(kind="inet")
    except (psutil.AccessDenied, OSError):
        return {
            "established": [],
            "listeners": [],
            "distinct_remotes": 0,
            "collection_blocked": True,
            "notes": [
                "Socket enumeration was denied by the OS. The network module has no "
                "evidence for this host, which is not the same as the host being clean."
            ],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    unattributed = 0
    for conn in connections:
        if conn.pid:
            try:
                proc_name = psutil.Process(conn.pid).name()
            except psutil.AccessDenied:
                proc_name = "Unknown / access restricted"
                unattributed += 1
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                proc_name = "Exited"
        else:
            proc_name = "System"

        record = {
            "pid": conn.pid,
            "process": proc_name,
            "protocol": "TCP",
            "local_ip": conn.laddr.ip if conn.laddr else None,
            "local_port": conn.laddr.port if conn.laddr else None,
            "remote_ip": conn.raddr.ip if conn.raddr else None,
            "remote_port": conn.raddr.port if conn.raddr else None,
            "status": conn.status,
        }

        if conn.status == psutil.CONN_LISTEN:
            listeners.append(record)
        elif conn.raddr:
            established.append(record)

    if unattributed:
        notes.append(
            f"{unattributed} sockets could not be attributed to a process name because of "
            "OS permission restrictions."
        )
    notes.append(
        "Payload contents are not visible: most traffic is TLS-encrypted and DNS names are "
        "already resolved before a connection is visible. This module reasons about "
        "connection metadata only."
    )

    remote_counter = Counter(
        c["remote_ip"] for c in established if c["remote_ip"] and _is_local(c["remote_ip"]) is False
    )
    return {
        "established": established,
        "listeners": listeners,
        "distinct_remotes": len(remote_counter),
        "remote_fanout": remote_counter.most_common(10),
        "unattributed": unattributed,
        "collection_blocked": blocked,
        "notes": notes,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def analyse(snapshot: dict[str, Any] | None = None) -> ModuleSignal:
    """Score connection metadata against transparent intrusion heuristics."""
    if snapshot is None:
        snapshot = collect_connections()

    findings: list[Finding] = []
    notes = list(snapshot.get("notes", []))

    if snapshot.get("collection_blocked"):
        notes.append(
            "Visibility is limited to connection metadata only; no payload inspection or "
            "DNS resolution is available from this view."
        )
        return ModuleSignal(
            module=config.MODULE_NETWORK,
            subject="network:host",
            findings=[],
            score=0.0,
            # Zero, not low-but-nonzero. This module has no evidence at all, and
            # fusion is designed to drop zero-confidence signals entirely.
            confidence=0.0,
            collector="psutil connection table (blocked)",
            notes=notes,
            telemetry={"collection_blocked": True},
        )

    established = snapshot.get("established", [])
    listeners = snapshot.get("listeners", [])

    # --- Rule: outbound connection to a tooling-associated port -------------
    for conn in established:
        port = conn["remote_port"]
        remote = conn["remote_ip"]
        if port in config.NETWORK_SUSPICIOUS_OUTBOUND_PORTS and remote:
            local_state = _is_local(remote)
            findings.append(
                Finding(
                    rule_id="NET.OUTBOUND.TOOLING_PORT",
                    title=f"Outbound connection to port {port} on {remote}",
                    detail=(
                        "Ports in this set are associated with hand-rolled or offensive tooling "
                        "but are also used by legitimate development and admin tools. Treat as "
                        "context to verify, not as confirmation."
                    ),
                    observation={
                        "remote_ip": remote,
                        "remote_port": port,
                        "process": conn["process"],
                        "pid": conn["pid"],
                        "remote_is_loopback": local_state,
                        "remote_is_private": _is_private(remote),
                    },
                    weight=0.7 if not _is_private(remote) else 0.4,
                )
            )

    # --- Rule: fan-out to many distinct remotes ----------------------------
    distinct = snapshot.get("distinct_remotes", 0)
    if distinct >= config.NETWORK_FANOUT_DISTINCT_REMOTES:
        findings.append(
            Finding(
                rule_id="NET.SCAN.HORIZONTAL_FANOUT",
                title=f"{distinct} distinct remote endpoints in one collection window",
                detail=(
                    "Consistent with host discovery or scanning, and equally consistent with a "
                    "browser holding many tabs or a sync client. A single window is weak "
                    "evidence; sustained fan-out over repeated windows is stronger."
                ),
                observation={
                    "distinct_remote_endpoints": distinct,
                    "threshold": config.NETWORK_FANOUT_DISTINCT_REMOTES,
                    "top_remotes": dict(snapshot.get("remote_fanout", [])),
                    "window": "single collection",
                },
                weight=0.6,
            )
        )

    # --- Rule: administrative listener reachable off-host -------------------
    for conn in listeners:
        port = conn["local_port"]
        bind = conn["local_ip"]
        if port in config.NETWORK_EXPOSED_ADMIN_PORTS and bind and not (
            _is_local(bind) is True
        ):
            severe = port in config.NETWORK_SEVERE_PORTS
            findings.append(
                Finding(
                    rule_id="NET.LISTEN.REMOTE_ADMIN_PORT",
                    title=f"Remote-administration port {port} bound to {bind}",
                    detail=(
                        "Exposed remote-administration services are a common initial-access and "
                        "lateral-movement path. Exposure is usually an administrative decision, "
                        "so this is a configuration finding to verify with the service owner."
                    ),
                    observation={
                        "port": port,
                        "bind_address": bind,
                        "process": conn["process"],
                        "pid": conn["pid"],
                    },
                    weight=0.8 if severe else 0.55,
                )
            )

    # --- Rule: plaintext remote administration -----------------------------
    for conn in established:
        if conn["remote_port"] == 23 and conn["remote_ip"] and not _is_private(conn["remote_ip"]):
            findings.append(
                Finding(
                    rule_id="NET.SESSION.CLEARTEXT_ADMIN",
                    title="Telnet session to a non-private address",
                    detail=(
                        "Telnet carries credentials in clear text. This is a strong hygiene "
                        "finding about the connection, independent of who is on the other end."
                    ),
                    observation={
                        "remote_ip": conn["remote_ip"],
                        "remote_port": 23,
                        "process": conn["process"],
                    },
                    weight=0.85,
                )
            )

    score = min(1.0, sum(f.weight for f in findings) / 2.4)
    ml_features = build_network_features(snapshot)
    ml_result = score_anomaly(config.MODULE_NETWORK, ml_features)
    if ml_result is not None and ml_result["is_anomaly"]:
        findings.append(
            Finding(
                rule_id="NET.ML.BASELINE_ANOMALY",
                title="Network metadata differs from its learned baseline",
                detail=(
                    "An Isolation Forest trained on collected benign connection metadata "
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

    confidence = 0.75
    if snapshot.get("unattributed"):
        confidence -= 0.1
    if not established and not listeners:
        confidence = 0.3
        notes.append(
            "No connections were visible. On a workstation with network activity this usually "
            "means the view is restricted, so treat the absence of findings as low-confidence."
        )

    if not notes:
        notes.append(
            "Visibility is limited to connection metadata only; payload contents, TLS details, "
            "and hostnames beyond the socket table are not observable from this module."
        )

    return ModuleSignal(
        module=config.MODULE_NETWORK,
        subject="network:host",
        findings=findings,
        score=score,
        confidence=max(0.0, round(confidence, 4)),
        collector="psutil connection table (passive)",
        notes=notes,
        telemetry={
            "established_count": len(established),
            "listener_count": len(listeners),
            "distinct_remote_endpoints": distinct,
            "ml_features": ml_features,
            "ml_model": ml_result,
            "scope": "connection metadata only; no payload inspection",
        },
    )