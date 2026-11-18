"""Stable feature extraction for host and passive-network telemetry."""

from __future__ import annotations

import ipaddress
from typing import Any

from .. import config

OS_FEATURE_NAMES = (
    "cpu_percent",
    "memory_percent",
    "disk_percent",
    "process_count",
    "listener_count",
    "wildcard_listener_count",
    "exposed_wildcard_listener_count",
    "denylisted_listener_count",
    "collection_blocked",
)

NETWORK_FEATURE_NAMES = (
    "established_count",
    "listener_count",
    "distinct_remote_endpoints",
    "external_remote_count",
    "private_remote_count",
    "distinct_remote_ports",
    "suspicious_outbound_count",
    "exposed_admin_listener_count",
    "unattributed_count",
    "collection_blocked",
)


def build_os_features(
    overview: dict[str, Any],
    listeners: dict[str, Any],
) -> dict[str, float]:
    listener_items = listeners.get("items", [])
    wildcard_items = [
        item for item in listener_items if item.get("ip") in {"0.0.0.0", "::", "*"}
    ]
    exposed_wildcards = [
        item
        for item in wildcard_items
        if item.get("port") in config.OS_EXPOSED_BIND_PORTS
    ]
    denylisted = [
        item
        for item in listener_items
        if (item.get("process") or "").lower().removesuffix(".exe")
        in config.OS_PROCESS_NAME_DENYLIST
    ]

    values = {
        "cpu_percent": overview.get("cpu_percent", 0.0),
        "memory_percent": overview.get("memory_percent", 0.0),
        "disk_percent": overview.get("disk_percent", 0.0),
        "process_count": overview.get("process_count", 0),
        "listener_count": listeners.get("count", len(listener_items)),
        "wildcard_listener_count": len(wildcard_items),
        "exposed_wildcard_listener_count": len(exposed_wildcards),
        "denylisted_listener_count": len(denylisted),
        "collection_blocked": int(bool(listeners.get("collection_blocked"))),
    }
    return {name: float(values[name]) for name in OS_FEATURE_NAMES}


def build_network_features(snapshot: dict[str, Any]) -> dict[str, float]:
    established = snapshot.get("established", [])
    listeners = snapshot.get("listeners", [])
    remote_ips = [row.get("remote_ip") for row in established if row.get("remote_ip")]
    remote_ports = {
        row.get("remote_port")
        for row in established
        if row.get("remote_port") is not None
    }
    external_remotes = 0
    private_remotes = 0
    for remote_ip in remote_ips:
        try:
            address = ipaddress.ip_address(remote_ip)
        except ValueError:
            continue
        if address.is_loopback or address.is_link_local:
            continue
        if address.is_private:
            private_remotes += 1
        else:
            external_remotes += 1

    values = {
        "established_count": len(established),
        "listener_count": len(listeners),
        "distinct_remote_endpoints": snapshot.get("distinct_remotes", 0),
        "external_remote_count": external_remotes,
        "private_remote_count": private_remotes,
        "distinct_remote_ports": len(remote_ports),
        "suspicious_outbound_count": sum(
            1
            for row in established
            if row.get("remote_port") in config.NETWORK_SUSPICIOUS_OUTBOUND_PORTS
        ),
        "exposed_admin_listener_count": sum(
            1
            for row in listeners
            if row.get("local_port") in config.NETWORK_EXPOSED_ADMIN_PORTS
        ),
        "unattributed_count": snapshot.get("unattributed", 0),
        "collection_blocked": int(bool(snapshot.get("collection_blocked"))),
    }
    return {name: float(values[name]) for name in NETWORK_FEATURE_NAMES}
