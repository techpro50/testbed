"""IPv4/IPv6 CIDR and subnet calculator."""

from __future__ import annotations

import ipaddress
from typing import Any


def calculate_subnet(cidr: str) -> dict[str, Any]:
    """Return network details for a CIDR string such as ``10.0.0.0/24``."""
    if not isinstance(cidr, str) or not cidr.strip():
        raise ValueError("cidr must be a non-empty string, for example 10.0.0.0/24")

    network = ipaddress.ip_network(cidr.strip(), strict=False)
    hosts = list(_usable_hosts(network))
    first_host = str(hosts[0]) if hosts else None
    last_host = str(hosts[-1]) if hosts else None

    result: dict[str, Any] = {
        "input": cidr.strip(),
        "version": network.version,
        "cidr": str(network),
        "network_address": str(network.network_address),
        "prefix_length": network.prefixlen,
        "num_addresses": network.num_addresses,
        "usable_hosts": _usable_count(network),
        "first_host": first_host,
        "last_host": last_host,
        "is_private": network.is_private,
    }

    if isinstance(network, ipaddress.IPv4Network):
        result.update(
            {
                "netmask": str(network.netmask),
                "wildcard": str(network.hostmask),
                "broadcast_address": str(network.broadcast_address),
            }
        )
    else:
        result.update(
            {
                "netmask": str(network.netmask),
                "broadcast_address": None,
            }
        )
    return result


def _usable_hosts(network: ipaddress._BaseNetwork) -> list[ipaddress._BaseAddress]:
    if network.version == 4 and network.prefixlen <= 30:
        return [network.network_address + 1, network.broadcast_address - 1]
    if network.version == 4 and network.prefixlen == 31:
        return [network.network_address, network.broadcast_address]
    if network.version == 4 and network.prefixlen == 32:
        return [network.network_address]
    # IPv6: report first and last addresses in the prefix without materializing every host.
    first = network.network_address
    last = network.network_address + (network.num_addresses - 1)
    return [first, last]


def _usable_count(network: ipaddress._BaseNetwork) -> int:
    if network.version == 4:
        if network.prefixlen >= 31:
            return network.num_addresses
        return max(network.num_addresses - 2, 0)
    return network.num_addresses


CALCULATE_SUBNET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cidr": {
            "type": "string",
            "description": "IPv4 or IPv6 network in CIDR notation, for example 192.168.1.0/24",
        }
    },
    "required": ["cidr"],
    "additionalProperties": False,
}
