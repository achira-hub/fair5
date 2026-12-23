"""Finds out within two seconds whether a robot can be reached, and says why not.

The makers' libraries wait for a minute or longer, and then name only a timeout.
"""

from __future__ import annotations

import ipaddress
import socket

from .interfaces import DriverError

TIMEOUT_S = 2.0


def check_reachable(robot: str, ip: str, port: int) -> None:
    """Open and close one connection. Nothing is sent, so nothing can move."""
    try:
        socket.create_connection((ip, port), TIMEOUT_S).close()
    except ConnectionRefusedError:
        raise DriverError(
            f"something answers at {ip}, but not as the {robot} (port {port} is closed). Is this "
            f"the right address? Has the {robot} finished starting?"
        ) from None
    except OSError as e:
        raise DriverError(f"nothing answers at {ip}. {_advice(robot, ip)}") from e


def _advice(robot: str, ip: str) -> str:
    own = own_address(ip)
    text = (
        f"Look at these, in this order:\n"
        f"  1. The {robot} is switched on, and its network cable is plugged in at both ends.\n"
        f"  2. Its pendant shows the address {ip}. If not, correct it in config/local.yaml.\n"
        f"  3. This computer has an address in the same network."
    )
    if own is None:
        return f"{text} It has no network connection at all now."
    if not same_network(own, ip):
        example = ip.rpartition(".")[0]
        return (
            f"{text} It has not: it would use {own}. Give the network card with the {robot}'s "
            f"cable a fixed address such as {example}.100, with the mask 255.255.255.0."
        )
    return f"{text} That is right: it uses {own}."


def own_address(ip: str) -> str | None:
    """The address this computer would use to talk to `ip`. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect((ip, 9))
            return probe.getsockname()[0]
        except OSError:
            return None


def same_network(a: str, b: str) -> bool:
    """Whether the first three numbers agree, as with the usual mask 255.255.255.0."""
    try:
        return ipaddress.ip_address(b) in ipaddress.ip_network(f"{a}/24", strict=False)
    except ValueError:  # a name instead of an address
        return True
