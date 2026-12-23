"""The UR3 (CB3) as leader, through Universal Robots' RTDE interface and the `ur_rtde` library."""

from __future__ import annotations

import contextlib
import socket
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .interfaces import DriverError, Freedrive, Leader, LeaderSample
from .network import TIMEOUT_S, check_reachable

RATE_HZ = 125.0
DATA_PORT = 30004
ASK_FOR_VERSION_2 = b"\x00\x05V\x00\x02"
"""The first message of the protocol. It only asks, so nothing can move."""
ROBOT_MODE_RUNNING = 7
SAFETY_NORMAL, SAFETY_REDUCED = 1, 2
LONG_AGO_S = 0.5
NEXT_PACKET_S = 0.05
HAND_GUIDING_BIT = 4
"""Of `robot_status_bits`: the UR3 is loose, by its Teach button or by `teachMode()`."""
STATUS_HZ = 25.0
WATCHDOG_HZ = 5.0
"""The UR3 leaves freedrive if it hears nothing for 1 / WATCHDOG_HZ seconds."""
_UNLOCK = "If the pendant shows a protective stop, make sure the area is safe and unlock it there."


def _connect[T](ip: str, make: Callable[[], T]) -> T:
    check_reachable("UR3", ip, DATA_PORT)
    _check_answers(ip)
    try:
        return make()
    except Exception as e:
        hint = ""
        if "synchronization" in str(e):
            # The controller answers but sends no data. ur_rtde reports only a timeout.
            hint = (
                "\nLook at the UR3 pendant. After power-on, the safety configuration must be "
                "confirmed there before the robot sends data."
            )
        raise DriverError(f"cannot connect to the UR3 at {ip}: {e}{hint}") from e


def _check_answers(ip: str) -> None:
    """`ur_rtde` waits for ever for a controller that takes the connection but then says nothing."""
    answer = b""
    with (
        contextlib.suppress(OSError),
        socket.create_connection((ip, DATA_PORT), TIMEOUT_S) as line,
    ):
        line.settimeout(TIMEOUT_S)
        line.sendall(ASK_FOR_VERSION_2)
        answer = line.recv(4096)
    if not answer:
        raise DriverError(
            f"the UR3 at {ip} takes the connection, but does not answer. Wait until it has "
            "finished starting. If that does not help, switch it off and on."
        )


def _payload_kg(ip: str) -> float:
    from rtde_receive import RTDEReceiveInterface

    rx = _connect(ip, lambda: RTDEReceiveInterface(ip, STATUS_HZ, ["timestamp", "payload"]))
    try:
        return rx.getPayload()
    finally:
        rx.disconnect()


class Ur3Leader(Leader):
    """Reads joint angles. It opens the read-only RTDE interface, so it cannot move the arm."""

    def __init__(self, ip: str) -> None:
        self._ip = ip
        self._rx: Any = None
        self._stamp = -1.0
        self._t = self._looked = float("-inf")

    def connect(self) -> None:
        from rtde_receive import RTDEReceiveInterface

        fields = ["timestamp", "actual_q", "robot_mode", "safety_mode"]
        self._rx = _connect(self._ip, lambda: RTDEReceiveInterface(self._ip, RATE_HZ, fields))

    def details(self) -> str:
        text = self.version()
        with contextlib.suppress(Exception):  # older PolyScope versions do not know this one
            text += f". It expects a weight of {_payload_kg(self._ip):g} kg on its flange"
        return text

    def version(self) -> str:
        from dashboard_client import DashboardClient

        dashboard = DashboardClient(self._ip)
        try:
            dashboard.connect()
            model = "CB3"
            with contextlib.suppress(Exception):  # older PolyScope versions do not know this one
                model = dashboard.getRobotModel()
            return f"{model}, PolyScope {dashboard.polyscopeVersion()}"
        except Exception as e:
            raise DriverError(f"the UR3 does not tell its version: {e}") from e
        finally:
            dashboard.disconnect()

    def _robot_time(self) -> float:
        stamp = self._rx.getTimestamp()
        if not np.isfinite(stamp):  # it differs from itself, so it would always look new
            raise DriverError("the UR3 gives no valid time with its readings")
        return stamp

    def read(self) -> LeaderSample:
        if self._rx is None or not self._rx.isConnected():
            raise DriverError("the UR3 connection was lost")
        # The robot's own clock comes first. If a new reading arrives between the two calls, the
        # angles are then newer than their time says, never older.
        stamp = self._robot_time()
        now = time.monotonic()
        if stamp < self._stamp:
            self._stamp, self._looked = stamp, now
            raise DriverError("the clock of the UR3 went back. Was its controller restarted?")
        if now - self._looked > LONG_AGO_S:
            # Nobody has looked for so long that the two clocks may have drifted apart. Only the
            # next packet shows whether the UR3 still sends.
            before, end, self._t = stamp, now + NEXT_PACKET_S, self._looked
            while stamp == before and now < end:
                time.sleep(0.001)
                stamp, now = self._robot_time(), time.monotonic()
            if stamp != before:
                self._t = now
        elif stamp != self._stamp:
            # It came after the last look, but perhaps long before this one. The robot's clock tells
            # how much later it was measured than the one before.
            self._t = min(now, max(self._looked, self._t + stamp - self._stamp))
        self._stamp, self._looked = stamp, now
        q = np.array(self._rx.getActualQ(), float)
        ok = self._rx.getRobotMode() == ROBOT_MODE_RUNNING and self._rx.getSafetyMode() in (
            SAFETY_NORMAL,
            SAFETY_REDUCED,
        )
        return LeaderSample(q, self._t, ok)

    def close(self) -> None:
        if self._rx is not None:
            self._rx.disconnect()
            self._rx = None


class Ur3Freedrive(Freedrive):
    """Hand-guiding through `teachMode()`.

    Connecting starts ur_rtde's control program on the UR3, which ends any program running there.
    """

    def __init__(
        self, ip: str, payload_kg: float = 0.0, payload_cog_m: Sequence[float] = (0.0, 0.0, 0.0)
    ) -> None:
        self._ip = ip
        self._payload = float(payload_kg), [float(x) for x in payload_cog_m]
        self._rc: Any = None
        self._rx: Any = None

    def connect(self) -> None:
        from rtde_control import RTDEControlInterface
        from rtde_receive import RTDEReceiveInterface

        fields = ["timestamp", "robot_status_bits"]
        self._rx = _connect(self._ip, lambda: RTDEReceiveInterface(self._ip, STATUS_HZ, fields))
        self._rc = _connect(self._ip, lambda: RTDEControlInterface(self._ip, RATE_HZ))

    def start(self) -> None:
        if not self._rc.setPayload(*self._payload):
            raise DriverError(f"the UR3 refused the payload. {_UNLOCK}")
        # The watchdog comes first. Without it, a crash of this program would leave the arm in
        # freedrive for ever, so there must be no moment in freedrive without a watchdog.
        if not self._rc.setWatchdog(WATCHDOG_HZ):
            raise DriverError(f"the UR3 refused the watchdog. {_UNLOCK}")
        self._rc.kickWatchdog()
        if not self._rc.teachMode():
            raise DriverError(f"the UR3 refused freedrive. {_UNLOCK}")
        deadline = time.monotonic() + 1
        while not self._loose():
            if time.monotonic() > deadline:
                raise DriverError(f"the UR3 did not go into freedrive. {_UNLOCK}")
            self._rc.kickWatchdog()
            time.sleep(0.02)

    def _loose(self) -> bool:
        """What the UR3 itself says. The library may reconnect after a break in the line, and its
        program then runs again, but without freedrive and without the watchdog."""
        return self._rx.isConnected() and bool(self._rx.getRobotStatus() & HAND_GUIDING_BIT)

    def keep_alive(self) -> None:
        # When the watchdog runs out, the UR3 brakes with a protective stop.
        alive = self._rc.kickWatchdog() and self._rc.isProgramRunning()
        if not alive or not self._loose():
            raise DriverError(f"the UR3 left freedrive. {_UNLOCK}")

    def end(self) -> None:
        if self._rc is None:
            return
        try:
            if self._rc.isProgramRunning():
                self._rc.endTeachMode()
        finally:
            # Ending the program also ends freedrive, should the call above have failed.
            self._rc.stopScript()

    def close(self) -> None:
        if self._rc is not None:
            self._rc.disconnect()
            self._rc = None
        if self._rx is not None:
            self._rx.disconnect()
            self._rx = None
