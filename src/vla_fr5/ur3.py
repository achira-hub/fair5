"""The UR3 (CB3) as leader, through Universal Robots' RTDE interface and the `ur_rtde` library."""

from __future__ import annotations

import contextlib
import logging
import socket
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .interfaces import DriverError, Freedrive, Leader, LeaderSample
from .network import TIMEOUT_S, check_reachable

log = logging.getLogger(__name__)
RATE_HZ = 125.0
DATA_PORT = 30004
ASK_FOR_VERSION_2 = b"\x00\x05V\x00\x02"
"""The first message of the protocol. It only asks, so nothing can move."""
ROBOT_MODE_RUNNING = 7
SAFETY_NORMAL, SAFETY_REDUCED = 1, 2
EMERGENCY_STOPS = (6, 7)
"""Values of `safety_mode`: the emergency stop of the system, and that of the robot."""
LONG_AGO_S = 0.5
NEXT_PACKET_S = 0.05
HAND_GUIDING_BIT = 4
"""Of `robot_status_bits`: the UR3 is loose, by its Teach button or by `teachMode()`."""
STATUS_HZ = 25.0
WATCHDOG_HZ = 5.0
"""The UR3 leaves freedrive if it hears nothing for 1 / WATCHDOG_HZ seconds."""
SILENT_S = 0.5
"""A line on which nothing arrives for so long is dead. The UR3 sends every 40 ms."""
CONFIRM_S = 1.0
"""So long the UR3 may need to say that it is stiff again."""
END_S = 3.0
"""The library may wait for ever for a UR3 that no longer answers."""
NOT_RUNNING = (
    "not running. On its pendant: switch it on, release the brakes, and look for a protective or "
    "emergency stop."
)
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


def _in_time(call: Callable[[], object], limit_s: float) -> bool:
    """False if it has not come back by then. Its own error is raised here."""
    failed: list[BaseException] = []

    def run() -> None:
        try:
            call()
        except BaseException as e:
            failed.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(limit_s)
    if failed:
        raise failed[0]
    return not thread.is_alive()


UNKNOWN_FIELD = "not found by the controller"
"""In the message of `ur_rtde` about a value that this PolyScope version does not have."""


def _payload_kg(ip: str) -> float | None:
    from rtde_receive import RTDEReceiveInterface

    try:
        rx = _connect(ip, lambda: RTDEReceiveInterface(ip, STATUS_HZ, ["timestamp", "payload"]))
    except DriverError as e:
        if UNKNOWN_FIELD in str(e):
            return None
        raise
    try:
        return rx.getPayload()
    finally:
        rx.disconnect()


def _runs(rx: Any) -> bool:
    return rx.getRobotMode() == ROBOT_MODE_RUNNING and rx.getSafetyMode() in (
        SAFETY_NORMAL,
        SAFETY_REDUCED,
    )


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
        if (kg := self.payload_kg()) is not None:
            text += f". It expects a weight of {kg:g} kg on its flange"
        return text

    def payload_kg(self) -> float | None:
        """None only if this PolyScope version has no such value. If the question itself fails,
        nobody knows the weight, and that must not look like an old version."""
        try:
            return _payload_kg(self._ip)
        except Exception as e:
            raise DriverError(f"the UR3 could not be asked which weight it expects: {e}") from e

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
        stop = self._rx.getSafetyMode() in EMERGENCY_STOPS
        return LeaderSample(q, self._t, _runs(self._rx), stop)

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

        fields = ["timestamp", "robot_status_bits", "robot_mode", "safety_mode"]
        self._rx = _connect(self._ip, lambda: RTDEReceiveInterface(self._ip, STATUS_HZ, fields))
        if not _runs(self._rx):  # the library would only wait for its program, and say nothing
            raise DriverError(f"the UR3 is {NOT_RUNNING}")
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
        rc = self._rc
        if rc is None:
            return
        if not self._sends():
            # Nothing gets there any more, and the calls below would wait for ever. The UR3 has
            # heard nothing for longer than its watchdog allows, so it should have braked by itself.
            # But nobody can see that from here.
            raise self._perhaps_loose("no longer answers. It should have locked itself")

        def end() -> None:
            try:
                if rc.isProgramRunning():
                    rc.endTeachMode()
            finally:
                # Ending the program also ends freedrive, should the call above have failed.
                rc.stopScript()

        try:
            _in_time(end, END_S)
        except Exception as e:  # what counts is only what the UR3 says about itself afterwards
            log.warning("the call that ends the hand-guiding of the UR3 failed: %s", e)
        until = time.monotonic() + CONFIRM_S
        while not self._stiff():
            if time.monotonic() > until:
                raise self._perhaps_loose("did not confirm that hand-guiding has ended")

    def _stiff(self) -> bool:
        """The UR3 itself says so, in a packet that has arrived just now. Everything else, a lost
        line above all, leaves it open."""
        if not self._sends():
            return False
        try:
            loose = self._rx.getRobotStatus() & HAND_GUIDING_BIT
            return not loose and bool(self._rx.isConnected())
        except Exception:
            log.debug("the UR3 does not answer", exc_info=True)
            return False

    def _perhaps_loose(self, why: str) -> DriverError:
        text = f"the UR3 {why}. KEEP HOLDING IT until you feel that it is stiff. {_UNLOCK}"
        log.error(text)  # there may be another error already, which is then the one that is shown
        return DriverError(text)

    def _sends(self) -> bool:
        try:
            before, end = self._rx.getTimestamp(), time.monotonic() + SILENT_S
            while self._rx.isConnected() and time.monotonic() < end:
                stamp = self._rx.getTimestamp()
                if np.isfinite(stamp) and stamp > before:  # no number is unlike every other one
                    return True
                time.sleep(0.005)
        except Exception:
            log.debug("the UR3 does not answer", exc_info=True)
        return False

    def close(self) -> None:
        rc, rx, self._rc, self._rx = self._rc, self._rx, None, None
        for line in (rc, rx):
            if line is not None and not _in_time(line.disconnect, END_S):
                log.warning("a connection to the UR3 could not be closed")
