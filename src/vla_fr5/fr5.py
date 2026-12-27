"""The FR5 as follower, through FAIRINO's Python SDK.

Commands go through the SDK. Its status thread is switched off, and `_StatusLine` reads the status
port instead, with the packet layout that the SDK defines. The SDK's own reader cannot be trusted
with a moving robot: depending on the version, it decodes the wrong bytes when packets arrive joined
or split, sets J1 to J3 to zero after a bad checksum, and reconnects without a pause after 30 ms of
silence.

The SDK also retries a failed call for ever. `_Transport` turns network errors into DriverError,
which the SDK does not catch, so a failed call ends at once.

When the network cable drops, the operating system keeps the last unsent command and delivers it as
soon as the line is back, even if this program has ended by then. The FR5 would carry it out, also
outside servo mode. So the command connection is set to throw unsent data away when it closes.
"""

from __future__ import annotations

import contextlib
import ctypes
import http.client
import importlib
import io
import logging
import re
import socket
import struct
import sys
import threading
import time
import xmlrpc.client
from pathlib import Path
from typing import Any

import numpy as np

from .config import ConfigError, check_only_ours
from .interfaces import Array, DriverError, Follower, FollowerSample
from .kinematics import identify
from .network import check_reachable

log = logging.getLogger(__name__)

COMMAND_PORT, STATUS_PORT = 20003, 20004
CONNECT_TIMEOUT_S = 2.0
FIRST_STATUS_TIMEOUT_S = 3.0
USUAL_GAP_S = 0.03
"""The FR5 sends every 8 ms. After a longer gap, a packet may be older than its arrival."""
FIRST_KNOWN = (3, 7, 6)
OTHER_STATUS_FORMAT = (3, 9, 5)
"""From this firmware on, the SDK reads another port in another format, which is not tested here."""
STOPPED = 1
"""Of `robot_state` and `program_state`. 2: moving or running, 3: paused."""
ROBOT_STATE_DRAG = 4
STANDING_DEG_S = 1.0
"""Slower than this is the noise of a standing arm."""
THROW_AWAY = struct.pack("ii", 1, 0)
"""SO_LINGER: closing the connection, or the end of this program, drops what was not sent yet."""


class _Connection(http.client.HTTPConnection):
    def connect(self) -> None:
        super().connect()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, THROW_AWAY)


class _Transport(xmlrpc.client.Transport):
    """Adds a time limit, and reports network trouble at once."""

    timeout_s = 2.0
    only_once = False
    """Python's own transport asks again if the connection breaks. The FR5 may have carried out the
    first call by then: only its answer was lost. A position must never arrive twice like that."""

    def make_connection(self, host: Any) -> http.client.HTTPConnection:
        if self._connection and self._connection[0] == host and self._connection[1]:
            connection = self._connection[1]
        else:
            address, self._extra_headers, _ = self.get_host_info(host)
            connection = _Connection(address)
            self._connection = host, connection
        connection.timeout = self.timeout_s  # for a new connection
        if connection.sock:
            connection.sock.settimeout(self.timeout_s)
        return connection

    def close_politely(self) -> None:
        """After the last answer nothing is unsent any more, so the FR5 can get a normal goodbye."""
        if (connection := self._connection[1]) and connection.sock:
            off = struct.pack("ii", 0, 0)
            connection.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, off)
        self.close()

    def request(self, *args: Any, **kwargs: Any) -> Any:
        try:
            if self.only_once:
                return self.single_request(*args, **kwargs)
            return super().request(*args, **kwargs)
        except (OSError, http.client.HTTPException) as e:
            raise DriverError(f"no answer from the FR5: {e!r}") from e


def _load_sdk(sdk_path: str | None) -> Any:
    if sdk_path:  # it becomes a part of this program
        # All of it: Python would also take a `socket.py` from there for its own.
        root = Path(sdk_path).resolve()
        parts = list(root.rglob("*"))
        for part in parts:
            # `rglob` does not look into a linked folder, but Python does.
            if part.is_symlink() and not part.resolve().is_relative_to(root):
                raise ConfigError(
                    f"{part} is a link that leads out of the folder of the FR5 SDK. Get the SDK "
                    "again with sim/fetch.sh"
                )
        check_only_ours(Path(sdk_path), root, *parts)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    try:
        return importlib.import_module("fairino.Robot")
    except ImportError as e:
        raise DriverError(
            f"the FAIRINO SDK was not found ({e}). Fetch the version that matches the FR5 "
            "firmware (see docs/REFERENCE.md) and set follower.options.sdk_path to its folder."
        ) from e


def _command_only(sdk: Any) -> Any:
    """The SDK's RPC class without its status thread. The FR5 serves one status client at a time."""

    class CommandRPC(sdk.RPC):
        def connect_to_robot(self) -> bool:
            return True

        def robot_state_routine_thread(self) -> None:
            pass

    return CommandRPC


class _StatusLine:
    """Reads the status port in a thread: a packet every 8 ms.

    In a thread because the FR5 drops a client that reads nothing for about 2 s, and so that each
    packet gets the time at which it arrived.

    Layout: 5A 5A, a counter, the length of the data, the data, a checksum.
    """

    HEAD = b"\x5a\x5a"
    AROUND = 7  # bytes in a packet besides the data

    def __init__(self, ip: str, layout: Any) -> None:
        self._layout = layout
        self._buffer = b""
        self._latest: tuple[Any, float] | None = None
        self.counting = False
        """The packets are numbered, so a repeated one can be told from a new one."""
        self._problem = ""
        self._socket = socket.create_connection((ip, STATUS_PORT), CONNECT_TIMEOUT_S)
        self._socket.settimeout(None)
        self._thread = threading.Thread(target=self._run, name="fr5 status", daemon=True)
        self._thread.start()

    def newest(self) -> tuple[Any, float] | None:
        """The last complete packet and its arrival time. Never waits."""
        if self._problem:
            raise DriverError(self._problem)
        return self._latest

    def _run(self) -> None:
        try:
            emptied = time.monotonic()
            while data := self._socket.recv(65536):
                arrived = time.monotonic()
                if arrived - emptied > USUAL_GAP_S:
                    # This program hung, or the network. Nobody knows when this came, only that it
                    # was not there before. The next packet follows in a moment.
                    arrived = emptied
                rest, emptied = self._what_else_is_there()
                self._buffer += data + rest
                newest = None
                while (packet := self._next_packet()) is not None:
                    newest = packet
                # Only the last one: readers tell new data from old by the arrival time. The same
                # packet once more is not new, or a controller that hangs would look alive.
                if newest is None:
                    continue
                if self._latest is None:
                    self._latest = (newest, arrived)
                elif newest.frame_cnt != self._latest[0].frame_cnt:
                    self._latest, self.counting = (newest, arrived), True
            self._problem = "the FR5 closed its status connection. Restart this program."
        except Exception as e:  # nobody would see it here: `newest` reports it
            self._problem = f"the FR5 status connection failed: {e}"

    def _what_else_is_there(self) -> tuple[bytes, float]:
        """Everything that has arrived already, and when nothing was left."""
        rest = b""
        while True:
            now = time.monotonic()
            try:
                more = self._socket.recv(65536, socket.MSG_DONTWAIT)
            except BlockingIOError:
                return rest, now
            if not more:
                return rest, now  # closed: the next call reports it
            rest += more

    def _next_packet(self) -> Any | None:
        while (start := self._buffer.find(self.HEAD)) >= 0:
            rest = self._buffer[start:]
            size = int.from_bytes(rest[3:5], "little") + self.AROUND
            if len(rest) < 5 or len(rest) < size:
                self._buffer = rest
                return None  # the rest is still on its way
            body, checksum = rest[: size - 2], int.from_bytes(rest[size - 2 : size], "little")
            if sum(body) & 0xFFFF == checksum:
                self._buffer = rest[size:]
                if size < ctypes.sizeof(self._layout):
                    raise DriverError("its packets are too short for this SDK, which is too new")
                return self._layout.from_buffer_copy(rest[:size])
            self._buffer = rest[1:]  # damaged, or not the start of a packet: look further on
        self._buffer = self._buffer[-1:]  # it may be the first half of a head
        return None

    def close(self) -> None:
        with contextlib.suppress(OSError):  # it may be closed already
            self._socket.shutdown(socket.SHUT_RDWR)  # wakes the thread
        self._thread.join(timeout=1)
        self._socket.close()


def _version(text: str) -> tuple[int, int, int]:
    """'Robot:V3.8.3', 'v3.8.3.1' or 'V3.8.3-1' as (3, 8, 3)."""
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    if not found:
        raise DriverError(f"it gives its version as '{text}', which this program cannot read")
    first, second, third = found.groups()
    return int(first), int(second), int(third)


class Fr5Follower(Follower):
    def __init__(self, ip: str, sdk_path: str | None = None, send_timeout_s: float = 0.03) -> None:
        self._ip, self._sdk_path = ip, sdk_path
        self._send_timeout_s = send_timeout_s
        self._transport = _Transport()
        self._rpc: Any = None
        self._status: _StatusLine | None = None
        self._period_s = 0.0
        self._details = ""
        self._generation: str | None = None
        self._newest: tuple[Any, float] | None = None
        self._sample: FollowerSample | None = None

    def connect(self) -> None:
        try:
            self._connect()
        except (OSError, DriverError) as e:
            self.close()
            raise DriverError(f"cannot connect to the FR5 at {self._ip}: {e}") from e

    def _connect(self) -> None:
        sdk = _load_sdk(self._sdk_path)
        check_reachable("FR5", self._ip, COMMAND_PORT)
        with contextlib.redirect_stdout(io.StringIO()):  # the SDK prints its messages
            self._rpc = _command_only(sdk)(self._ip)
        self._rpc.robot = xmlrpc.client.ServerProxy(
            f"http://{self._ip}:{COMMAND_PORT}", transport=self._transport
        )
        # The SDK stores "not connected" on the class, and every later call then fails with -4. Our
        # own transport reports the real problem. (The name is misspelled up to SDK 3.9.3.)
        for flag in ("is_conect", "is_connect"):
            if hasattr(sdk.RPC, flag):
                setattr(sdk.RPC, flag, True)
        self._check_version()
        self._status = _StatusLine(self._ip, sdk.RobotStatePkg)
        self._wait_for_status()

    def _check_version(self) -> None:
        model, firmware, control_box = self._ask("GetSoftwareVersion")
        [[_sdk, made_for]] = self._ask("GetSDKVersion")
        self._details = (
            f"{model}, firmware {firmware}, control box {control_box}, SDK for {made_for}"
        )
        log.info("FR5 %s", self._details)
        if not FIRST_KNOWN <= _version(firmware) < OTHER_STATUS_FORMAT:
            first, last = ".".join(map(str, FIRST_KNOWN)), "3.9.4"
            raise DriverError(
                f"its firmware is {firmware}, and this program knows only {first} to {last}. Other "
                "versions use other commands and another status. Do not update or downgrade "
                "anything. Send this text to whoever looks after this program"
            )
        if _version(firmware) != _version(made_for):
            raise DriverError(
                f"its firmware is {firmware} but the SDK is for {made_for}. Commands and status "
                "packets differ between versions. Run: sim/fetch.sh "
                + ".".join(str(x) for x in _version(firmware))
            )

    def details(self) -> str:
        if self._status is None or not (newest := self._status.newest()):
            return self._details
        p = newest[0]
        load = "unknown"
        with contextlib.suppress(DriverError):
            load = f"{self._ask('GetTargetPayload')[0]:g} kg"
        mode = {0: "automatic", 1: "manual"}.get(p.robot_mode, "unknown")
        return (
            f"{self._details}. On its pendant: {mode} mode, tool {p.tool}, workpiece {p.user}, "
            f"load {load}"
        )

    def version(self) -> str:
        """Two FR5 with the same name can be of different generations, with other links."""
        if self._generation is None:
            try:
                self._generation = identify(self.flange_mm)
            except ValueError as e:
                raise DriverError(str(e)) from e
        return f"{self._details}, hardware {self._generation}"

    def _wait_for_status(self) -> None:
        deadline = time.monotonic() + FIRST_STATUS_TIMEOUT_S
        while time.monotonic() < deadline:
            self._update()
            if self._sample and self._status and self._status.counting:
                return
            time.sleep(0.01)
        if self._sample:
            raise DriverError(
                "its status packets all have the same number, so nobody could tell old data from "
                "new. Restart the FR5. If that does not help, this firmware is not supported"
            )
        raise DriverError(
            "it answers, but sends no status data. It serves one program at a time, so close any "
            f"other program that uses the FR5 (port {STATUS_PORT})."
        )

    def read(self) -> FollowerSample:
        self._update()
        if self._sample is None:
            raise DriverError("the FR5 has sent no status yet")
        return self._sample

    def _update(self) -> None:
        if self._status is None:
            raise DriverError("the FR5 is not connected")
        newest = self._status.newest()
        if newest is None or newest is self._newest:
            return
        self._newest = newest
        p, arrived = newest
        self._rpc.robot_state_pkg = p  # some SDK functions look at it
        self._sample = FollowerSample(
            q_deg=np.array(p.jt_cur_pos, float),
            t=arrived,
            ready=p.rbtEnableState == 1 and p.robot_state != ROBOT_STATE_DRAG,
            fault_main=p.main_code,
            fault_sub=p.sub_code,
            emergency_stop=bool(p.EmergencyStop),
            safety_stop=bool(p.safety_stop0_state or p.safety_stop1_state),
            collision=bool(p.collisionState),
            queue_len=p.mc_queue_len,
            busy=p.robot_state != STOPPED
            or p.program_state != STOPPED
            or 0 < p.softwareUpgradeState < 100  # 100 is finished, and below 0 it has failed
            or not all(abs(v) <= STANDING_DEG_S for v in p.actual_qd),  # also if it is NaN
        )

    def joint_limits_deg(self) -> tuple[Array, Array]:
        [answer] = self._ask("GetJointSoftLimitDeg", 0)
        values = np.array(answer, float)
        low, high = values[0::2], values[1::2]  # sent as low1, high1, low2, high2, ...
        if values.shape != (12,) or not np.all(low < high):
            raise DriverError(f"the FR5 reported joint limits in an unknown form: {values}")
        return low, high

    def flange_mm(self, q_deg: Array) -> Array:
        [pose] = self._ask("GetForwardKin", q_deg.tolist())
        return np.array(pose[:3], float)

    def servo_start(self, period_s: float) -> None:
        self._period_s = period_s
        self._ask("ServoMoveStart")
        self._transport.timeout_s = self._send_timeout_s

    def servo_send(self, q_deg: Array) -> None:
        # cmdT must equal the real sending period. A wrong value makes the arm start and stop.
        self._transport.only_once = True
        try:
            self._ask("ServoJ", q_deg.tolist(), [0.0] * 4, cmdT=self._period_s)
        finally:
            self._transport.only_once = False

    def servo_end(self) -> None:
        self._transport.timeout_s = _Transport.timeout_s
        self._ask("ServoMoveEnd")

    def stop(self) -> None:
        self._transport.timeout_s = _Transport.timeout_s
        self._ask("StopMotion")

    def _ask(self, name: str, *args: Any, **kwargs: Any) -> list[Any]:
        """Call an SDK function. It returns an error code, sometimes followed by values."""
        try:
            answer = getattr(self._rpc, name)(*args, **kwargs)
        except xmlrpc.client.Error as e:
            raise DriverError(f"{name} failed: the FR5 answered {e}") from e
        code, *values = answer if isinstance(answer, (tuple, list)) else (answer,)
        if code != 0:
            raise DriverError(f"{name} failed with FR5 error code {code}")
        return values

    def close(self) -> None:
        if self._status is not None:
            self._status.close()
            self._status = None
        with contextlib.suppress(OSError):
            self._transport.close_politely()  # a failed call has closed it already, impolitely
        self._rpc = None
