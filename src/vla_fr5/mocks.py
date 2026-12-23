"""Stand-ins for all hardware, with switches that imitate failures."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .interfaces import (
    Array,
    Axis,
    Button,
    ButtonSample,
    Camera,
    DriverError,
    Follower,
    FollowerSample,
    Frame,
    Freedrive,
    Gripper,
    Leader,
    LeaderSample,
    Model,
)

Clock = Callable[[], float]
READY_POSE_DEG = (0.0, -90.0, 90.0, -90.0, -90.0, 0.0)


class MockLeader(Leader):
    """Holds `pose_deg`, plus a slow wave on every joint when `wave_deg` is above 0."""

    def __init__(
        self,
        ip: str | None = None,
        pose_deg: Sequence[float] = READY_POSE_DEG,
        wave_deg: float = 0.0,
        wave_period_s: float = 8.0,
        clock: Clock = time.monotonic,
    ) -> None:
        self.pose_deg = np.array(pose_deg, float)
        self.wave_deg = wave_deg
        self.wave_period_s = wave_period_s
        self.clock = clock
        self.frozen = False
        """Repeat the last reading, as the real SDK does after the connection dies."""
        self.ok = True
        self.error: Exception | None = None
        self._t0 = 0.0
        self._last: LeaderSample | None = None

    def connect(self) -> None:
        self._t0 = self.clock()

    def read(self) -> LeaderSample:
        if self.error:
            raise self.error
        if self.frozen and self._last:
            return self._last
        now = self.clock()
        wave = self.wave_deg * np.sin(2 * np.pi * (now - self._t0) / self.wave_period_s)
        self._last = LeaderSample(np.radians(self.pose_deg + wave), now, self.ok)
        return self._last

    def close(self) -> None:
        pass


class MockFreedrive(Freedrive):
    def __init__(
        self,
        ip: str | None = None,
        payload_kg: float = 0.0,
        payload_cog_m: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.calls: list[str] = []
        self.active = False

    def connect(self) -> None:
        self.calls.append("connect")

    def start(self) -> None:
        self.calls.append("start")
        self.active = True

    def keep_alive(self) -> None:
        pass

    def end(self) -> None:
        self.calls.append("end")
        self.active = False

    def close(self) -> None:
        self.calls.append("close")


class MockFollower(Follower):
    """Trails its commands by `lag_s`, and objects to misuse in the way a real robot would."""

    def __init__(
        self,
        ip: str | None = None,
        pose_deg: Sequence[float] = READY_POSE_DEG,
        lag_s: float = 0.03,
        clock: Clock = time.monotonic,
    ) -> None:
        self.q_deg = np.array(pose_deg, float)
        self.lag_s = lag_s
        self.clock = clock
        self.calls: list[str] = []
        self.sent: list[tuple[float, Array]] = []
        self.in_servo = False
        self.stuck = False
        self.frozen = False
        self.send_error: Exception | None = None
        self.read_error: Exception | None = None
        self.status: dict[str, int | bool] = {}
        """Extra FollowerSample fields, such as {"collision": True}."""
        self._goal = self.q_deg.copy()
        self._t = 0.0
        self._last: FollowerSample | None = None

    def connect(self) -> None:
        self._t = self.clock()
        self.calls.append("connect")

    def read(self) -> FollowerSample:
        if self.read_error:
            raise self.read_error
        if self.frozen and self._last:
            return self._last
        now = self.clock()
        if not self.stuck:
            share = 1.0 if self.lag_s == 0 else 1 - np.exp(-(now - self._t) / self.lag_s)
            self.q_deg = self.q_deg + share * (self._goal - self.q_deg)
        self._t = now
        self._last = FollowerSample(self.q_deg.copy(), now, **self.status)  # type: ignore[arg-type]
        return self._last

    def servo_start(self, period_s: float) -> None:
        self.calls.append("servo_start")
        self.in_servo = True
        self._goal = self.q_deg.copy()

    def servo_send(self, q_deg: ArrayLike) -> None:
        if self.send_error:
            raise self.send_error
        if not self.in_servo:
            raise DriverError("position sent outside servo mode")
        q = np.array(q_deg, float)
        if np.max(np.abs(q - self._goal)) > 1.0:
            raise DriverError("position jumped by more than 1 degree in one step")
        self._goal = q
        self.sent.append((self.clock(), q))

    def servo_end(self) -> None:
        self.calls.append("servo_end")
        self.in_servo = False

    def stop(self) -> None:
        self.calls.append("stop")
        self._goal = self.q_deg.copy()

    def close(self) -> None:
        self.calls.append("close")


class MockGripper(Gripper):
    def __init__(
        self, travel_s: float = 0.5, has_sensor: bool = True, clock: Clock = time.monotonic
    ) -> None:
        self.travel_s = travel_s
        self.has_sensor = has_sensor
        self.clock = clock
        self.commands: list[float] = []
        self._from = 1.0
        self._goal = 1.0
        self._t = 0.0

    def connect(self) -> None:
        pass

    def command(self, opening: float) -> None:
        self._from, self._goal, self._t = self._position(), opening, self.clock()
        self.commands.append(opening)

    def opening(self) -> float | None:
        return self._position() if self.has_sensor else None

    def _position(self) -> float:
        reach = (self.clock() - self._t) / self.travel_s
        return self._from + float(np.clip(self._goal - self._from, -reach, reach))

    def close(self) -> None:
        pass


class MockButton(Button):
    """Set `down` directly, or give `held_s` as [start, end] pairs, in seconds after it is first
    read. A pair that starts at 0 is a button that is stuck."""

    def __init__(
        self, held_s: Sequence[Sequence[float]] = (), clock: Clock = time.monotonic
    ) -> None:
        self.down = False
        self.held_s = held_s
        self.clock = clock
        self.error: Exception | None = None
        self._first_read: float | None = None

    def connect(self) -> None:
        self._first_read = None

    def age_s(self) -> float:
        if self._first_read is None:
            self._first_read = self.clock()
        return self.clock() - self._first_read

    def read(self) -> ButtonSample:
        if self.error:
            raise self.error
        t = self.age_s()
        down = self.down or any(start <= t < end for start, end in self.held_s)
        return ButtonSample(down, self.clock())

    def close(self) -> None:
        pass


class MockAxis(Axis):
    """Holds `value`, or opens and closes smoothly when `wave_period_s` is above 0."""

    def __init__(
        self, value: float = 1.0, wave_period_s: float = 0.0, clock: Clock = time.monotonic
    ) -> None:
        self.value = value
        self.wave_period_s = wave_period_s
        self.clock = clock
        self._t0 = 0.0

    def connect(self) -> None:
        self._t0 = self.clock()

    def position(self) -> float:
        if not self.wave_period_s:
            return self.value
        turns = (self.clock() - self._t0) / self.wave_period_s
        return 0.5 + 0.5 * float(np.cos(2 * np.pi * turns))

    def close(self) -> None:
        pass


class MockModel(Model):
    """Swings every joint gently around the pose where the trial began. The gripper closes from
    second 2 to 4. It does not look at the pictures."""

    def __init__(
        self,
        address: str = "",
        robot: str | None = None,
        fps: float = 30,
        cameras: dict[str, tuple[int, int]] | None = None,
        slower: int = 1,
        wave_deg: float = 4.0,
        delay_s: float = 0.1,
    ) -> None:
        self.fps, self.wave_deg, self.delay_s = fps, wave_deg, delay_s
        self.task: str | None = None
        self.failure: str | None = None
        self._origin: Array | None = None
        self._steps = 0

    def connect(self) -> None:
        pass

    def start(self, task: str) -> None:
        self.task, self._origin, self._steps = task, None, 0

    def step(self, seen: dict[str, NDArray], t: float, behind: int = 0) -> Array | None:
        if self._origin is None:
            self._origin = seen["observation.state"][:6].astype(float)
        self._steps += 1
        age = self._steps / self.fps - self.delay_s
        if age < 0:
            return None
        swing = np.radians(self.wave_deg) * np.sin(2 * np.pi * age / 8)
        return np.append(self._origin + swing, 0.0 if 2 <= age < 4 else 1.0)

    def pause(self) -> None:
        self.task = None

    def problem(self) -> str | None:
        return self.failure

    def identity(self) -> str:
        return "stand-in"

    def delays_s(self) -> list[float]:
        return [self.delay_s]

    def close(self) -> None:
        pass


class MockCamera(Camera):
    """A moving bar on a plain background, so that every frame differs from the one before."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self.width, self.height, self.fps = width, height, fps
        self.frozen = False
        self._index = 0
        self._due = 0.0

    def connect(self) -> None:
        self._due = time.monotonic()

    def read(self) -> Frame:
        self._due = max(self._due + 1 / self.fps, time.monotonic())
        time.sleep(max(0.0, self._due - time.monotonic()))
        if not self.frozen:
            self._index += 1
        image = np.full((self.height, self.width, 3), 40, np.uint8)
        x = self._index * 4 % self.width
        image[:, x : x + 20] = (220, 120, 40)
        return Frame(image, time.monotonic(), self._index)

    def close(self) -> None:
        pass
