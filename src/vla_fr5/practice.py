"""Stand-ins that you move on the screen: two arms, a pedal, a gripper and cameras.

The web page writes the positions into a small shared file, the panel, and the made-up devices read
it. They count as mocks everywhere, so a real FR5 never moves on the word of one of them.
"""

from __future__ import annotations

import dataclasses
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .config import Config
from .interfaces import (
    Array,
    Axis,
    Button,
    ButtonSample,
    DriverError,
    FollowerSample,
    Frame,
    Freedrive,
    LeaderSample,
)
from .kinematics import skeleton_mm
from .mocks import READY_POSE_DEG, MockCamera, MockFollower, MockGripper, MockLeader

NAMES = (
    *(f"ur3_{j}" for j in range(1, 7)),
    *(f"fr5_{j}" for j in range(1, 7)),
    "pedal",
    "squeeze",
    "gripper",
    "ur3_stop",
    "fr5_stop",
    "ur3_cable",
    "fr5_cable",
    "pedal_cable",
    "wave",
    "covered",
)
"""`squeeze` is the gripper input, `gripper` the opening. `covered`: number of a camera, from 1."""
WAVE_DEG, WAVE_S = 12.0, 8.0
WATCHDOG_S = 0.2
"""As long as a real UR3 stays loose without a word from the program."""


class Panel:
    """Numbers shared by every process that opens the same file. Each one is written as a whole."""

    def __init__(self, path: Path | str, new: bool = False) -> None:
        self.path = Path(path)
        self._values = np.memmap(self.path, float, "w+" if new else "r+", shape=(len(NAMES),))
        if new:
            for arm in ("ur3", "fr5"):
                self.set_arm(arm, READY_POSE_DEG)
            for name in ("ur3_cable", "fr5_cable", "pedal_cable", "gripper"):
                self[name] = 1.0

    def __getitem__(self, name: str) -> float:
        return float(self._values[NAMES.index(name)])

    def __setitem__(self, name: str, value: float) -> None:
        self._values[NAMES.index(name)] = value

    def arm(self, name: str) -> Array:
        first = NAMES.index(f"{name}_1")
        return np.array(self._values[first : first + 6])

    def set_arm(self, name: str, q_deg: Sequence[float] | Array) -> None:
        first = NAMES.index(f"{name}_1")
        self._values[first : first + 6] = q_deg

    def all(self) -> dict[str, float]:
        return {name: round(float(value), 3) for name, value in zip(NAMES, self._values)}  # noqa: B905


class PracticeLeader(MockLeader):
    def __init__(self, panel: str, ip: str | None = None) -> None:
        super().__init__(ip)
        self._panel = PracticeFreedrive.panel = Panel(panel)

    def connect(self) -> None:
        _plugged(self._panel, "UR3")
        super().connect()

    def read(self) -> LeaderSample:
        self.frozen = not self._panel["ur3_cable"]
        self.ok = not self._panel["ur3_stop"]
        self.pose_deg = self._panel.arm("ur3")
        self.wave_deg = WAVE_DEG if self._panel["wave"] else 0.0
        self.wave_period_s = WAVE_S
        return dataclasses.replace(super().read(), emergency_stop=not self.ok)


class PracticeFreedrive(Freedrive):
    """The arm on the screen can always be moved. But as with a real UR3, hand-guiding does not
    begin with a stopped one, and ends for good if it is stopped or its cable is pulled."""

    panel: Panel | None = None
    """That of the practice UR3 in the same process."""
    _heard = 0.0

    def __init__(self, ip: str | None = None, payload_kg: float = 0.0, payload_cog_m=()) -> None:
        pass

    def connect(self) -> None:
        if self.panel:
            _plugged(self.panel, "UR3")
            if self.panel["ur3_stop"]:
                raise DriverError("the practice UR3 is in emergency stop. Clear it at the bottom")

    def start(self) -> None: ...

    def keep_alive(self) -> None:
        now = time.monotonic()
        if not self.panel or self.panel["ur3_cable"]:
            self._heard = now
        if (self.panel and self.panel["ur3_stop"]) or now - self._heard > WATCHDOG_S:
            raise DriverError("the practice UR3 left hand-guiding. Set it back to normal below")

    def end(self) -> None: ...
    def close(self) -> None: ...


class PracticeFollower(MockFollower):
    """Outside servo mode it stands where the panel says, as if you moved it with its pendant."""

    def __init__(self, panel: str, ip: str | None = None) -> None:
        self._panel = Panel(panel)
        super().__init__(ip, self._panel.arm("fr5").tolist())

    def connect(self) -> None:
        _plugged(self._panel, "FR5")
        super().connect()

    def read(self) -> FollowerSample:
        stopped = bool(self._panel["fr5_stop"])  # 2: a collision instead of the red button
        self.frozen = not self._panel["fr5_cable"]
        self.stuck = stopped
        crash = self._panel["fr5_stop"] == 2
        self.status = {
            "emergency_stop": stopped and not crash, "collision": crash, "ready": not stopped,
        }  # fmt: skip
        if not self.in_servo:
            self.q_deg = self._panel.arm("fr5")
            self._goal = self.q_deg.copy()
            return super().read()
        sample = super().read()
        self._panel.set_arm("fr5", self.q_deg)
        return sample

    def servo_send(self, q_deg: ArrayLike) -> None:
        if not self._panel["fr5_cable"]:
            raise DriverError("the FR5 does not answer")
        super().servo_send(q_deg)


def _plugged(panel: Panel, robot: str) -> None:
    if not panel[f"{robot.lower()}_cable"]:
        raise DriverError(f"nothing answers: the network cable of the practice {robot} is out")


class PracticePedal(Button):
    def __init__(self, panel: str) -> None:
        self._panel = Panel(panel)

    def connect(self) -> None:
        self.read()

    def read(self) -> ButtonSample:
        if not self._panel["pedal_cable"]:
            raise DriverError("the pedal is unplugged")
        return ButtonSample(bool(self._panel["pedal"]), time.monotonic())

    def close(self) -> None: ...


class PracticeSqueeze(Button):
    def __init__(self, panel: str) -> None:
        self._panel = Panel(panel)

    def connect(self) -> None: ...

    def read(self) -> ButtonSample:
        return ButtonSample(self._panel["squeeze"] > 0.5, time.monotonic())

    def close(self) -> None: ...


class PracticeTrigger(Axis):
    def __init__(self, panel: str) -> None:
        self._panel = Panel(panel)

    def connect(self) -> None: ...

    def position(self) -> float:
        return float(np.clip(1 - self._panel["squeeze"], 0, 1))

    def close(self) -> None: ...


class PracticeGripper(MockGripper):
    def __init__(self, panel: str) -> None:
        super().__init__()
        self._panel = Panel(panel)
        self._from = self._goal = self._panel["gripper"]

    def opening(self) -> float | None:
        self._panel["gripper"] = value = self._position()
        return value


class PracticeCamera(MockCamera):
    """Draws the FR5 as this camera would see it, a little late, as a real camera does."""

    def __init__(
        self, panel: str, number: int = 1, width: int = 640, height: int = 480, fps: int = 30,
        delay_s: float = 0.05,
    ) -> None:  # fmt: skip
        super().__init__(width, height, fps)
        self._panel, self._number, self._delay_s = Panel(panel), number, delay_s
        self._noise = np.random.default_rng(number)
        self._poses: deque[tuple[float, Array, float]] = deque(maxlen=60)

    def connect(self) -> None:
        # Loads OpenCV, which can take a second. Later it would look like a slow camera.
        self._draw(self._panel.arm("fr5"), self._panel["gripper"])
        super().connect()

    def read(self) -> Frame:
        frame = super().read()
        self._poses.append((frame.t, self._panel.arm("fr5"), self._panel["gripper"]))
        shown = next(
            (p for p in reversed(self._poses) if frame.t - p[0] >= self._delay_s), self._poses[0]
        )
        image = self._draw(shown[1], shown[2])
        noise = self._noise.integers(0, 6, (self.height // 4, self.width // 4, 1), np.uint8)
        image += np.repeat(np.repeat(noise, 4, axis=0), 4, axis=1)
        return dataclasses.replace(frame, image=image)

    def _draw(self, q_deg: Array, opening: float) -> np.ndarray:
        import cv2

        if self._panel["covered"] == self._number:
            return np.full((self.height, self.width, 3), 8, np.uint8)
        image = np.full((self.height, self.width, 3), (206, 212, 210), np.uint8)
        points = skeleton_mm(q_deg)
        # Even numbers look from the side, odd ones from above.
        flat = points[:, [0, 2]] if self._number % 2 == 0 else points[:, [0, 1]]
        scale = self.height / 1900
        middle = np.array([self.width / 2, self.height * (0.8 if self._number % 2 == 0 else 0.5)])
        line = (middle + flat * [scale, -scale]).astype(np.int32)
        cv2.rectangle(
            image, (0, int(self.height * 0.8)), (self.width, self.height), (150, 130, 110), -1
        )
        x, y = middle + np.array([-520 * scale, 0 if self._number % 2 else -20 * scale])
        x, y = int(x), int(y)
        cv2.rectangle(image, (x - 9, y - 9), (x + 9, y + 9), (200, 60, 50), -1)
        cv2.polylines(image, [line.reshape(-1, 1, 2)], False, (70, 80, 90), 16, cv2.LINE_AA)
        cv2.polylines(image, [line.reshape(-1, 1, 2)], False, (235, 238, 240), 9, cv2.LINE_AA)
        for point in line:
            cv2.circle(image, point.tolist(), 8, (90, 170, 210), -1, cv2.LINE_AA)
        half = int(5 + 9 * opening)
        cv2.circle(image, line[-1].tolist(), half, (235, 104, 52), 3, cv2.LINE_AA)
        return image


def with_practice(config: Config, panel: Path) -> Config:
    """The same settings with every device replaced by one from the screen."""
    r = dataclasses.replace
    here, shared = "vla_fr5.practice:", {"panel": str(panel)}
    squeeze = (
        "PracticeTrigger"
        if config.inputs.gripper.behaviour == "proportional"
        else "PracticeSqueeze"
    )
    return r(
        config,
        leader=r(
            config.leader, driver=f"{here}PracticeLeader",
            freedrive_driver=f"{here}PracticeFreedrive", options=shared,
        ),
        follower=r(config.follower, driver=f"{here}PracticeFollower", options=shared),
        gripper=r(config.gripper, driver=f"{here}PracticeGripper", options=shared),
        inputs=r(
            config.inputs,
            hold=r(config.inputs.hold, driver=f"{here}PracticePedal", options=shared),
            gripper=r(config.inputs.gripper, driver=f"{here}{squeeze}", options=shared),
        ),
        cameras={
            name: r(c, driver=f"{here}PracticeCamera", options={**shared, "number": i})
            for i, (name, c) in enumerate(config.cameras.items(), 1)
        },
        model=r(config.model, driver="mock", options={}),
    )  # fmt: skip


def with_screen_pedal(config: Config, panel: Path) -> Config:
    """Real arms, but the pedal is on the screen. Only good for a dry run: `check_motion_setup`
    refuses real motion with it."""
    r = dataclasses.replace
    pedal = r(
        config.inputs.hold,
        driver="vla_fr5.practice:PracticePedal",
        options={"panel": str(panel)},
    )
    return r(config, inputs=r(config.inputs, hold=pedal))


def new_panel(folder: Path) -> Panel:
    return Panel(folder / f"panel-{time.time_ns()}", new=True)
