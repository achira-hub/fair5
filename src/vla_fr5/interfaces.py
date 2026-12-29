"""The small interfaces that all hardware sits behind.

To support a new device, write a class with one of these interfaces and name it in the config as
"package.module:ClassName". Its constructor receives the "options" from the config, plus `ip` for
the two arms.

All times are `time.monotonic()` seconds, which is shared by every process on the computer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class DriverError(RuntimeError):
    """A device failed, or its connection was lost."""


@dataclass(frozen=True)
class LeaderSample:
    q_rad: Array
    t: float
    """When this reading last *changed at the robot*, not when it was asked for. The SDKs return
    their last stored value even when the connection has died."""
    ok: bool = True
    """False after an emergency stop, a protective stop or a read error."""
    emergency_stop: bool = False
    """The robot itself says that it is this kind of stop, and no other one."""
    progress_s: float = 0.0
    """How far a replayed recording has got. Always 0 for a real arm."""
    wanted: bool = True
    """False: nobody asks for motion now, as between two trials of a model. The FR5 then brakes, and
    moves again only after a new press of the pedal."""


@dataclass(frozen=True)
class FollowerSample:
    q_deg: Array
    t: float
    """Same meaning as LeaderSample.t."""
    ready: bool = True
    """Enabled and in the mode that servo motion needs."""
    fault_main: int = 0
    fault_sub: int = 0
    emergency_stop: bool = False
    safety_stop: bool = False
    """A stop at the safety inputs of the robot, for example from a door or a light curtain."""
    collision: bool = False
    queue_len: int = 0
    """Commands accepted by the robot but not yet carried out."""
    busy: bool = False
    """The arm is moving, or its controller runs a program. Servo mode may count as a program too,
    so this is only looked at before servo mode starts."""
    actual_deg: Array | None = None
    """Only in a dry run: where the real robot stands, while `q_deg` is where it would be."""

    @property
    def has_fault(self) -> bool:
        return bool(
            self.fault_main or self.fault_sub
            or self.emergency_stop or self.safety_stop or self.collision
        )  # fmt: skip


@dataclass(frozen=True)
class Frame:
    image: NDArray[np.uint8]
    """Height x width x 3, RGB."""
    t: float
    index: int


class Device(ABC):
    @abstractmethod
    def connect(self) -> None:
        """Open the connection. Must not move anything.

        Raise DriverError if it fails. Do not wait for more than about 10 seconds: Ctrl+C is only
        acted on once this returns.
        """

    @abstractmethod
    def close(self) -> None:
        """Release the device. Safe to call twice, and after a failed connect."""

    def details(self) -> str:
        """Model and versions of a connected device, for `check` and the dataset record."""
        return ""

    def version(self) -> str:
        """Only what stays the same until the device or its software is exchanged. The hardware
        tests have to be done again when it changes. No serial number."""
        return ""


class Leader(Device):
    is_an_arm = True
    """False for one that only plays movements from this program: a recording, or a model."""

    @abstractmethod
    def read(self) -> LeaderSample:
        """Return the newest reading at once, without waiting on the network."""

    def set_following(self, following: bool) -> None:
        """Told in every cycle whether the FR5 follows. Only a recording needs to know: it must wait
        while the FR5 does."""
        return

    def payload_kg(self) -> float | None:
        """The weight that the arm itself expects on its flange. None only if it has no way to say
        it. If the question fails, raise DriverError, because then nobody knows the weight."""
        return None


class Freedrive(Device):
    """Switches hand-guiding of the leader on and off.

    Separate from Leader because these calls wait for the robot, so they run in a thread beside the
    control loop. An implementation must not hold Python's lock (the GIL) while it waits.
    """

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def keep_alive(self) -> None:
        """Called several times a second. If the calls stop, the arm must leave freedrive."""

    @abstractmethod
    def end(self) -> None:
        """Safe to call at any time, including when freedrive is off."""


class Follower(Device):
    @abstractmethod
    def read(self) -> FollowerSample:
        """Return the newest reading at once, without waiting on the network."""

    def joint_limits_deg(self) -> tuple[Array, Array] | None:
        """The robot's own (low, high) soft limits, or None if it cannot report them."""
        return None

    def flange_mm(self, q_deg: Array) -> Array | None:
        """Where the robot's own controller would place the flange, or None if it cannot say.

        Used once at start-up, to find out which generation of FR5 this is.
        """
        return None

    @abstractmethod
    def servo_start(self, period_s: float) -> None:
        """Enter servo mode. Positions will follow once every `period_s` seconds."""

    @abstractmethod
    def servo_send(self, q_deg: Array) -> None:
        """Send one position. Must raise DriverError within a few ms rather than wait or retry."""

    @abstractmethod
    def servo_end(self) -> None:
        """Leave servo mode. Safe to call when not in it."""

    @abstractmethod
    def stop(self) -> None:
        """Stop all motion now."""


class Gripper(Device):
    """Any gripper. 0 = closed, 1 = open.

    `close` only ends the connection. It must not open the gripper, which may hold something.
    """

    can_read_while_moving = False
    """Set this to True in your class if `opening` may be called while `command` is still running.
    The program then uses two threads. A gripper with a position sensor needs this if its `command`
    returns only when the gripper has finished moving. Otherwise nobody measures it meanwhile, and
    such a recording is refused."""

    @abstractmethod
    def command(self, opening: float) -> None:
        """Values in between only arrive if `gripper.type` is "continuous". May block: it is called
        from its own thread."""

    @abstractmethod
    def opening(self) -> float | None:
        """The measured opening, or None if this gripper has no position sensor."""


@dataclass(frozen=True)
class ButtonSample:
    pressed: bool
    t: float
    """When the device itself last gave a sign of life. NOT the time of the call."""


class Button(Device):
    """A pedal, button or key.

    The FR5 moves only while the hold-to-run pedal is held, so its driver must keep these rules:

      * `read` is called about every 5 ms, from a thread of the control process. It must answer
        within `safety.hold_max_age_s` (0.1 s). A later answer counts as "released".
      * `t` tells how old the answer is. If the driver has its own reader thread or a buffer, `t` is
        the time of the last message from the device. If the program has not heard from the device
        for 0.1 s, the pedal counts as released, even if it was pressed until then.
      * Some pedals send a message only when they are pressed or released. Then ask the operating
        system for the present state in every `read` (on Linux: EVIOCGKEY for an input device). It
        fails once the pedal is unplugged. `t` is the time of that answer. Never use the time of the
        call just to make the age look good: an unplugged pedal would stay pressed for ever.
      * `t` comes from `time.monotonic()`. A time from `time.time()` or from the event of an input
        device lies in the future, and the session then ends with an error.
      * `pressed` is `True` or `False`, and never a text or a number from the device: "0" would
        count as true. Everything else ends the session with an error.
      * Every answer is the newest one. It is never older than the one before.
      * No bouncing: every release counts, however short it was, and stops the FR5. So report a
        release at once, and "pressed" only after the contact was closed for 20 to 50 ms.
      * Raise DriverError if the device is gone.
      * Only a pedal with a cable. When a pedal by radio dies while it is pressed, the computer
        keeps "pressed" for ever, and answers every question with it. Best is a pedal whose contact
        is closed while it is pressed, so that a broken wire counts as released.

        class MyPedal(Button):
            def connect(self): self._device = open_my_pedal()
            def read(self):
                asked = time.monotonic()
                try:
                    state = self._device.ask_state()  # fails once it is unplugged
                except OSError as e:
                    raise DriverError(f"the pedal is gone: {e}") from e
                return ButtonSample(state.is_down, asked)
            def close(self): self._device.close()

    `vla-fr5 web` has the tests "Pedal" and "Pedal unplugged". They measure whether the rules hold.
    """

    @abstractmethod
    def read(self) -> ButtonSample:
        """The state of the button, and when the device last confirmed it."""


class Axis(Device):
    """A trigger, analogue pedal or slider."""

    @abstractmethod
    def position(self) -> float:
        """0 to 1, where 1 asks for an open gripper. Raise DriverError if the device is gone."""


class Model(Device):
    """A trained model that says where the FR5 should go next.

    It computes somewhere else. No call here may wait for it, except `connect`.
    """

    @abstractmethod
    def start(self, task: str) -> None:
        """A new trial begins. Forget everything from before, and predict from the next `step`."""

    @abstractmethod
    def step(self, seen: dict[str, NDArray], t: float, behind: int = 0) -> Array | None:
        """Called `dataset.fps` times a second between `start` and `pause`, or less often if the
        FR5 should move slower than in the recordings.

        `seen` is what the robot sees, with the names and units of the dataset, at time `t`. Returns
        the next target: six joints in radians and the gripper opening. None means: wait where you
        are, the prediction is not ready.

        `behind`: how many of the last targets are still ahead of the FR5. It trails them by about
        0.1 s, because it glides and speeds up gently. A new prediction starts where the FR5 is, so
        without this number it would repeat those steps, and the FR5 would jerk back each time.
        """

    @abstractmethod
    def pause(self) -> None:
        """Stop predicting, and drop what was predicted. Safe to call at any time."""

    def problem(self) -> str | None:
        """Why this model cannot go on, or None."""
        return None

    def identity(self) -> str:
        """Tells one trained model from another."""
        return ""

    def delays_s(self) -> list[float]:
        """How long the last predictions took, from the pictures to the answer."""
        return []


class Camera(Device):
    @abstractmethod
    def read(self) -> Frame:
        """Wait for the next new frame. Called from its own thread."""
