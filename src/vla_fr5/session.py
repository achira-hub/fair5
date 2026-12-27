"""Everything needed to teleoperate: the control process and the gripper."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import Any, Literal

import numpy as np

from . import drivers
from .config import Config
from .interfaces import Axis, Button, Device, DriverError, Gripper
from .pedal import read_pedal
from .process import ControlProcess
from .worker import Worker

Behaviour = Literal["toggle", "momentary", "proportional"]

CLOSE_BELOW, OPEN_ABOVE = 0.4, 0.6
"""For an open/close gripper on an analogue input. The space between keeps it from flickering."""
SMALLEST_STEP = 0.01
"""A continuous gripper ignores smaller changes, or a trembling hand would flood its connection."""
FIRST_USE = 0.05
"""So far a trigger must move from where it stood at the start, before the gripper follows it."""
SILENT_S = 5.0
"""A control process that says nothing for so long hangs. Its longest call to the FR5 is shorter."""


SILENT_BUTTON_S = 1.0
"""A gripper button that is silent for so long is broken or unplugged."""
SILENT_GRIPPER_S = 5.0
"""A call to the gripper that takes so long hangs. The slowest gripper has finished moving then."""


class _ClosedByTheLast:
    """Closes a device after every thread that uses it has ended. One that hangs may still be in the
    middle of a call, and nobody can say what a driver does when it is closed then."""

    def __init__(self, device: Device) -> None:
        self._device = device
        self._users, self._closed = 0, False
        self._lock = threading.Lock()

    def use(self) -> None:
        self._users += 1

    def left(self) -> None:
        with self._lock:
            self._users -= 1
        self.close()

    def close(self) -> None:
        """Does nothing while somebody still uses it."""
        with self._lock:
            if self._users or self._closed:
                return
            self._closed = True
        self._device.close()


class GripperControl:
    """Turns the operator's input into gripper commands.

    `command` is always what the gripper was last told, and `state` is the measured opening, or the
    last command if there is no sensor. Both get recorded. The gripper is only asked in `update` and
    `look`, which run in their own threads, so a slow gripper cannot delay the recording.

    The gripper keeps still until its input is used for the first time. It may hold something when
    the program starts.
    """

    def __init__(
        self,
        gripper: Gripper,
        behaviour: Behaviour,
        continuous: bool = False,
        at_once: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """`at_once`: the input is a recording or a model, so its first value counts already."""
        self._gripper = gripper
        self._behaviour = behaviour
        self._continuous = continuous
        self._clock = clock
        self._was_pressed = False
        self._used, self._first = at_once, float("nan")
        measured = gripper.opening()
        self.has_sensor = measured is not None
        self.known = self.has_sensor
        """False until the first command, if there is no sensor: it may be open or closed."""
        if measured is None:
            self.command = 1.0
        else:
            self.command = measured if continuous else float(round(measured))
        self.state = self.command if measured is None else measured
        self._state_t = clock()
        self._calls: dict[int, float] = {}
        """When each call to the gripper began that has not returned yet, by thread."""

    @contextlib.contextmanager
    def _calling(self) -> Iterator[None]:
        me = threading.get_ident()
        self._calls[me] = self._clock()
        try:
            yield
        finally:
            del self._calls[me]

    def hangs_s(self, now: float) -> float:
        """How long the gripper has not answered a call."""
        return max((now - began for began in list(self._calls.values())), default=0.0)

    def update(self, value: float) -> None:
        """`value` is whether the button is pressed, or the position of the analogue input."""
        if not 0 <= value <= 1:
            raise DriverError(f"the gripper input gave {value}, which is not between 0 and 1")
        if not self._used:
            self._first = value if self._first != self._first else self._first
            self._used = abs(value - self._first) > FIRST_USE
        wanted = self._wanted(value) if self._used else None
        if wanted is not None and (wanted != self.command or not self.known):
            # Noted before the call: some grippers answer only when they have finished moving.
            self.command, self.known = wanted, True
            if not self.has_sensor:
                self.state = wanted
            with self._calling():
                self._gripper.command(wanted)
        if not self._gripper.can_read_while_moving:
            self.look()

    def look(self) -> None:
        """Measure the opening."""
        if not self.has_sensor:
            return
        with self._calling():
            measured = self._gripper.opening()
        if measured is not None:
            self.state, self._state_t = measured, self._clock()

    def age_s(self, now: float) -> float:
        """How old `state` is. Always 0 without a sensor."""
        return now - self._state_t if self.has_sensor else 0.0

    def _wanted(self, value: float) -> float | None:
        """What the input asks for, or None if it asks for nothing now. `command` is only a guess
        until something was asked for, so it must never be sent just because it is there: the
        gripper would open and drop what it holds."""
        if self._behaviour == "proportional":
            if self._continuous:
                # The two ends are always reached, whatever the smallest step is.
                small = abs(value - self.command) < SMALLEST_STEP and value not in (0, 1)
                return None if small and self.known else float(value)
            if value < CLOSE_BELOW:
                return 0.0
            return 1.0 if value > OPEN_ABOVE else None
        pressed = bool(value)
        if self._behaviour == "momentary":
            return 0.0 if pressed else 1.0
        swap = pressed and not self._was_pressed
        self._was_pressed = pressed
        return 1.0 - self.command if swap else None


class TeleopSession:
    """Use as a context manager. However it ends, the FR5 leaves servo mode, then the UR3 leaves
    freedrive, then the gripper closes its connection."""

    def __init__(
        self,
        config: Config,
        enable_motion: bool,
        gripper_input: Callable[[np.void], float | None] | None = None,
        guide_period_s: float | None = None,
    ) -> None:
        """`gripper_input` replaces the operator's button or trigger. It gets the newest snapshot of
        the control process, and None means "leave the gripper as it is". `guide_period_s`: see
        ControlProcess."""
        self.config = config
        self._gripper_input = gripper_input
        self.control = ControlProcess(config, enable_motion, guide_period_s)
        self._enable_motion = enable_motion
        self._workers: list[Worker] = []

    def __enter__(self) -> TeleopSession:
        config = self.config
        # Clean-up runs in the reverse order, also when a later step in here fails.
        with ExitStack() as stack:
            gripper = drivers.make_gripper(config, self._enable_motion)
            self._can_read_while_moving = gripper.can_read_while_moving
            continuous = config.gripper.type == "continuous"
            if self._gripper_input:
                arm = self._connect(stack, gripper)
                self.gripper = GripperControl(gripper, "proportional", continuous, at_once=True)
                self._work(stack, "gripper", 0.01, self._replay_gripper, arm)
            else:
                source = drivers.make_gripper_input(config)
                input_ = self._connect(stack, source)
                arm = self._connect(stack, gripper)
                behaviour = config.inputs.gripper.behaviour
                self.gripper = GripperControl(gripper, behaviour, continuous)

                self._work(stack, "gripper", 0.01, lambda: self._follow(source), arm, input_)
            if gripper.can_read_while_moving:
                self._work(stack, "gripper position", 0.01, self.gripper.look, arm)
            stack.enter_context(self.control)
            self._stack = stack.pop_all()
        return self

    @staticmethod
    def _connect(stack: ExitStack, device: Device) -> _ClosedByTheLast:
        shared = _ClosedByTheLast(device)
        stack.callback(shared.close)
        device.connect()
        return shared

    def _follow(self, source: Button | Axis) -> None:
        """One look at the operator's button or trigger."""
        if isinstance(source, Axis):
            return self.gripper.update(source.position())
        asked = time.monotonic()  # before the call, so that a slow answer counts as old
        sample = read_pedal(source, "gripper button")
        age = asked - sample.t
        if age <= self.config.safety.hold_max_age_s:
            self.gripper.update(sample.pressed)
        elif age <= SILENT_BUTTON_S:
            # Nobody knows whether it is still pressed. The gripper keeps what it has.
            if not self._can_read_while_moving:
                self.gripper.look()
        else:
            raise DriverError(f"the gripper button has given no sign of life for {age:.1f} s")

    def _replay_gripper(self) -> None:
        snapshot = self.control.snapshot()
        if snapshot is None or self._gripper_input is None:
            return
        opening = self._gripper_input(snapshot)
        if opening is not None:
            self.gripper.update(opening)
        elif not self._can_read_while_moving:
            self.gripper.look()

    def _work(
        self, stack: ExitStack, name: str, interval_s: float, tick, *devices: _ClosedByTheLast
    ) -> None:
        """`devices`: what this thread uses."""

        def left() -> None:
            for device in devices:
                device.left()

        for device in devices:
            device.use()
        worker = Worker(name, interval_s, tick, left)
        self._workers.append(worker)
        worker.start()
        stack.callback(worker.stop)

    def __exit__(self, *exc: Any) -> None:
        self._stack.__exit__(*exc)

    def problem(self) -> str | None:
        """Something that ends the session, or None."""
        for worker in self._workers:
            if worker.error:
                return f"{worker.name}: {worker.error}"
        if (hangs := self.gripper.hangs_s(time.monotonic())) > SILENT_GRIPPER_S:
            return f"the gripper has not answered for {hangs:.0f} s"
        if error := self.control.error():  # it may still be cleaning up
            return f"the control process ended\n{error}"
        if not self.control.alive:
            return f"the control process ended\n{self.control.error() or ''}"
        snapshot = self.control.snapshot()
        if snapshot is not None and time.monotonic() - snapshot["t"] > SILENT_S:
            return (
                f"the control process has not answered for {SILENT_S:g} s. IF THE FR5 STILL MOVES, "
                "USE THE EMERGENCY STOP"
            )
        return None
