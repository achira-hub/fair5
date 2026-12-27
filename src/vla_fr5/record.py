"""`vla-fr5 record`: connects the devices, the recorder, the keyboard and the screen."""

from __future__ import annotations

import os
import re
import select
import shutil
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from . import drivers
from .camera import Cameras
from .config import Config, ConfigError, load_config
from .controller import Reason, State
from .mapping import JointLimits
from .messages import explain
from .recorder import DISCARD, NO, QUIT, START_STOP, YES, Moment, Recorder, Stage
from .session import TeleopSession
from .store import Store

KEYS = {" ": START_STOP, "\r": START_STOP, "\n": START_STOP, "y": YES, "n": NO, "d": DISCARD}
KEYS |= {"q": QUIT}
SPECIAL_KEY = re.compile(r"\x1b(?:\[\[?[0-?]*[ -/]*[@-~]|O.|[^\[O])")
BEGUN_KEY = re.compile(r"\x1b(?:\[\[?[0-?]*[ -/]*|O)?$")
SPECIAL_KEY_S = 0.1


class Keyboard:
    """Reads single keys without Enter. Ctrl+C keeps working. Use as a context manager."""

    def __enter__(self) -> Keyboard:
        import termios
        import tty

        if not sys.stdin.isatty():
            raise ConfigError("record needs a keyboard. Start it directly in a terminal.")
        self._file = sys.stdin.fileno()
        self._before = termios.tcgetattr(self._file)
        self._begun, self._begun_at = "", 0.0
        """The beginning of a special key, whose rest has not arrived yet."""
        tty.setcbreak(self._file)
        return self

    def __exit__(self, *_: Any) -> None:
        import termios

        termios.tcsetattr(self._file, termios.TCSADRAIN, self._before)

    def __call__(self) -> str | None:
        """The key pressed last, or None. Never waits."""
        late = time.monotonic() - self._begun_at > SPECIAL_KEY_S
        text, self._begun = "" if late else self._begun, ""
        while select.select([self._file], [], [], 0)[0]:
            if not (data := os.read(self._file, 64)):
                break
            text += data.decode(errors="ignore")
        # An arrow or a function key sends several characters. The last one of "left" is D, which
        # would throw an episode away.
        text = SPECIAL_KEY.sub("", text)
        if begun := BEGUN_KEY.search(text):
            self._begun, self._begun_at = begun[0], time.monotonic()
            text = text[: begun.start()]
        return KEYS.get(text[-1:].lower())


class Screen:
    """Messages, with one status line that is rewritten below them."""

    def __init__(self, show: Callable[[str], None]) -> None:
        self._show = show
        self._status = ""

    def say(self, text: str) -> None:
        self._show(f"\r\x1b[K{text}\n{self._status}")

    def status(self, text: str) -> None:
        # A longer line would wrap, and then every update would scroll the screen.
        self._status = text[: shutil.get_terminal_size().columns - 1]
        self._show(f"\r\x1b[K{self._status}")


def _show(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def check_setup(config: Config) -> str:
    """The robot type for the dataset. Stand-ins and real devices must not be mixed."""
    parts = {
        "leader.driver": config.leader.driver,
        "inputs.hold.driver": config.inputs.hold.driver,
        "inputs.gripper.driver": config.inputs.gripper.driver,
        "gripper.driver": config.gripper.driver,
        **{f"cameras.{name}.driver": c.driver for name, c in config.cameras.items()},
    }
    if not config.motion.all_joints:
        raise ConfigError("motion.joints: all six joints must follow in a recording")
    if not config.cameras:
        raise ConfigError("cameras: a VLA model needs at least one camera")
    if drivers.is_mock(config.follower.driver):
        return "mock"
    if names := [name for name, driver in parts.items() if drivers.is_mock(driver)]:
        raise ConfigError(
            f"{', '.join(names)}: still a mock. The dataset would hold made-up values."
        )
    if set(config.tasks) & set(load_config().tasks):
        raise ConfigError("tasks: write your own instructions in your settings file first")
    return "fr5"


def run_record(
    config: Config,
    folder: Path,
    keep_failures: bool = False,
    stop: Callable[[], bool] = lambda: False,
    keys: Callable[[], str | None] | None = None,
    show: Callable[[str], None] = _show,
    screen: Screen | None = None,
    watch: Callable[[Moment, Recorder], None] = lambda moment, recorder: None,
) -> int:
    """Teleoperate and record until `q`, Ctrl+C or a fault. Saved episodes are safe in any case.
    `watch` is called at every step, for a page that shows more than one line."""
    robot = check_setup(config)
    screen = screen or Screen(show)
    with ExitStack() as stack:
        # The dataset first: it is slow to load, and may refuse these settings.
        store = Store(folder, config, robot)
        stack.callback(store.close)
        store.open()
        failures = None
        if keep_failures:
            failures = Store(folder.with_name(f"{folder.name}_failures"), config, robot)
            stack.callback(failures.close)
            failures.open()
        keyboard = keys or stack.enter_context(Keyboard())
        # Before the arms, because all of this is left in the reverse order. Closing the recorder
        # waits until an episode is saved. Both arms must be at rest before that, not after it.
        recorder = Recorder(config, store, failures, screen.say)
        stack.callback(recorder.close)
        cameras = stack.enter_context(Cameras(drivers.make_cameras(config)))
        session = stack.enter_context(TeleopSession(config, enable_motion=True))
        for place in (store, failures):
            if place:
                place.begin_session(session.control.details, session.gripper.has_sensor)

        screen.say(f"Dataset: {folder}, {sum(store.saved.values())} episodes so far.")
        for task in config.tasks:
            screen.say(f"  {store.saved[task]:3d} x {task}")
        recorder.invite()
        code = _loop(config, session, cameras, recorder, keyboard, screen, stop, watch)
    return 1 if recorder.failed else code


def _loop(
    config: Config,
    session: TeleopSession,
    cameras: Cameras,
    recorder: Recorder,
    keys: Callable[[], str | None],
    screen: Screen,
    stop: Callable[[], bool],
    watch: Callable[[Moment, Recorder], None],
) -> int:
    limits = JointLimits.from_config(config.limits)
    period = 1 / config.dataset.fps
    shown, last, count = Reason.NONE, None, 0
    stepped = float("-inf")
    while recorder.stage is not Stage.FINISHED:
        cameras.wait(1.5 * period)
        if time.monotonic() - stepped < 0.6 * period:
            continue  # a camera that is faster than the recording
        stepped = time.monotonic()
        if stop():
            screen.say("Stopping.")
            return 0
        snapshot, pictures = session.control.snapshot(), cameras.newest()
        if snapshot is None:  # only if the control process died while writing
            screen.say("Stopped: the control process sends no data.")
            return 1
        reason = Reason(int(snapshot["reason"]))
        if reason is not shown and reason not in (Reason.NONE, Reason.RELEASED):
            screen.say(
                explain(
                    reason, snapshot["target_deg"], snapshot["follower_deg"], limits,
                    config.safety.align_tolerance_deg,
                )
            )  # fmt: skip
        shown = reason
        # An episode that was recorded completely still gets its verdict.
        if recorder.stage is not Stage.REVIEW:
            trouble = session.problem() or cameras.problem()
            if trouble or State(int(snapshot["state"])) is State.FAULT:
                screen.say(f"Stopped. {trouble or 'The FR5 does not follow after a fault.'}")
                screen.say("Saved episodes are safe. Fix the cause, then give the same command.")
                return 1

        gripper = session.gripper
        now = time.monotonic()
        moment = Moment(
            now, snapshot, pictures, gripper.state, gripper.command, gripper.age_s(now),
            gripper.known, gripper.has_sensor,
        )  # fmt: skip
        recorder.step(moment, keys())
        watch(moment, recorder)
        if count % 5 == 0:
            screen.status(status_line(snapshot, last, recorder, gripper.state))
            last = snapshot
        count += 1
    return 0


def status_line(now: np.void, last: np.void | None, recorder: Recorder, gripper: float) -> str:
    error = now["target_deg"] - now["follower_deg"]
    worst = int(np.argmax(np.abs(error)))
    rate = 0.0
    if last is not None and now["t"] > last["t"]:
        rate = (now["cycle"] - last["cycle"]) / (now["t"] - last["t"])
    parts = [
        f"[{recorder.stage.value}] episode {recorder.episode}",
        State(int(now["state"])).name.lower(),
        f"J{worst + 1} {error[worst]:+.1f} deg",
        f"{rate:.0f} Hz",
        f"gripper {gripper:.2f}",
    ]
    if recorder.steps:
        parts.append(f"{recorder.steps} steps")
        parts.append(f"dropped pictures {sum(recorder.dropped.values())}")
    if recorder.saving:
        parts.append("saving")
    return "  ".join(parts)
