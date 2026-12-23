"""The recording workflow: decides in every step what to record, save or discard.

    READY      Shows the next instruction. The arms can be used freely.
    WAITING    Start was pressed. Recording begins when the FR5 starts to follow.
    RECORDING  Saves a step 30 times a second. Ends with a key, or when hold-to-run is released.
    REVIEW     Waits for your verdict.

It reads no device and no clock: everything it needs is passed to `step`. So every rule can be
tested exactly.
"""

from __future__ import annotations

import random
import shutil
import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from .config import Config
from .controller import Reason, State
from .dataset_fields import build_frame
from .interfaces import Frame
from .store import Store

MIN_EPISODE_S = 1.5
"""Shorter ones are slips of the finger. pi0.5 also predicts 1.7 s at a time."""
MAX_GAP_STEPS = 2.5
"""LeRobot assumes evenly spaced steps, so an episode with a larger hole is not saved."""
PACE_WITHIN = 0.05
"""The real pace of the steps may differ this much from `dataset.fps`."""
SLOWEST_CAMERA = 0.9
"""A camera with fewer pictures than this share of `dataset.fps` is too slow."""
MAX_SNAPSHOT_AGE_S = 0.05
MAX_GRIPPER_AGE_S = 0.25
"""An older position of the gripper would be recorded in the wrong place."""
FREE_DISK_GB = 5
"""One minute with two cameras needs about 2 GB until the video is made."""


class Stage(Enum):
    READY = "ready"
    WAITING = "waiting"
    RECORDING = "RECORDING"
    REVIEW = "verdict?"
    FINISHED = "finished"


START_STOP, YES, NO, DISCARD, QUIT = "start/stop", "y", "n", "d", "q"


@dataclass(frozen=True)
class Moment:
    """What the devices said at one step."""

    now: float
    snapshot: np.void
    pictures: dict[str, Frame]
    gripper_state: float
    gripper_command: float
    gripper_age_s: float = 0.0
    gripper_known: bool = True
    gripper_measured: bool = True
    """False without a sensor. `gripper_state` is then only the last command."""


class Recorder:
    def __init__(
        self,
        config: Config,
        store: Store,
        failures: Store | None,
        say: Callable[[str], None],
        chance: random.Random | None = None,
    ) -> None:
        self._config, self._store, self._failures, self._say = config, store, failures, say
        self._chance = chance or random.Random()
        self._period = 1 / config.dataset.fps
        self._thread = ThreadPoolExecutor(1, "save", initializer=_work_in_the_background)
        self._saving: tuple[Future[None], str | None] | None = None
        self._began = self._last = 0.0
        self._why = ""
        self.failed = False
        """An episode could not be saved."""
        self.dropped: dict[str, int] = {}
        """Pictures that each camera left out during this episode."""
        self._first: dict[str, Frame] = {}
        self._newest: dict[str, Frame] = {}
        self._late = 0
        self._told: float | None = None
        """What the gripper was told one step before, also while nothing is recorded."""
        self.stage = Stage.READY
        self.task = self._next_task()

    @property
    def steps(self) -> int:
        return self._store.steps if self.stage in (Stage.RECORDING, Stage.REVIEW) else 0

    @property
    def saving(self) -> bool:
        return self._saving is not None

    @property
    def episode(self) -> int:
        """The number of this episode, or of the next one. The first is 1."""
        return sum(self._store.saved.values()) + 1

    def invite(self) -> None:
        """Tell the operator what comes next."""
        self._say(
            f"\nEpisode {self.episode}: {self.task}\n"
            "  Put the objects in new places and line up the arms.\n"
            "  Space: start.  q: quit."
        )

    def step(self, m: Moment, key: str | None) -> None:
        self._look_at_saving(wait=False)
        match self.stage:
            case Stage.READY:
                if key == START_STOP:
                    self._start(m)
                elif key == QUIT:
                    self.stage = Stage.FINISHED
            case Stage.WAITING:
                if key in (START_STOP, DISCARD, QUIT):
                    self._say("Not started.")
                    self._ready()
                elif _following(m):
                    self._begin(m)
            case Stage.RECORDING:
                self._record(m, key)
            case Stage.REVIEW:
                self._judge(key)
        self._told = m.gripper_command

    # --- starting -------------------------------------------------------------------------------

    def _next_task(self) -> str:
        """One of the instructions with the fewest episodes, by chance. So they stay balanced."""
        saved = self._store.saved
        fewest = min(saved[t] for t in self._config.tasks)
        return self._chance.choice([t for t in self._config.tasks if saved[t] == fewest])

    def _ready(self) -> None:
        self.stage = Stage.READY
        self.invite()

    def _start(self, m: Moment) -> None:
        free_gb = shutil.disk_usage(self._store.root).free / 1e9
        if self.saving:
            self._say("The last episode is still being saved. Wait a moment.")
        elif free_gb < FREE_DISK_GB:
            self._say(f"Only {free_gb:.1f} GB of disk space is free. Free at least {FREE_DISK_GB}.")
        elif not m.gripper_known:
            self._say(
                "Use the gripper input once first. This gripper has no sensor, so the program does "
                "not know yet whether it is open."
            )
        elif _following(m):
            self._begin(m)
        else:
            self.stage = Stage.WAITING
            self._say("Recording starts when you press hold-to-run. Release it to end.")

    def _begin(self, m: Moment) -> None:
        self.stage = Stage.RECORDING
        self._began = self._last = m.now
        self._why, self._late = "", 0
        self.dropped = dict.fromkeys(self._config.cameras, 0)
        self._first, self._newest = m.pictures, {}
        self._say("\aRecording. Space: stop.  d: discard and redo.")
        self._record(m, None)

    # --- recording ------------------------------------------------------------------------------

    def _record(self, m: Moment, key: str | None) -> None:
        if broken := self._broken(m):
            self._throw_away(f"\aNot saved: {broken}")
        elif key == DISCARD:
            self._throw_away("Discarded.")
        elif not _following(m):
            self._stop(_WHY_STOPPED.get(Reason(int(m.snapshot["reason"])), "The FR5 stopped."))
        elif key == START_STOP:
            self._stop("Stopped.")
        elif m.now - self._began > self._config.dataset.max_episode_s:
            self._stop(f"Stopped after {self._config.dataset.max_episode_s:g} s.")
        else:
            self._add(m)

    def _broken(self, m: Moment) -> str:
        """Why this episode cannot be used, or an empty text."""
        s = m.snapshot
        # A fault of the UR3 or of this computer lets the FR5 slow down first. That is a fault too.
        if State(int(s["state"])) is State.FAULT or s["reason"] >= Reason.LEADER_STALE:
            return "a fault stopped the FR5."
        if not 0 <= m.now - s["t"] <= MAX_SNAPSHOT_AGE_S:
            return "the control loop was silent."
        if m.now - self._last > MAX_GAP_STEPS * self._period:
            return f"this computer was too slow and lost {(m.now - self._last) * 1000:.0f} ms."
        for name, picture in m.pictures.items():
            if not 0 <= m.now - picture.t <= self._config.dataset.max_picture_age_s:
                return f"the {name} camera gave no new picture for {m.now - picture.t:.2f} s."
        if not m.gripper_age_s <= MAX_GRIPPER_AGE_S:
            return (
                f"the gripper gave no new position for {m.gripper_age_s:.2f} s. Its driver "
                "probably waits until the gripper has finished moving. See "
                "`can_read_while_moving` in interfaces.py."
            )
        return ""

    def _add(self, m: Moment) -> None:
        # Without a sensor, the newest command would be state and action at once, and a model would
        # only learn to copy it. When it runs, it sees the command from before.
        before = m.gripper_command if self._told is None else self._told
        state = m.gripper_state if m.gripper_measured else before
        self._store.add(
            build_frame(
                m.snapshot,
                m.pictures,
                state,
                m.gripper_command,
                self.task,
                m.now,
                m.gripper_age_s,
            )
        )
        for name, before in self._newest.items():
            picture = m.pictures[name]
            if came := picture.index - before.index:
                expected = round((picture.t - before.t) * self._config.cameras[name].fps)
                self.dropped[name] += max(0, expected - came)
        self._newest = m.pictures
        self._late += m.now - self._last > 1.5 * self._period
        self._last = m.now

    def _stop(self, why: str) -> None:
        steps = self._store.steps
        if steps < MIN_EPISODE_S / self._period:
            self._throw_away(f"\a{why} Not saved: shorter than {MIN_EPISODE_S:g} s.")
            return
        if slow := self._too_slow():
            self._throw_away(f"\a{why} Not saved: {slow}")
            return
        self._why, self.stage = why, Stage.REVIEW
        self._say(
            f"\a{why} {steps * self._period:.1f} s recorded.\n"
            "  Did it succeed?  y: yes, save.  n: no, a failure.  d: discard and redo."
        )

    def _too_slow(self) -> str:
        fps = self._config.dataset.fps
        for name, last in self._newest.items():
            first = self._first[name]
            rate = (last.index - first.index) / max(last.t - first.t, 1e-9)
            if rate < SLOWEST_CAMERA * fps:
                return (
                    f"the {name} camera gave {rate:.1f} pictures a second instead of {fps}. In "
                    "weak light many cameras slow down."
                )
        pace = (self._store.steps - 1) / (self._last - self._began)
        if abs(pace / fps - 1) > PACE_WITHIN:
            return f"it has {pace:.1f} steps a second instead of {fps}."
        return ""

    def _throw_away(self, text: str) -> None:
        self._store.discard()
        self._say(text)
        self._ready()

    # --- the verdict ----------------------------------------------------------------------------

    def _judge(self, key: str | None) -> None:
        if key == DISCARD:
            self._throw_away("Discarded.")
        elif key == YES:
            self._store.saved[self.task] += 1  # taken back if saving fails
            self._saving = self._thread.submit(self._store.save, self._note("success")), self.task
            self._say("Saving in the background.")
            self.task = self._next_task()
            self._ready()
        elif key == NO:
            if self._failures is None:
                self._store.discard()
                self._say("Failure: not saved.")
            else:
                note = self._note("failure")
                self._saving = (
                    self._thread.submit(self._store.copy_to, self._failures, note),
                    None,
                )
                self._say(f"Failure: saving in {self._failures.root}.")
            self.task = self._next_task()
            self._ready()

    def _note(self, result: str) -> dict[str, Any]:
        return {
            "result": result,
            "task": self.task,
            "ended": self._why,
            "steps_late": self._late,
            "dropped_pictures": dict(self.dropped),
        }

    def _look_at_saving(self, wait: bool) -> None:
        if self._saving is None or not (wait or self._saving[0].done()):
            return
        (future, task), self._saving = self._saving, None
        try:
            future.result()
        except Exception as e:
            if task is not None:
                self._store.saved[task] -= 1
            self._say(f"\aSAVING FAILED: {e}\nThe episodes before it are safe.")
            self.failed, self.stage = True, Stage.FINISHED

    # --- ending ---------------------------------------------------------------------------------

    def close(self) -> None:
        """Finish a running save. An episode without a verdict is discarded."""
        if self.saving:
            self._say("Both arms have stopped. The last episode is still being saved. Wait.")
        self._look_at_saving(wait=True)
        self._thread.shutdown()
        if self._store.steps:
            self._store.discard()
            self._say("The unfinished episode was discarded.")


_WHY_STOPPED = {
    Reason.RELEASED: "Hold-to-run was released.",
    Reason.LEADER_GAP: "The UR3 got too far ahead of the FR5.",
    Reason.WORKSPACE: "The tool reached the edge of the workspace.",
}


def _following(m: Moment) -> bool:
    return State(int(m.snapshot["state"])) is State.FOLLOWING and bool(m.snapshot["command_valid"])


def _work_in_the_background() -> None:
    """Making videos needs much computing time. The control loop must always come first."""
    if sys.platform == "linux":
        import os
        import threading

        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
