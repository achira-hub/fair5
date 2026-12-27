"""Trials of a trained model: decides when it may move the FR5, and keeps the results.

    READY    Shows the next instruction. The model is switched off.
    WAITING  Start was pressed. The trial begins with the next press of the pedal.
    RUNNING  The model moves the FR5. Ends with a key, after a time, or when the pedal is released.
    REVIEW   Waits for your verdict. The model is switched off.

It reads no device and no clock, so that every rule can be tested exactly.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path
from typing import Any

from .recorder import DISCARD, NO, QUIT, START_STOP, YES
from .store import append_line, read_lines

RESULTS = "trials.jsonl"
ANY_START = "a start pose from your recordings"


class TrialError(RuntimeError):
    """These results cannot be continued."""


class Stage(Enum):
    READY = "ready"
    WAITING = "waiting"
    RUNNING = "RUNNING"
    REVIEW = "verdict?"
    FINISHED = "finished"


def counted(trials: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Without those that a person did not want to count, and without damaged lines."""
    needed = ("task", "success", "model", "slower", "seconds")
    return [t for t in trials if t.get("counted", True) and all(name in t for name in needed)]


class Trials:
    def __init__(
        self,
        tasks: Sequence[str],
        folder: Path | None,
        model: str,
        longest_s: float,
        say: Callable[[str], None],
        chance: random.Random | None = None,
        slower: int = 1,
        start: Callable[[str], str] = lambda task: ANY_START,
        remark: Callable[[float], str] = lambda seconds: "",
        unfair: Callable[[], str] = lambda: "",
    ) -> None:
        """`start` names the start pose for an instruction, and `remark` adds to what is said at the
        end of a trial. `unfair` says at its end why it cannot count. Without a `folder`, nothing is
        kept: for dry runs. Trials at another speed stay in the file, but they do not count here."""
        self._tasks, self._folder, self._model = tuple(tasks), folder, model
        self._longest_s, self._say = longest_s, say
        self._chance = chance or random.Random()
        self._start, self._remark, self._unfair = start, remark, unfair
        self.cannot_count = ""
        self.hindrance = ""
        """Why a waiting trial cannot begin now, for example an old picture."""
        earlier: list[dict[str, Any]] = read_lines(folder / RESULTS) if folder else []
        if any(trial.get("model") != model for trial in earlier):
            raise TrialError(
                f"{folder} holds the trials of another model, or of the same one served with other "
                "options. Use a new folder for each, or their results would be mixed."
            )
        self._slower, self._count = slower, len(earlier)
        here = [trial for trial in earlier if trial.get("slower") == slower]
        self.done = counted(here)
        """The trials so far, at this speed."""
        self.not_counted = sum(not trial.get("counted", True) for trial in here)
        self._began = self._seconds = 0.0
        self._why = ""
        self.stage = Stage.READY
        self.task = self._next_task()

    @property
    def running(self) -> bool:
        return self.stage is Stage.RUNNING

    @property
    def may_move(self) -> bool:
        """Whether the FR5 may follow a target now."""
        return self.running or (self.stage is Stage.WAITING and not self.hindrance)

    @property
    def number(self) -> int:
        """The number of this trial, or of the next one. The first is 1."""
        return self._count + 1

    def _next_task(self) -> str:
        """One of the instructions with the fewest trials, by chance."""
        count = Counter(trial["task"] for trial in self.done)
        fewest = min(count[t] for t in self._tasks)
        return self._chance.choice([t for t in self._tasks if count[t] == fewest])

    def invite(self) -> None:
        self.stage = Stage.READY
        self._say(
            f"\nTrial {self.number}: {self.task}\n"
            f"  Bring the FR5 to {self._start(self.task)}, with its pendant. Place the objects.\n"
            "  Space: start.  q: quit."
        )

    def step(
        self, now: float, following: bool, why_not: str, key: str | None, facts: Callable[[], dict]
    ) -> None:
        """`following`: whether the FR5 follows its target now, and `why_not` if it does not.
        `facts` gives more values to save with the result."""
        match self.stage:
            case Stage.READY:
                if key == START_STOP:
                    # Also with the pedal down already: only a new press lets the FR5 move.
                    self.stage = Stage.WAITING
                    self._say(
                        "Hold the pedal: the model starts. Release it: it stops.\n"
                        "If you hold it already, release it first."
                    )
                elif key == QUIT:
                    self.stage = Stage.FINISHED
            case Stage.WAITING:
                if key in (START_STOP, DISCARD, QUIT):
                    self._say("Not started.")
                    self.invite()
                elif following and not self.hindrance:
                    self._begin(now)
            case Stage.RUNNING:
                if not following:
                    self.end(now, why_not)
                elif key in (START_STOP, DISCARD, QUIT):
                    self.end(now, "Stopped with a key.")
                elif now - self._began > self._longest_s:
                    self.end(now, f"Stopped after {self._longest_s:g} s.")
            case Stage.REVIEW:
                self._judge(key, facts)

    def _begin(self, now: float) -> None:
        self.stage, self._began = Stage.RUNNING, now
        dry = " Nothing moves, this is a dry run." if self._folder is None else ""
        self._say(f"\aThe model runs.{dry} Release the pedal to stop.")

    def end(self, now: float, why: str) -> None:
        self._why, self._seconds = why, now - self._began
        if self._folder is None:
            self._say(f"\a{why} The model ran for {self._seconds:.1f} s. The FR5 stood still.")
            return self.invite()
        self.stage = Stage.REVIEW
        self.cannot_count = self._unfair()
        if self.cannot_count:
            self._why = why if self.cannot_count in why else f"{why} {self.cannot_count}"
            self._say(f"\a{self._why}\n  This trial does not count. Space: go on.")
            return
        self._say(
            f"\a{why} The model ran for {self._seconds:.1f} s.\n{self._remark(self._seconds)}"
            "  Did it succeed?  y: yes.  n: no.  d: do not count this trial."
        )

    def give_up(self, now: float, facts: Callable[[], dict]) -> None:
        """The program ends. A trial without a verdict is kept as one that does not count."""
        if self._folder and self.running:
            self.end(now, "The program ended.")
        if self._folder and self.stage is Stage.REVIEW:
            self._why = f"{self._why} Nobody said whether it succeeded."
            self._judge(DISCARD, facts)
        self.stage = Stage.FINISHED

    def _judge(self, key: str | None, facts: Callable[[], dict]) -> None:
        if self.cannot_count and key in (START_STOP, YES, NO):
            key = DISCARD
        if key not in (DISCARD, YES, NO):
            return
        trial = {
            "trial": self.number,
            "task": self.task,
            "counted": key != DISCARD,
            "success": key == YES if key != DISCARD else None,
            "seconds": round(self._seconds, 2),
            "ended": self._why,
            "model": self._model,
            "slower": self._slower,
            **facts(),
        }
        if self._folder:
            append_line(self._folder / RESULTS, trial)
        self._count += 1
        if key == DISCARD:
            # It leaves a trace. Otherwise 2 of 10 could look like 2 of 2.
            self.not_counted += 1
            self._say(f"Not counted, {self.not_counted} so far. The results show this number.")
        else:
            self.done.append(trial)
            self.task = self._next_task()
        self.invite()

    def summary(self) -> str:
        if not self.done:
            out = self.not_counted
            return f"No trials yet, and {out} that were not counted." if out else "No trials yet."
        lines = []
        for task in dict.fromkeys(trial["task"] for trial in self.done):
            lines.append(
                f"  {rate([t['success'] for t in self.done if t['task'] == task])}  {task}"
            )
        if len(lines) > 1:
            lines.append(f"  {rate([t['success'] for t in self.done])}  all together")
        speed = f", {self._slower} times slower" if self._slower > 1 else ""
        title = f"Successful trials{speed} (range that fits these results, 95%):"
        if self.not_counted:
            lines.append(f"  {self.not_counted} more trials were not counted")
        return "\n".join([title, *lines])


def rate(results: Sequence[bool]) -> str:
    """The success rate with its 95% Wilson interval, which is right for few trials too."""
    n, k = len(results), sum(results)
    low, high = wilson(k, n)
    return f"{k:3d} of {n:3d} = {k / n:4.0%} ({low:.0%} to {high:.0%})"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """`z`: 1.96 gives the 95% range."""
    centre = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return max(0.0, centre - half), min(1.0, centre + half)
