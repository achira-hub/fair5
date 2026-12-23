"""Reads the log of a training run: how far it is, and why it stopped.

It does not repeat LeRobot's `eval_loss`. For models like pi0.5 and GR00T this can rise while the
actions get better, so it would only mislead. `evaluate` measures the actions themselves.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

MARK = "vla-fr5-train: "
"""Starts our own lines in the log. LeRobot rounds its step numbers (`step:2K`), so we note where a
run begins and count from there."""
ALIVE_S = 120.0
"""A running training touches its log at least this often."""

_LOSS = re.compile(r"\bstep:\S+ .*?\bloss:([\d.einfa+-]+)")
_STEP_S = re.compile(r"\bstep_s:([\d.]+)")
_SAVED = re.compile(r"\bCheckpoint policy after step (\d+)")


@dataclass
class Progress:
    step: int = 0
    steps: int = 0
    loss: float | None = None
    step_s: float | None = None
    code: int | None = None
    """The result of the last attempt, once it has ended."""
    every: int = 1

    def read(self, line: str) -> str | None:
        """Take in one line of the log. The answer is what is worth telling at once."""
        if line.startswith(MARK):
            note = json.loads(line.removeprefix(MARK))
            if "code" in note:
                self.code = note["code"]
            else:
                self.step, self.steps, self.every = note["start"], note["steps"], note["every"]
                self.code = None
        elif found := _SAVED.search(line):
            self.step = int(found[1])
            return f"Step {self.step}: saving a checkpoint"
        elif found := _LOSS.search(line):
            self.step += self.every
            self.loss = float(found[1])
            if speed := _STEP_S.search(line):
                self.step_s = float(speed[1])
        return None

    @property
    def finished(self) -> bool:
        return self.code == 0 and self.step >= self.steps > 0

    def __str__(self) -> str:
        if not self.steps:
            return "starting"
        text = f"step {self.step} of {self.steps} ({self.step / self.steps:.0%})"
        if self.loss is not None:
            text += f", loss {self.loss:.3f}"
        if self.step_s and self.step < self.steps:
            text += f", {duration((self.steps - self.step) * self.step_s)} left"
        return text


def read_log(path: Path) -> Progress:
    progress = Progress()
    if path.is_file():
        with open(path, encoding="utf-8", errors="replace") as file:
            for line in file:
                progress.read(line)
    return progress


def is_running(path: Path, progress: Progress) -> bool:
    return path.is_file() and progress.code is None and time.time() - path.stat().st_mtime < ALIVE_S


def duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "less than a minute"
    if minutes < 60:
        return f"about {minutes} min"
    return f"about {minutes // 60} h {minutes % 60:02d} min"


def explain_failure(log: str, code: int) -> str:
    """What to do about a training that ended with an error."""
    if "OutOfMemoryError" in log or "CUDA out of memory" in log:
        return (
            "The GPU ran out of memory. Is another program using it? If not, start a new run with "
            "a smaller batch, for example --batch_size=4 "
            "--accelerator.gradient_accumulation.steps=8 --name NEW-NAME"
        )
    if "No space left on device" in log or "Disk quota exceeded" in log:
        return (
            "The disk is full. Delete old runs or the selftest folder, then give the same command "
            "again. For a new run, --checkpoints 4 needs less space."
        )
    if code in (-9, 137):
        return (
            "The system stopped the program, most likely because the main memory was full. Ask for "
            "more in server/run.sh (--mem). Then give the same command again."
        )
    if code in (-15, -2, 130, 143):
        return "It was stopped from outside. Give the same command again to continue."
    last = [line for line in log.strip().splitlines() if not line.startswith(MARK)][-12:]
    return "\n".join(["The last lines of the log:", *(f"  {line}" for line in last)])
