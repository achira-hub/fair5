"""Where the recorded episodes begin, so that a trial can begin there too.

A model has only ever started from poses like these. From another one it may do nothing, or move in
a wrong direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ConfigError
from .episodes import GRIPPER, load
from .interfaces import Array

NEAR_DEG = 5.0
"""A joint may be this far outside the recorded range. Demonstrations differ by about as much."""


@dataclass(frozen=True)
class StartPose:
    low_deg: Array
    middle_deg: Array
    high_deg: Array

    def off_deg(self, joints_deg: Array) -> Array:
        """How far each joint is outside the range of the recorded starts. 0 is inside."""
        below = np.minimum(0, joints_deg - (self.low_deg - NEAR_DEG))
        above = np.maximum(0, joints_deg - (self.high_deg + NEAR_DEG))
        return below + above

    def compare(self, joints_deg: Array) -> str:
        """For the status line."""
        off = self.off_deg(joints_deg)
        if not off.any():
            return "start pose OK"
        worst = int(np.argmax(np.abs(off)))
        turn = self.middle_deg[worst] - joints_deg[worst]
        return f"start pose: turn J{worst + 1} by {turn:+.0f} deg"

    def __str__(self) -> str:
        return "  ".join(f"J{i + 1} {deg:.0f}" for i, deg in enumerate(self.middle_deg))


def read_start_poses(folder: Path, tasks: tuple[str, ...]) -> dict[str, StartPose]:
    """The usual start of each instruction. Refuses instructions that were never recorded, because
    a model knows only the exact words of its recordings."""
    starts: dict[str, list[Array]] = {}
    for episode in load(folder).episodes:
        starts.setdefault(episode.task, []).append(episode.state[0, :GRIPPER])
    if unknown := unknown_tasks(tasks, starts):
        raise ConfigError(unknown)
    return {
        task: StartPose(np.min(rows, axis=0), np.median(rows, axis=0), np.max(rows, axis=0))
        for task, rows in starts.items()
    }


def unknown_tasks(tasks: tuple[str, ...], recorded: dict[str, list[Array]] | list[str]) -> str:
    """What to say if an instruction was not recorded, or an empty text."""
    unknown = [task for task in tasks if task not in recorded]
    if not unknown:
        return ""
    known = "\n".join(f"  - {task}" for task in dict.fromkeys(recorded))
    return (
        f'tasks: "{unknown[0]}" is not in the recording. The model knows only these words, so '
        f"copy them exactly into your settings:\n{known}"
    )
