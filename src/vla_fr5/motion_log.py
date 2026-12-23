"""What the FR5 did during `teleop`, in numbers, so that a first test can be judged."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import Config
from .controller import State
from .episodes import Episode
from .interfaces import Array
from .kinematics import DEFAULT_GENERATION, Workspace
from .validate import measure_lag

LONGEST = 60_000
"""Ten minutes at 100 readings a second."""
NEW_PRESS = 10
"""A gap of this many cycles without commands: the pedal was released in between."""


@dataclass(frozen=True)
class Motion:
    moved_deg: Array
    """How far each joint got during one press of the pedal."""
    fastest_deg_s: Array
    """The fastest command."""
    fastest_tool_mm_s: float
    """The same for the tool point, whose limit may come before that of the joints."""
    tool_by_joint_mm_s: Array
    """How fast each joint alone moved the tool point."""
    error_deg: Array
    """The largest distance from its command."""
    lag_s: float | None
    lag_error_deg: float | None
    """What remains of the error without the delay."""
    late: int
    waiting: int
    """The most commands that waited in the FR5."""
    cut: bool
    """Only the last ten minutes."""


class MotionLog:
    def __init__(self, config: Config, generation: str = DEFAULT_GENERATION) -> None:
        """`generation`: which FR5 it is. Their links are not equally long."""
        self._joints = [j - 1 for j in config.motion.joints]
        self._others = [i for i in range(6) if i not in self._joints]
        self._period_s = config.motion.period_s
        self._tool = Workspace(
            np.array(config.workspace.tool_offset_mm), np.zeros(3), np.zeros(3),
            generation or DEFAULT_GENERATION,
        )  # fmt: skip
        self._rows: deque[np.void] = deque(maxlen=LONGEST)

    def add(self, snapshot: np.void) -> None:
        if snapshot["servo_on"] and not (
            self._rows and self._rows[-1]["cycle"] == snapshot["cycle"]
        ):
            self._rows.append(snapshot)

    def numbers(self) -> Motion | None:
        """What was measured, or None if the FR5 never moved."""
        rows = list(self._rows)
        if len(rows) < 2:
            return None
        command = np.array([r["command_deg"] for r in rows])
        measured = np.array([r["follower_deg"] for r in rows])
        t, cycle = np.array([r["t"] for r in rows]), np.array([r["cycle"] for r in rows])
        # Each press on its own: between two of them, someone may move the FR5 with its pendant.
        steps = np.diff(cycle)
        presses = np.split(np.arange(len(rows)), np.flatnonzero(steps >= NEW_PRESS) + 1)
        near = steps < NEW_PRESS
        speed = np.abs(np.diff(command, axis=0))[near] / (steps[near][:, None] * self._period_s)
        points = self._tool.tool_points(command)
        path = np.linalg.norm(np.diff(points, axis=0), axis=1)[near]
        tool = path / (steps[near] * self._period_s)
        by_joint = np.zeros(6)
        for i in self._joints:
            alone = command[:-1].copy()
            alone[:, i] = command[1:, i]
            way = np.linalg.norm(self._tool.tool_points(alone) - points[:-1], axis=1)[near]
            by_joint[i] = np.max(way / (steps[near] * self._period_s), initial=0.0)
        longest = max(presses, key=len)
        found = measure_lag(
            self._episode(
                [rows[i] for i in longest], command[longest], measured[longest], t[longest]
            )
        )
        return Motion(
            moved_deg=np.max([np.ptp(measured[p], axis=0) for p in presses], axis=0),
            fastest_deg_s=speed.max(axis=0) if len(speed) else np.zeros(6),
            fastest_tool_mm_s=float(tool.max()) if len(tool) else 0.0,
            tool_by_joint_mm_s=by_joint,
            error_deg=np.abs(command - measured).max(axis=0),
            lag_s=found[0] if found else None,
            lag_error_deg=found[1] if found else None,
            late=int(rows[-1]["missed"] - rows[0]["missed"]),
            waiting=max(int(r["queue_len"]) for r in rows),
            cut=len(rows) == LONGEST,
        )

    def report(self) -> str:
        if (m := self.numbers()) is None:
            return "The FR5 was never in motion."
        lines = [
            "",
            "Motion report" + (", last 10 minutes" if m.cut else ""),
            "  Joint     moved   fastest command   largest error",
        ]
        for i in self._joints:
            lines.append(
                f"  J{i + 1}   {m.moved_deg[i]:6.1f} deg {m.fastest_deg_s[i]:11.1f} deg/s "
                f"{m.error_deg[i]:10.2f} deg"
            )
        if self._others:
            stray = m.moved_deg[self._others].max()
            lines.append(f"  The other joints moved by at most {stray:.2f} deg.")
        if m.lag_s is not None:
            lines.append(
                f"  The FR5 follows its command after {m.lag_s * 1000:.0f} ms. Error beyond this "
                f"delay: {m.lag_error_deg:.2f} deg on average."
            )
        else:
            lines.append("  Too little motion to measure the delay.")
        lines.append(f"  Late cycles: {m.late}. Commands waiting in the FR5: at most {m.waiting}.")
        return "\n".join(lines)

    @staticmethod
    def _episode(rows: list[np.void], command: np.ndarray, measured: np.ndarray, t: np.ndarray):
        """The rows in which it followed, in the form that `validate` measures."""
        on = np.array([r["state"] == State.FOLLOWING for r in rows])
        gripper = np.zeros((int(on.sum()), 1))
        ages = {
            name: t[on] - np.array([r[f"{name}_t"] for r in rows])[on]
            for name in ("follower", "command")
        }
        return Episode(
            0, "", 100, np.hstack([measured[on], gripper]), np.hstack([command[on], gripper]),
            t[on], ages,
        )  # fmt: skip
