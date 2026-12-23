"""Checks a recorded dataset before it is used for training. Never changes it."""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets import LeRobotDataset

JOINT_NAMES = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]
STATE, ACTION = "observation.state", "action"
GRIPPER = 6
# A joint that moves less than this has a tiny value range, so its noise would be blown up to the
# full input range of the model.
MIN_RANGE_RAD = float(np.radians(2))

_GOOD_EPISODES = 100  # NVIDIA's advice for one simple task
_FLICKER_S = 0.3
_FASTEST_LAG_S = 0.015  # no robot gets there sooner after its command
_LONGEST_LAG_S = 0.3
_REST_S = 1.5  # when the gripper command has been the same for so long, its sensor has reacted
_CALM_S = 0.3  # standing still for so long, the first movement after a command belongs to it
_IDLE_S = 2.0
_IDLE_RAD = 0.01


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    episodes: int = 0
    frames: int = 0
    tasks: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [f"{self.episodes} episodes, {self.frames} frames"]
        lines += [f"  {count} x {task}" for task, count in self.tasks.items()]
        lines += [f"ERROR    {e}" for e in self.errors]
        lines += [f"WARNING  {w}" for w in self.warnings]
        lines.append("Not usable for training." if self.errors else "Usable for training.")
        return "\n".join(lines)


def open_dataset(root: Path) -> LeRobotDataset:
    """Open a dataset from disk. Without this check LeRobot would look for it on the internet."""
    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"{root} is not a LeRobot dataset (no meta/info.json)")
    return LeRobotDataset("local/fr5", root=root)


def check_dataset(root: Path, exclude: Iterable[int] = ()) -> Report:
    """`exclude`: episodes that will not be used, so nothing in them matters."""
    dataset = open_dataset(root)
    meta, exclude = dataset.meta, set(exclude)
    used = [e for number, e in enumerate(meta.episodes) if number not in exclude]
    frames = sum(e["dataset_to_index"] - e["dataset_from_index"] for e in used)
    report = Report(episodes=len(used), frames=frames)
    if not used:
        report.errors.append("no episode is left")
        return report
    for tasks in (e["tasks"] for e in used):
        task = tasks[0] if tasks else ""
        report.tasks[task] = report.tasks.get(task, 0) + 1

    _check_fields(meta.features, report)
    if report.errors:
        return report
    table = pd.concat(
        pd.read_parquet(p, columns=["episode_index", "index", STATE, ACTION])
        for p in sorted((root / "data").glob("*/*.parquet"))
    ).sort_values("index")
    table = table[~table["episode_index"].isin(exclude)]
    state, action = np.stack(table[STATE].tolist()), np.stack(table[ACTION].tolist())
    _check_values(state, action, report)
    if report.errors:
        return report
    _check_episodes(table["episode_index"].to_numpy(), state, action, meta.fps, report)
    _check_video(dataset, report, exclude)

    for task, count in report.tasks.items():
        if not task.strip():
            report.errors.append(f"{count} episodes have no instruction")
        elif count < _GOOD_EPISODES:
            report.warnings.append(
                f"only {count} episodes of '{task}'. NVIDIA advises at least {_GOOD_EPISODES}"
            )
    return report


def _check_fields(features: dict, report: Report) -> None:
    for key in (STATE, ACTION):
        if key not in features:
            report.errors.append(f"field {key} is missing")
        elif list(features[key]["names"] or []) != JOINT_NAMES:
            report.errors.append(f"{key} must hold {JOINT_NAMES}, not {features[key]['names']}")
    videos = {k: f for k, f in features.items() if f["dtype"] == "video"}
    if not videos:
        report.errors.append("there are no camera videos")
    for key, feature in videos.items():
        codec = (feature.get("info") or {}).get("video.codec")
        if codec != "h264":
            report.warnings.append(
                f"{key} is saved as {codec}. LeRobot reads it, NVIDIA's own tools may not"
            )


def _check_values(state: np.ndarray, action: np.ndarray, report: Report) -> None:
    for key, values in ((STATE, state), (ACTION, action)):
        if not np.isfinite(values).all():
            report.errors.append(f"{key} has missing or infinite values")
            continue
        if np.abs(values[:, :GRIPPER]).max() > 2 * np.pi:
            report.errors.append(f"{key} goes beyond one full turn. Is it in degrees?")
        low, high = values[:, GRIPPER].min(), values[:, GRIPPER].max()
        if low < 0 or high > 1:
            report.errors.append(f"{key}: gripper is {low:.2f} to {high:.2f}, outside 0 to 1")


def _check_episodes(
    episode: np.ndarray, state: np.ndarray, action: np.ndarray, fps: float, report: Report
) -> None:
    flicker, idle, constant, ignored, copied, lags = [], [], [], [], [], []
    for number in np.unique(episode):
        rows, measured = action[episode == number], state[episode == number]
        # Only the joints: a gripper that was measured would hide that the angles are copied.
        gap = np.abs(measured[:, :GRIPPER] - rows[:, :GRIPPER])
        if len(rows) > 1 and gap.max() <= 1e-6:
            copied.append(int(number))
        if (lag := _lag_s(measured[:, :GRIPPER], rows[:, :GRIPPER], fps)) is not None:
            lags.append(lag)
        if _gripper_ignores(measured[:, GRIPPER], rows[:, GRIPPER], fps):
            ignored.append(int(number))
        closed = rows[:, GRIPPER] < 0.5
        changes = np.flatnonzero(np.diff(closed))
        if len(changes) == 0:
            constant.append(int(number))
        elif len(changes) > 1 and np.diff(changes).min() < _FLICKER_S * fps:
            flicker.append(int(number))
        if max(_still(rows), _still(rows[::-1])) > _IDLE_S * fps:
            idle.append(int(number))
    if copied:
        report.errors.append(
            f"state and action are identical in episodes {copied}, so the model would learn to copy"
        )
    if lags and (lag := float(np.median(lags))) < _FASTEST_LAG_S:
        report.errors.append(
            f"the arm follows its command after {lag * 1000:.0f} ms. No robot is so fast, so its "
            "angles were probably not measured, or state and action are swapped"
        )
    if ignored:
        report.errors.append(
            f"the gripper sensor does not follow its command in episodes {ignored}. Is it stuck, "
            "or are 0 and 1 swapped?"
        )
    if flicker:
        report.warnings.append(f"the gripper switches twice within {_FLICKER_S} s in {flicker}")
    if constant:
        report.warnings.append(f"the gripper never opens or closes in episodes {constant}")
    if idle:
        report.warnings.append(f"no motion for over {_IDLE_S:.0f} s at start or end of {idle}")

    low, high = np.quantile(state[:, :GRIPPER], [0.01, 0.99], axis=0)
    for joint in np.flatnonzero(high - low < MIN_RANGE_RAD):
        report.warnings.append(
            f"joint {joint + 1} moves less than {np.degrees(MIN_RANGE_RAD):.0f} degrees in all data"
        )


def _lag_s(state: np.ndarray, action: np.ndarray, fps: float) -> float | None:
    """How long after its command the arm gets there. None if it hardly moves."""
    moving = np.ptp(action, axis=0) > np.radians(1)
    t = np.arange(len(action)) / fps
    inside = (t > t[0] + _LONGEST_LAG_S) & (t < t[-1] - _LONGEST_LAG_S)
    if not moving.any() or inside.sum() < 10:
        return None

    def error(lag: float, beside: bool = False) -> float:
        """`beside`: without what is the same all the time."""
        shifted = [np.interp(t[inside] - lag, t, action[:, i]) for i in np.flatnonzero(moving)]
        away = np.array(shifted).T - state[inside][:, moving]
        return float(np.sqrt(np.mean((away - away.mean(axis=0) * beside) ** 2)))

    lags = np.arange(-_LONGEST_LAG_S, _LONGEST_LAG_S, 0.002)
    errors = np.array([error(lag) for lag in lags])
    best = int(np.argmin(errors))
    if lags[best] < _FASTEST_LAG_S:
        # As in `vla-fr5 validate`: an arm that stands a little beside its command all the time
        # looks too fast if it hardly moves. So only if no possible delay fits nearly as well.
        beside = np.array([error(lag, True) for lag in lags])
        possible = lags >= _FASTEST_LAG_S
        if beside[possible].min() <= 1.2 * beside[~possible].min() + np.radians(0.005):
            best = int(np.flatnonzero(possible)[np.argmin(errors[possible])])
    return float(lags[best])


def _gripper_ignores(state: np.ndarray, command: np.ndarray, fps: float) -> bool:
    """The same rules as in `vla-fr5 validate`: src/vla_fr5/validate.py. A gripper that is told to
    close may stand still for ever, because it holds something."""
    if _moves_away(state, command, fps) or (np.ptp(command) > 0.5 and np.ptp(state) < 0.01):
        return True
    rest = round(_REST_S * fps)
    still = [i for i in range(rest, len(command)) if np.ptp(command[i - rest : i + 1]) < 0.02]
    ends = [i for i in still if i + 1 not in set(still)]
    for a, b in itertools.pairwise(ends):
        asked = command[b] - command[a]
        if abs(asked) <= 0.3:
            continue
        moved = (state[b] - state[a]) * np.sign(asked)
        opens = state[b] < command[b] - 0.1 and moved < 0.05
        closes = asked < 0 and min(state[a], command[a]) > 0.9 and moved < 0.01
        if opens or closes:
            return True
    return False


def _moves_away(state: np.ndarray, command: np.ndarray, fps: float) -> bool:
    """Whether the first movement after a command goes the wrong way: 0 and 1 are swapped."""
    calm, longest = max(2, round(_CALM_S * fps)), round(_REST_S * fps)
    for i in range(calm, len(command) - calm):
        asked = command[i + calm - 1] - command[i - 1]
        if (
            command[i] == command[i - 1] or abs(asked) <= 0.3
            or np.ptp(command[i - calm : i]) > 0.02 or np.ptp(state[i - calm : i]) > 0.02
        ):  # fmt: skip
            continue
        way = np.sign(asked)
        later = command[i : i + longest] * way
        back = np.flatnonzero(later < np.maximum.accumulate(later) - 0.1)
        until = i + (back[0] if len(back) else len(later))
        moved = (state[i:until] - state[i - 1]) * way
        if len(moved) and moved.min() < -0.05 and moved.max() < 0.02:
            return True
    return False


def _still(rows: np.ndarray) -> int:
    """How many steps pass before anything moves."""
    moved = np.abs(rows - rows[0]).max(axis=1) > _IDLE_RAD
    return int(moved.argmax()) if moved.any() else len(rows)


def _check_video(dataset: LeRobotDataset, report: Report, exclude: set[int]) -> None:
    """Read the first and last picture of every episode, for every camera."""
    frozen: dict[str, list[int]] = {}
    for number, episode in enumerate(dataset.meta.episodes):
        if number in exclude:
            continue
        first, last = episode["dataset_from_index"], episode["dataset_to_index"] - 1
        try:
            start, end = dataset[first], dataset[last]
        except Exception as e:  # any decoder error means this episode cannot be used
            report.errors.append(f"the video of episode {number} cannot be read: {e}")
            continue
        for key in dataset.meta.video_keys:
            if last > first and bool((start[key] == end[key]).all()):
                frozen.setdefault(key, []).append(number)
    for key, episodes in frozen.items():
        report.warnings.append(f"{key} shows the same picture at start and end of {episodes}")
