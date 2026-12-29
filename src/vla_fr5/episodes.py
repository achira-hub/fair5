"""Reads recorded episodes back, for `validate` and `replay`. Never changes a dataset."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .interfaces import Array
from .store import (
    EPISODES,
    JOURNAL,
    SESSIONS,
    StoreError,
    library_cache,
    quiet_libraries,
    read_lines,
)

GRIPPER = 6
LEFT_OUT, LEFT_OUT_BEFORE = "meta/vla_fr5_left_out.json", "left_out.json"


@dataclass(frozen=True)
class Video:
    """Where the pictures of one episode are."""

    path: Path
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Episode:
    number: int
    task: str
    fps: float
    state: Array
    """Steps x 7: the measured joints in degrees, then the gripper from 0 to 1."""
    action: Array
    """The same for the command."""
    time_s: Array
    """The real time of each step."""
    ages_s: dict[str, Array] = field(default_factory=dict)
    """How old each reading was: "leader", "follower", "command", "gripper" and every camera."""
    videos: dict[str, Video] = field(default_factory=dict)
    note: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    """The settings it was recorded with."""
    robots: dict[str, Any] = field(default_factory=dict)
    """What the robots said about themselves then."""

    @property
    def duration_s(self) -> float:
        return (len(self.action) - 1) / self.fps


@dataclass(frozen=True)
class Recording:
    root: Path
    robot_type: str
    episodes: list[Episode]


def load(root: Path) -> Recording:
    """Everything except the pictures. An hour of recording needs about 20 MB."""
    root = root.resolve()
    if not (root / "meta" / "info.json").is_file():
        raise StoreError(f"{root} is not a dataset")
    if (root / JOURNAL / "files.json").exists():
        raise StoreError(
            f"{root}: an episode is being saved, or saving was interrupted. Wait, or repair it by "
            "starting and quitting `record` with this folder."
        )
    if not json.loads((root / "meta" / "info.json").read_text())["total_episodes"]:
        raise StoreError(f"{root} has no episodes yet")
    quiet_libraries()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with tempfile.TemporaryDirectory(prefix="vla-fr5-") as cache, library_cache(cache):
        data = LeRobotDataset(f"local/{root.name}", root=root, video_backend="pyav")
        meta = data.meta
        cameras = [key.removeprefix("observation.images.") for key in meta.video_keys]
        ages = {n: f"debug.{n}_age_s" for n in ("leader", "follower", "command", *cameras)}
        if "debug.gripper_age_s" in meta.features:  # not in the oldest recordings
            ages["gripper"] = "debug.gripper_age_s"
        needed = ["observation.state", "action", "debug.time_s", *ages.values()]
        if missing := [name for name in needed if name not in meta.features]:
            raise StoreError(
                f"{root} was not recorded by this program: {', '.join(missing)} missing"
            )
        # Not with_format("numpy"): that rounds times to 32 bits, which is 60 ms after 11 days.
        table = data.hf_dataset.select_columns(needed).with_format("arrow")[:]
        columns = {name: np.array(table[name].to_pylist(), float) for name in needed}
        listed: Any = meta.episodes
        statistics = [name for name in listed.column_names if name.startswith("stats/")]
        rows = [dict(row) for row in listed.remove_columns(statistics)]
        paths = {
            (row["episode_index"], key): root / meta.get_video_file_path(row["episode_index"], key)
            for row in rows
            for key in meta.video_keys
        }

    notes = {line["episode"]: line for line in read_lines(root / EPISODES)}
    sessions = {line["session"]: line for line in read_lines(root / SESSIONS)}
    episodes = []
    for row in rows:
        number = row["episode_index"]
        part = slice(row["dataset_from_index"], row["dataset_to_index"])
        note = notes.get(number, {})
        episodes.append(
            Episode(
                number=number,
                task=" / ".join(row["tasks"]),
                fps=meta.fps,
                state=_degrees(columns["observation.state"][part]),
                action=_degrees(columns["action"][part]),
                time_s=columns["debug.time_s"][part].reshape(-1),
                ages_s={name: columns[key][part].reshape(-1) for name, key in ages.items()},
                videos={
                    name: Video(
                        paths[number, f"observation.images.{name}"],
                        row[f"videos/observation.images.{name}/from_timestamp"],
                        row[f"videos/observation.images.{name}/to_timestamp"],
                    )
                    for name in cameras
                },
                note=note,
                settings=sessions.get(note.get("session"), {}).get("config", {}),
                robots=sessions.get(note.get("session"), {}).get("robots", {}),
            )
        )
    return Recording(root, meta.robot_type or "", episodes)


def report_folder(root: Path) -> Path:
    """What programs say about a recording is beside it, never inside."""
    return root.with_name(f"{root.name}_report")


def identity(root: Path) -> str:
    """Tells one recording from another, also when it gets another name, or another one gets the
    same name."""
    for name in (SESSIONS, "meta/info.json"):  # LeRobot's own tools drop the first
        if (file := root / name).is_file():
            first = file.read_text(encoding="utf-8").split("\n{")[0]
            return hashlib.sha256(first.encode()).hexdigest()[:12]
    return ""


def left_out(root: Path) -> list[int]:
    """The episodes of this recording that a person left out on the page. They are noted inside it,
    so that they come along when it is copied to the training computer."""
    if (file := root / LEFT_OUT).exists():
        try:
            numbers = json.loads(file.read_text(encoding="utf-8"))["episodes"]
            if not isinstance(numbers, list):  # a text would give one number for each letter
                raise TypeError("it has no list of episodes")
            return [int(n) for n in numbers]
        except (OSError, ValueError, KeyError, TypeError) as e:
            # An empty list would mean that every episode is good, and the next tick would save it.
            raise StoreError(
                f"{file} cannot be read ({e}). It says which episodes somebody left out. Correct "
                "it, or delete it and tick them again"
            ) from e
    own = report_folder(root) / LEFT_OUT_BEFORE  # beside it, where they were noted before
    for file in (own, *sorted(root.parent.glob(f"*_report/{LEFT_OUT_BEFORE}"))):
        if file.is_file():
            noted = json.loads(file.read_text(encoding="utf-8"))
            if isinstance(noted, list):  # from before the recording was noted as well
                noted = {"recording": identity(root) if file == own else "", "episodes": noted}
            if noted["recording"] == identity(root):
                return noted["episodes"]
    return []


def leave_out(root: Path, numbers: Iterable[int]) -> None:
    file = root / LEFT_OUT
    new = file.with_suffix(".new")
    noted = {"episodes": sorted(numbers)}
    new.write_text(json.dumps(noted), encoding="utf-8")
    new.replace(file)


def _degrees(rows: Array) -> Array:
    rows = rows.copy()
    rows[:, :GRIPPER] = np.degrees(rows[:, :GRIPPER])
    return rows
