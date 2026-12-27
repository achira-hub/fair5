"""Recordings and results, for looking at them on the page. A recording is never changed."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from ..bench.data import folder_named
from ..config import ConfigError
from ..episodes import Episode, leave_out, left_out, load
from ..results import compared, never_counted, ranked, read_groups
from ..trials import RESULTS, TrialError, rate, wilson
from ..validate import Result, validate


class Library:
    def __init__(self, recordings: Path, results: Path) -> None:
        self.recordings, self.results = recordings, results
        self._lock = threading.Lock()
        self._one_tick = threading.Lock()
        self._open: dict[str, tuple[float, list[Result]]] = {}

    def names(self) -> list[dict[str, Any]]:
        """Every recording, the newest first. Reads only their small info file."""
        found = []
        for file in self.recordings.glob("*/meta/info.json"):
            try:  # one damaged folder must not hide the others
                info = json.loads(file.read_text(encoding="utf-8"))
                found.append(
                    {
                        "name": file.parent.parent.name, "episodes": info["total_episodes"],
                        "minutes": info["total_frames"] / info["fps"] / 60,
                        "practice": info.get("robot_type") == "mock", "time": file.stat().st_mtime,
                    }
                )  # fmt: skip
            except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
                logging.warning("%s cannot be read, so the page leaves it out", file)
        return sorted(found, key=lambda x: -x["time"])

    def _read(self, name: str) -> list[Result]:
        root = folder_named(self.recordings, name)
        info = root / "meta" / "info.json"
        if not info.is_file():
            raise ConfigError(f"there is no recording {name}")
        with self._lock:  # reading one takes seconds, and the library is not made for two at once
            changed = info.stat().st_mtime
            if name not in self._open or self._open[name][0] != changed:
                self._open = {name: (changed, validate(load(root)))}
            return self._open[name][1]

    def recording(self, name: str) -> dict[str, Any]:
        """All its episodes, with what is wrong with them, and what the person said."""
        out = self.left_out(name)
        episodes = []
        for r in self._read(name):
            e = r.episode
            episodes.append(
                {
                    "number": e.number, "task": e.task, "seconds": e.duration_s,
                    "saved": e.note.get("saved", ""), "errors": r.errors, "warnings": r.warnings,
                    "lag_ms": None if r.lag_s is None else r.lag_s * 1000,
                    "missing": r.missing_steps, "out": e.number in out,
                    "cameras": list(e.videos),
                }
            )  # fmt: skip
        return {"name": name, "episodes": episodes}

    def _episode(self, name: str, number: int) -> Episode:
        for r in self._read(name):
            if r.episode.number == number:
                return r.episode
        raise ConfigError(f"{name} has no episode {number}")

    def episode(self, name: str, number: int) -> dict[str, Any]:
        e = self._episode(name, number)
        return {
            "number": e.number, "task": e.task, "fps": e.fps,
            "t": [i / e.fps for i in range(len(e.state))],
            "state": e.state.T, "action": e.action.T,
            "ages_ms": {n: e.ages_s[n] * 1000 for n in e.videos},
            "videos": {n: {"start": v.start_s, "end": v.end_s} for n, v in e.videos.items()},
        }  # fmt: skip

    def video(self, name: str, number: int, camera: str) -> Path:
        videos = self._episode(name, number).videos
        if camera not in videos:
            raise ConfigError(f"{name} has no camera {camera}")
        return videos[camera].path

    # --- the person's own verdict, beside the recording and not inside it

    def left_out(self, name: str) -> list[int]:
        return left_out(folder_named(self.recordings, name))

    def leave_out(self, name: str, number: int, out: bool) -> None:
        self._episode(name, number)
        with self._one_tick:  # two ticks quickly after each other must both count
            numbers = set(self.left_out(name)) - {number} | ({number} if out else set())
            leave_out(folder_named(self.recordings, name), numbers)

    # --- trials of models

    def trials(self) -> dict[str, Any]:
        groups, unread = [], []
        for folder in sorted(file.parent for file in self.results.glob(f"*/{RESULTS}")):
            try:
                groups += read_groups([folder])
            except (OSError, TrialError) as e:  # the others can still be compared
                unread.append(str(e))
        groups = ranked(groups)
        rows = []
        for g in groups:
            low, high = wilson(g.successes, len(g.trials))
            rows.append(
                {
                    "name": g.name, "good": g.successes, "count": len(g.trials), "low": low,
                    "high": high, "share": g.share, "text": rate([t["success"] for t in g.trials]),
                    "trials": g.trials, "not_counted": g.not_counted,
                }
            )  # fmt: skip
        folders = [file.parent for file in sorted(self.results.glob(f"*/{RESULTS}"))]
        notes = [*never_counted(folders), *(f"WARNING: {x}." for x in unread)]
        return {"groups": rows, "compared": [*(compared(groups) if groups else []), *notes]}
