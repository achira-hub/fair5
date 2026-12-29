"""Saves episodes in a LeRobot dataset, so that a crash costs at most the episode being recorded.

LeRobot keeps its files open until `finalize`. If the program or the computer dies before that, no
episode since the start of the session can be read. So here every episode is finished at once, in
files of its own. A save that was interrupted is undone when the dataset is opened again.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import numpy as np

from .config import PROJECT_ROOT, Config
from .dataset_fields import VIDEO_CODEC, build_features

PARTS = ("data", "images", "meta", "videos")
JOURNAL = ".unfinished"
SESSIONS, EPISODES = "meta/vla_fr5_sessions.jsonl", "meta/vla_fr5_episodes.jsonl"
MADE = re.compile(
    r"data/chunk-\d+/file-\d+\.parquet"
    r"|videos/[^/]+/chunk-\d+/file-\d+\.mp4"
    r"|images/observation\.images\.[^/]+/episode-\d{6,}/frame-\d{6,}\.png"
    r"|meta/episodes/chunk-\d+/file-\d+\.parquet"
    r"|meta/(info\.json|stats\.json|tasks\.parquet|vla_fr5_(sessions|episodes)\.jsonl)"
)
"""The files that LeRobot and this program make while they record. Nothing else in the folder is
ever removed or put back: it belongs to somebody."""
NO_SENSOR = "the command of one step before, there is no sensor"
PLUGS = {"port", "device", "address", "ip", "host", "path", "url"}
"""Options of a gripper that only say where it is plugged in. That may change every day."""
HALF_VIDEO = re.compile(r"observation\.images\..+_(\d{3,}|streaming)\.mp4")
"""A video that LeRobot has not yet put in its place."""
SAME_TOOL_MM = 5.0
ENCODER_THREADS = 2
"""The rest of the processor is for the control loop, which also runs while an episode is saved."""


class StoreError(RuntimeError):
    """The dataset cannot be opened, or an episode could not be saved."""


class Store:
    """One dataset folder. `save` and `copy_to` take seconds, so call them from another thread."""

    def __init__(self, root: Path, config: Config, robot_type: str) -> None:
        self.root = root.resolve()
        self._config, self._robot_type = config, robot_type
        self._features = build_features(config)
        self._session: dict[str, Any] = {}
        self._session_saved = False
        self._dataset: Any = None
        self._cache: tempfile.TemporaryDirectory[str] | None = None
        self._lock: IO[str] | None = None
        self.steps = 0
        """Steps of the episode being recorded."""
        self.saved: Counter[str] = Counter()
        """Saved episodes per instruction."""

    # --- opening --------------------------------------------------------------------------------

    def open(self) -> None:
        """Create the dataset, or continue it. Nothing that was saved before is ever changed."""
        quiet_libraries()
        try:
            self._reserve()
            self._undo_interrupted_save()
            self._open()
        except BaseException:
            self.close()
            raise
        meta = self._dataset.meta
        if meta.total_episodes:
            self.saved.update(task for tasks in meta.episodes["tasks"] for task in tasks)

    def _reserve(self) -> None:
        """A second program would take a save in progress for an interrupted one, and undo it.

        The system releases this lock by itself when the program ends, even after a crash.
        """
        import fcntl

        # Beside the dataset, so that every program finds the same one, whatever its settings.
        try:
            self.root.parent.mkdir(parents=True, exist_ok=True)
            # "a" and not "w": a file with this name may be somebody else's, and "w" would empty it.
            self._lock = open(self.root.with_name(f".{self.root.name}.lock"), "a")
        except OSError as e:
            raise StoreError(
                f"this program may not write in {self.root.parent}: {e.strerror}. Choose a folder "
                "of your own"
            ) from e
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StoreError(
                f"{self.root} is in use by another `record`. Quit that first."
            ) from None

    def _open(self) -> None:
        import datasets

        old, self._cache = self._cache, tempfile.TemporaryDirectory(prefix="vla-fr5-")
        try:
            with library_cache(self._cache.name):
                self._open_dataset()
        finally:
            if old:
                old.cleanup()
        datasets.disable_progress_bars()  # LeRobot switches them on when it opens a dataset

    def _open_dataset(self) -> None:
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        info = self.root / "meta" / "info.json"
        episodes = _episodes_in(info) if info.is_file() else 0
        options: dict[str, Any] = {
            "root": self.root,
            "rgb_encoder": RGBEncoderConfig(vcodec=VIDEO_CODEC),
            "encoder_threads": ENCODER_THREADS,
            "image_writer_threads": 4 * len(self._config.cameras),
        }
        name = f"local/{self.root.name}"
        if episodes:
            self._dataset = LeRobotDataset.resume(name, **options)
            self._check_same_kind()
            self._remove([p for p in self._files() if "images" in p.relative_to(self.root).parts])
        else:
            self._clear_empty_dataset()
            self._dataset = LeRobotDataset.create(
                name, self._config.dataset.fps, self._features,
                robot_type=self._robot_type, **options,
            )  # fmt: skip
        self.steps = 0

    def _clear_empty_dataset(self) -> None:
        """LeRobot wants to create the folder itself. Remove one in which nothing was saved yet.

        It may hold only LeRobot's empty description and the pictures of a lost first episode. A
        folder with anything else in it belongs to somebody, and is refused.
        """
        if not self.root.exists():
            return
        info, images = self.root / "meta" / "info.json", self.root / "images"
        files = [p for p in self.root.rglob("*") if not p.is_dir() or p.is_symlink()]
        lost = [p for p in self._files() if images in p.parents]
        if other := [p for p in files if not info.is_file() or p not in (info, *lost)]:
            raise StoreError(
                f"{self.root} is not a dataset, and it is not empty: it holds "
                f"{other[0].relative_to(self.root)}. Choose another."
            )
        self._remove(files)
        try:
            for folder in [*sorted(self.root.rglob("*"), reverse=True), self.root]:
                folder.rmdir()
        except OSError:
            raise StoreError(
                f"somebody has just put something in {self.root}. Look at it"
            ) from None

    def _remove(self, files: list[Path]) -> None:
        """These files, and the folders for pictures that are empty then."""
        for file in files:
            file.unlink()
        images = self.root / "images"
        for folder in [*sorted((p for p in images.rglob("*") if p.is_dir()), reverse=True), images]:
            with contextlib.suppress(OSError):  # not empty, so it is not ours
                folder.rmdir()

    def _check_same_kind(self) -> None:
        meta = self._dataset.meta

        def plain(features: dict[str, Any]) -> dict[str, Any]:
            return {
                name: (f["dtype"], tuple(f["shape"]), f["names"])
                for name, f in features.items()
                if name in self._features or name.startswith(("observation", "action", "debug"))
            }

        old, new = plain(meta.features), plain(self._features)
        different = sorted(n for n in old.keys() | new.keys() if old.get(n) != new.get(n))
        if different and all(n.startswith("debug") and n not in old for n in different):
            raise StoreError(
                f"{self.root} was recorded with an older version of this program, which did not "
                f"save {', '.join(different)} yet. It can still be used for training, but not "
                "continued. Record in another folder."
            )
        problems = [f"these fields differ: {', '.join(different)}"] if different else []
        if meta.fps != self._config.dataset.fps:
            problems.append(f"it has {meta.fps} steps per second")
        if meta.robot_type != self._robot_type:
            problems.append(f"it was recorded with the robot type '{meta.robot_type}'")
        if problems:
            raise StoreError(
                f"{self.root} cannot be continued with these settings: {'; '.join(problems)}. "
                "Use the old settings, or another folder."
            )

    def begin_session(self, details: dict[str, str], gripper_has_sensor: bool) -> None:
        """What was used, saved with the first episode of the session."""
        sessions = read_lines(self.root / SESSIONS)
        measured = "measured" if gripper_has_sensor else NO_SENSOR
        if sessions and sessions[-1]["gripper_state"] != measured:
            raise StoreError(
                f"{self.root} cannot be continued: its gripper state is "
                f"'{sessions[-1]['gripper_state']}', and now it would be '{measured}'."
            )
        if changed := _what_changed(sessions, details, self._config):
            raise StoreError(
                f"{self.root} cannot be continued: {'; '.join(changed)}. A model would learn from "
                "a mixture. Use the old settings, or another folder."
            )
        self._session = {
            "session": len(sessions),
            "started": _now(),
            "robots": details,
            "gripper_state": measured,
            "gripper_values": "0 = closed, 1 = open",
            "software": _versions(),
            "config": self._config.to_dict(),
        }

    # --- recording ------------------------------------------------------------------------------

    def add(self, frame: dict[str, Any]) -> None:
        self._dataset.add_frame(frame)
        self.steps += 1

    def discard(self) -> None:
        if self.steps:
            self._dataset.clear_episode_buffer()
            self.steps = 0

    def save(self, note: dict[str, Any]) -> None:
        """Save the episode completely, or not at all."""
        self._begin_save()
        try:
            number = self._dataset.meta.total_episodes
            # One video after the other. LeRobot's parallel way copies this whole process.
            self._dataset.save_episode(parallel_encoding=False)
            self._dataset.finalize()
            self._check_saved(number)
            if not self._session_saved:
                append_line(self.root / SESSIONS, self._session)
            line = {"episode": number, "session": self._session["session"], "steps": self.steps}
            append_line(self.root / EPISODES, {**line, "saved": _now(), **note})
        except Exception as e:
            with contextlib.suppress(Exception):
                self._dataset.finalize()
            self._undo_interrupted_save()
            self._open()
            raise StoreError(f"the episode is lost: {e}") from e
        self._session_saved = True
        self._end_save()
        self.steps = 0  # so that nothing is discarded if the dataset cannot be opened again
        try:
            self._open()
        except Exception as e:
            raise StoreError(f"the episode is saved, but opening the dataset fails: {e}") from e

    def copy_to(self, other: Store, note: dict[str, Any]) -> None:
        """Save the episode in another dataset instead, and remove it here."""
        from PIL import Image

        buffer = self._dataset.writer.episode_buffer
        self._dataset.writer.image_writer.wait_until_done()
        try:
            for i in range(self.steps):
                frame = {name: buffer[name][i] for name in self._features}
                for name, feature in self._features.items():
                    if feature["dtype"] == "video":
                        frame[name] = np.array(Image.open(frame[name]))
                other.add({**frame, "task": buffer["task"][i]})
            other.save(note)
        finally:
            self.discard()

    def close(self) -> None:
        if self._dataset is not None:
            self.discard()
            self._dataset.finalize()
            self._dataset = None
        if self._cache:
            self._cache.cleanup()
            self._cache = None
        if self._lock:
            self._lock.close()
            self._lock = None

    # --- all or nothing -------------------------------------------------------------------------

    def _files(self) -> list[Path]:
        """Those that a recording makes. See `MADE`."""
        return [
            p for part in PARTS for p in (self.root / part).rglob("*")
            if MADE.fullmatch(p.relative_to(self.root).as_posix()) and p.is_file()
        ]  # fmt: skip

    def _begin_save(self) -> None:
        """Note every file there is now, and copy the few that saving an episode changes.

        The list is written last and removed first, so it exists only while an undo is possible.
        """
        journal = self.root / JOURNAL
        self._remove_journal()
        journal.mkdir(exist_ok=True)
        for file in self._files():
            if file.parent == self.root / "meta":
                shutil.copy2(file, journal / file.name)
        names = [str(p.relative_to(self.root)) for p in [*self._files(), *self._temporary()]]
        new = journal / "files.new"
        new.write_text(json.dumps([n for n in names if not n.startswith("images/")]))
        os.sync()
        new.replace(journal / "files.json")

    def _end_save(self) -> None:
        os.sync()  # the episode must be on the disk before the way back is removed
        self._remove_journal()
        os.sync()  # or a power cut now could bring the way back again, and undo this episode

    def _undo_interrupted_save(self) -> None:
        journal = self.root / JOURNAL
        if not (self.root / "meta" / "info.json").is_file():
            return  # no dataset, so nothing in here is ours
        if (journal / "files.json").is_file():
            before = self._noted(journal / "files.json")
            for file in self._files():
                if str(file.relative_to(self.root)) not in before:
                    file.unlink()
            for file in self._in_journal():
                shutil.copy2(file, self.root / "meta" / file.name)
            for folder in self._temporary():  # only what this save has made
                if folder.name not in before:
                    shutil.rmtree(folder, ignore_errors=True)
            os.sync()
        self._remove_journal()

    def _noted(self, file: Path) -> set[str]:
        """What was there before the save. It decides what is removed, so it must be ours."""
        try:
            names = json.loads(file.read_text())
        except ValueError:
            names = None
        if not isinstance(names, list) or "meta/info.json" not in names:
            raise StoreError(
                f"{file.parent} was not made by this program, or it is damaged. Look at what is in "
                "it, and move it somewhere else. Nothing was changed."
            )
        return {str(name) for name in names}

    def _in_journal(self) -> list[Path]:
        """The copies of the files that a save changes."""
        found = (self.root / JOURNAL).glob("*")
        return [p for p in found if MADE.fullmatch(f"meta/{p.name}") and p.is_file()]

    def _remove_journal(self) -> None:
        """The list goes first: without it, nothing is undone any more. If somebody has put
        something else in there, it stays."""
        journal = self.root / JOURNAL
        for file in (journal / "files.json", journal / "files.new", *self._in_journal()):
            file.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            journal.rmdir()

    def _temporary(self) -> list[Path]:
        """LeRobot makes its videos in folders like tmp3k9_x2ab. A crash leaves them behind. A
        person may use such names too, so what is in there must have LeRobot's names as well."""
        return [
            folder for folder in self.root.glob("tmp????????")
            if folder.is_dir() and not folder.is_symlink()
            and all(HALF_VIDEO.fullmatch(f.name) and f.is_file() for f in folder.iterdir())
        ]  # fmt: skip

    def _check_saved(self, number: int) -> None:
        """LeRobot only logs an error when a picture cannot be written. So count what arrived."""
        import av
        import pyarrow.parquet as pq

        before = set(json.loads((self.root / JOURNAL / "files.json").read_text()))
        names = [p.relative_to(self.root) for p in self._files()]
        new = [name for name in names if str(name) not in before]
        tables = [name for name in new if name.parts[0] == "data"]
        rows = sum(pq.read_metadata(self.root / name).num_rows for name in tables)
        if rows != self.steps:
            raise StoreError(f"{rows} of {self.steps} steps arrived on the disk")
        videos = [name for name in new if name.parts[0] == "videos"]
        if len(videos) != len(self._config.cameras):
            raise StoreError(f"{len(videos)} of {len(self._config.cameras)} videos were written")
        for name in videos:
            pictures = 0
            with av.open(self.root / name) as video:
                pictures = sum(1 for p in video.demux(video=0) if p.size)
            if pictures != self.steps:
                raise StoreError(f"{name.parts[1]} has {pictures} pictures for {self.steps} steps")
        if self._dataset.meta.total_episodes != number + 1:
            raise StoreError("the episode is missing in the list of episodes")


def _episodes_in(info: Path) -> int:
    try:
        found = json.loads(info.read_text())
        made_by_lerobot = "codebase_version" in found
        episodes = int(found["total_episodes"])
    except (ValueError, KeyError, TypeError):
        made_by_lerobot, episodes = False, 0
    if not made_by_lerobot:
        raise StoreError(
            f"{info.parent.parent} is not a dataset: LeRobot has not made its {info.name}, or it "
            "is damaged. Choose another folder."
        )
    return episodes


def lasting(options: Any) -> Any:
    """The options of a device without those that only say where it is plugged in today. A name of
    the kind /dev/v4l/by-id/... stays: it belongs to the device, and not to the plug."""
    if not isinstance(options, dict):
        return options
    return {k: v for k, v in options.items() if k not in PLUGS or "/by-id/" in str(v)}


def _what_changed(
    sessions: list[dict[str, Any]], robots: dict[str, str], config: Config
) -> list[str]:
    """What is not the same as in the sessions before, although it changes what a model learns."""

    def facts(settings: dict[str, Any], robots: dict[str, str]) -> dict[str, Any]:
        def get(*names: str) -> Any:
            found: Any = settings
            for name in names:
                found = found.get(name) if isinstance(found, dict) else None
            return found

        tool = get("workspace", "tool_offset_mm")
        if not (tool and any(tool)):  # zero: nothing is mounted there, or nobody has entered it yet
            tool = [0.0, 0.0, 0.0] if get("workspace", "no_tool") else None
        return {
            "the FR5": robots.get("generation") or None,  # empty: it was not known
            "the speed limit": get("motion", "max_speed_deg_s"),
            "the acceleration limit": get("motion", "max_accel_deg_s2"),
            "the speed limit of the tool": get("motion", "max_tool_speed_mm_s"),
            "the driver of the gripper": get("gripper", "driver"),
            "the type of the gripper": get("gripper", "type"),
            "the options of the gripper": lasting(get("gripper", "options")),
            "the length of the tool": tool,
            "the behaviour of the gripper input": get("inputs", "gripper", "behaviour"),
            **{f"the picture rate of {n}": get("cameras", n, "fps") for n in config.cameras},
            **{f"the driver of camera {n}": get("cameras", n, "driver") for n in config.cameras},
            **{
                f"the options of camera {n}": lasting(get("cameras", n, "options"))
                for n in config.cameras
            },
        }

    before: dict[str, Any] = {}
    for session in sessions:
        # The first value that is known. Compared with the last one, a tool could grow by a little
        # every day, and nobody would ever hear of it. An older recording may lack some.
        known = facts(session.get("config") or {}, session.get("robots") or {})
        before = {k: v for k, v in known.items() if v is not None} | before
    now = facts(config.to_dict(), robots)
    return [
        f"{k} was {before[k]}, and is {v} now"
        for k, v in now.items()
        if v is not None and k in before and not _same(k, before[k], v)
    ]


def _same(name: str, before: Any, now: Any) -> bool:
    if name == "the length of the tool":  # somebody has measured the same one again
        return math.dist(before, now) <= SAME_TOOL_MM
    return before == now


def quiet_libraries() -> None:
    """Call this before LeRobot is loaded. Its chatter would tear the status line apart."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never look for a dataset on the internet
    import av.logging

    logging.getLogger("lerobot").setLevel(logging.ERROR)
    av.logging.set_libav_level(av.logging.ERROR)


@contextlib.contextmanager
def library_cache(folder: str) -> Iterator[None]:
    """Opening a dataset copies its tables to a cache in the home folder that is never emptied.

    After hundreds of episodes that would be gigabytes. In here, `folder` is used instead.
    """
    import datasets.config

    usual = datasets.config.HF_DATASETS_CACHE
    datasets.config.HF_DATASETS_CACHE = Path(folder)
    try:
        yield
    finally:
        datasets.config.HF_DATASETS_CACHE = usual


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def read_lines(path: Path) -> list[dict[str, Any]]:
    """Every line that can be read. A computer that crashes while writing can leave half a line, and
    that must not make the others useless."""
    found: list[dict[str, Any]] = []
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            if isinstance(values := json.loads(line), dict):
                found.append(values)
    return found


def unreadable_lines(path: Path) -> int:
    """How many lines `read_lines` has to leave out."""
    if not path.is_file():
        return 0
    text = path.read_text(encoding="utf-8", errors="replace")
    return sum(bool(line.strip()) for line in text.splitlines()) - len(read_lines(path))


def append_line(path: Path, values: dict[str, Any]) -> None:
    """On the disk when this returns. Half a line from a crash before stays alone."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o644)  # others may read it. Only for a new file
    half = path.stat().st_size and not path.read_bytes().endswith(b"\n")
    with path.open("a", encoding="utf-8") as file:
        file.write("\n" * bool(half) + json.dumps(values, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in ("vla-fr5", "lerobot", "ur-rtde", "numpy", "av", "opencv-python-headless"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[name] = importlib.metadata.version(name)
    git = ["git", "-C", str(PROJECT_ROOT), "describe", "--always", "--dirty", "--abbrev=40"]
    found = subprocess.run(git, capture_output=True, text=True)
    versions["git_commit"] = found.stdout.strip() or None
    # The commit says nothing about changed files, and this may not be a git folder at all.
    code = hashlib.sha256()
    for file in sorted(Path(__file__).parent.rglob("*.py")):
        code.update(file.read_bytes())
    versions["code_sha256"] = code.hexdigest()
    return versions
