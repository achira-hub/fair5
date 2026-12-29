"""Makes a training copy of a recorded dataset for one model. The recording is only read."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.datasets import delete_episodes, recompute_stats
from lerobot.datasets.io_utils import write_stats

from .checks import ACTION, GRIPPER, MIN_RANGE_RAD, STATE, Report, check_dataset, open_dataset

NOTE = Path("meta") / "vla_fr5_training.json"
LEFT_OUT = Path("meta") / "vla_fr5_left_out.json"
MARKER = "made_by_vla_prepare"
"""In the folder of an unfinished copy. Without it, the folder belongs to somebody else."""
GROOT_HORIZON = 40  # GR00T N1.7 always predicts 40 steps and uses the first `chunk_size`


def prepare(settings: dict[str, Any], source: Path, out: Path, exclude: list[int]) -> Report:
    """Check `source` and write a copy to `out` with the statistics this model needs."""
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a new folder")
    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("the copy must not be inside the recording")
    report = check_dataset(source, exclude)
    if text := forgotten(source, exclude):
        report.warnings.append(
            f"{text} If that is not what you want, start again with --exclude and these numbers"
        )
    if report.errors:
        return report

    unfinished = _new_folder(out.with_name(f".{out.name}.unfinished"))
    work = unfinished / "dataset"
    if exclude:
        delete_episodes(open_dataset(source), exclude, output_dir=work, repo_id="local/fr5")
    else:
        copy_dataset(source, work)

    policy = settings["policy"]
    pi05 = policy["type"] == "pi05"
    recompute_stats(open_dataset(work))
    dataset = open_dataset(work)
    stats = dataset.meta.stats
    if policy["use_relative_actions"]:
        horizon = policy["chunk_size"] if pi05 else GROOT_HORIZON
        stats[ACTION] = relative_action_stats(dataset, horizon, by_step=not pi05)
    for key in (STATE, ACTION):
        stats[key] = pi05_stats(stats[key]) if pi05 else widen(stats[key])
    write_stats(stats, work)
    note = {
        "policy": policy["type"],
        "chunk_size": policy["chunk_size"],
        "use_relative_actions": policy["use_relative_actions"],
        "gripper_reversed_for_model": pi05,
        "source": str(source.resolve()),
        "source_frames": count_frames(source),
        "excluded_episodes": sorted(set(exclude)),
    }
    (work / NOTE).write_text(json.dumps(note, indent=2) + "\n")
    work.rename(out)
    shutil.rmtree(unfinished)  # only the marker is left in it
    return report


def _new_folder(path: Path) -> Path:
    """An empty one. What an interrupted `prepare` has left there is removed, and nothing else."""
    if path.is_symlink() or path.exists():
        ours = path.is_dir() and not path.is_symlink()
        if not ours or not ((path / MARKER).is_file() or not any(path.iterdir())):
            raise FileExistsError(
                f"{path} is in the way, and nothing in it says that `./vla prepare` has made it. "
                "Look at what it is, and move or delete it. Nothing was changed"
            )
        shutil.rmtree(path)
    path.mkdir(parents=True)
    (path / MARKER).touch()
    return path


def forgotten(source: Path, exclude: list[int]) -> str:
    """Episodes that are used, although a person has left them out on the page."""
    if not (used := sorted(set(left_out(source)) - set(exclude))):
        return ""
    numbers = " ".join(map(str, used))
    return f"on the page, somebody left out the episodes {numbers}, but they are used here."


def forgotten_in(copy: Path) -> str:
    """The same for a copy that was made before. The page may have been used since then."""
    note = read_note(copy)
    return forgotten(Path(note.get("source") or copy), note.get("excluded_episodes") or [])


def left_out(recording: Path) -> list[int]:
    """The episodes that a person left out on the page of the recorder. It notes them inside the
    recording, so that they come along with every copy."""
    if not (file := recording / LEFT_OUT).exists():
        return []
    try:
        numbers = json.loads(file.read_text(encoding="utf-8"))["episodes"]
        if not isinstance(numbers, list):  # a text would give one number for each letter
            raise TypeError("it has no list of episodes")
        return [int(x) for x in numbers]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(
            f"{file} cannot be read ({e}). It says which episodes somebody left out on the page. "
            "Nobody knows now which ones are bad. Copy the recording again. If the file is damaged "
            "there too, delete it, and tick these episodes again on the page"
        ) from e


def prepare_once(
    settings: dict[str, Any], source: Path, out: Path, exclude: list[int]
) -> Report | None:
    """`prepare`, unless `out` is already the right copy. Then the answer is None."""
    if not out.exists():
        return prepare(settings, source, out, exclude)
    note = read_note(out)
    now = {
        "source": str(source.resolve()),
        "source_frames": count_frames(source),
        "excluded_episodes": sorted(set(exclude)),
    }
    if changed := [name for name, value in now.items() if note.get(name) != value]:
        what = {
            "source": f"it was made from {note.get('source')}",
            "source_frames": "the recording has changed since",
            "excluded_episodes": f"it leaves out the episodes {note.get('excluded_episodes')}",
        }
        raise ValueError(
            f"the prepared copy {out} does not fit: {', '.join(what[c] for c in changed)}. To "
            "train on the new data, start a new run with --name NEW-NAME"
        )
    return None


def count_frames(dataset: Path) -> int:
    return json.loads((dataset / "meta" / "info.json").read_text())["total_frames"]


def relative_action_stats(dataset, horizon: int, by_step: bool) -> dict[str, np.ndarray]:
    """Statistics of all actions the model is trained on, joints relative to the current pose.

    LeRobot leaves out the last frames of every episode here, but trains on them. For GR00T it then
    cuts off every movement that only happens at the end. GR00T has separate statistics for each
    step into the future (`by_step`). LeRobot uses ours when it finds them in the dataset.
    """
    columns = dataset.hf_dataset.with_format("numpy")
    state, action = np.stack(columns[STATE]), np.stack(columns[ACTION])
    episode = np.asarray(columns["episode_index"])
    steps = []
    for ahead in range(horizon):
        now = np.flatnonzero(episode[: len(episode) - ahead] == episode[ahead:])
        if len(now) < 2:
            raise ValueError(f"every episode is shorter than {horizon} frames")
        values = action[now + ahead].astype(np.float64)
        values[:, :GRIPPER] -= state[now, :GRIPPER]
        steps.append(values)
    groups = steps if by_step else [np.concatenate(steps)]
    measures = {
        "min": lambda v: v.min(0), "max": lambda v: v.max(0),
        "mean": lambda v: v.mean(0), "std": lambda v: v.std(0),
        "q01": lambda v: np.quantile(v, 0.01, axis=0),
        "q99": lambda v: np.quantile(v, 0.99, axis=0),
    }  # fmt: skip
    stats = {name: np.stack([f(v) for v in groups]) for name, f in measures.items()}
    stats["count"] = np.array([len(v) for v in groups])
    return (
        stats
        if by_step
        else {name: value[0] for name, value in stats.items()} | {"count": stats["count"]}
    )


def widen(stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Give nearly still joints a sensible range, so that sensor noise is not enlarged."""
    q01, q99 = np.array(stats["q01"], np.float64), np.array(stats["q99"], np.float64)
    centre, half = (q01 + q99) / 2, np.maximum((q99 - q01) / 2, MIN_RANGE_RAD / 2)
    joints = np.arange(q01.shape[-1]) != GRIPPER
    q01, q99 = np.where(joints, centre - half, q01), np.where(joints, centre + half, q99)
    return {**stats, "q01": q01, "q99": q99}


def pi05_stats(stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`widen`, and turn the gripper around for pi0.5.

    pi0.5 was pretrained with 0 = open and 1 = closed. We record 0 = closed and 1 = open. The model
    sees 2 * (x - q01) / (q99 - q01) - 1, so q01 = 1 and q99 = 0 turns the direction around. The
    same two numbers turn the model's output back, and they are saved inside every checkpoint. So
    the robot side always works with 0 = closed.
    """
    stats = widen(stats)
    stats["q01"][GRIPPER], stats["q99"][GRIPPER] = 1.0, 0.0
    return stats


def copy_dataset(source: Path, out: Path) -> None:
    """Copy everything, but link the videos when possible, because they are large and never edited.

    A linked file is the same file under a second name. Deleting one name keeps the other.
    """

    def link(src: str, dst: str) -> None:
        if Path(src).suffix == ".mp4":
            try:
                os.link(src, dst)
                return
            except OSError:  # another disk, or links are not supported there
                pass
        shutil.copy2(src, dst)

    shutil.copytree(source, out, copy_function=link)


def read_note(dataset: Path) -> dict[str, Any]:
    path = dataset / NOTE
    if not path.is_file():
        raise ValueError(f"{dataset} was not made by `./vla prepare`")
    return json.loads(path.read_text())
