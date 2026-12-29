"""Finds settings, runs and checkpoints by a short name, and says where new files go."""

from __future__ import annotations

import json
from pathlib import Path

CONFIGS = Path(__file__).parents[2] / "configs"
RUNS = Path("runs")
PREPARED = Path("prepared")
CUT_OFF = "cut-off-"
"""So begins the name of a checkpoint that `./vla train` has set aside. It is only half of one."""


def find_config(name: str) -> Path:
    """`pi05`, `groot`, or the path of a settings file."""
    for path in (Path(name), CONFIGS / f"{name}.yaml"):
        if path.is_file():
            return path
    known = ", ".join(sorted(p.stem for p in CONFIGS.glob("*.yaml")))
    raise FileNotFoundError(f"there is no model '{name}'. Use one of: {known}")


def find_run(name: str) -> Path:
    """The folder of a run: `pi05-cube`, or its path."""
    for path in (RUNS / name, Path(name)):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"there is no run '{name}'. {_known()}")


def find_started_run(name: str) -> Path:
    """Like `find_run`, and also a run that has no folder: it has just begun, or stopped early."""
    if (RUNS / f"{name}.log").is_file():
        return RUNS / name
    return find_run(name)


def find_checkpoint(name: str) -> Path:
    """The folder with a trained model. `pi05-cube` is the newest one, `pi05-cube/2000` the one
    after 2000 steps. Any path to a checkpoint works too."""
    run, _, step = name.rpartition("/")
    places = [RUNS / name, Path(name)]
    if step.isdigit():
        for path in (RUNS / run, Path(run)):
            places += [c for c in checkpoints(path) if int(c.name) == int(step)]
    for place in places:
        for folder in (
            place / "checkpoints" / "last" / "pretrained_model",
            place / "pretrained_model",
            place,
        ):
            if (folder / "config.json").is_file():
                _whole(folder)
                return folder
    raise FileNotFoundError(f"there is no trained model '{name}'. {_known()}")


def _whole(model: Path) -> None:
    """Somebody may give the path of any folder, also of one that was still being written."""
    folder = model.resolve()
    folder = folder.parent if folder.name == "pretrained_model" else folder
    half = folder.name.startswith(CUT_OFF)
    if folder.parent.name == "checkpoints" and folder in cut_off(folder.parent.parent):
        half = True
    if half or not _all_weights(model):
        raise FileNotFoundError(
            f"{folder} is not complete: the training was stopped while it was written, it was not "
            "copied to the end, or its link `last` is missing. Use an older checkpoint, or copy "
            "the whole folder of the run again"
        )


def _all_weights(model: Path) -> bool:
    """A file of weights begins with a list of what is in it. So it shows whether its end is
    missing."""
    files = list(model.glob("*.safetensors"))
    return bool(files) and all(map(_is_whole, files))


def _is_whole(file: Path) -> bool:
    try:
        with file.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 2 <= size <= file.stat().st_size - 8:
                return False
            parts = json.loads(f.read(size))
        ends = [p["data_offsets"][1] for name, p in parts.items() if name != "__metadata__"]
        return file.stat().st_size == 8 + size + max(ends, default=0)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def checkpoints(run: Path) -> list[Path]:
    """All complete checkpoints of a run, the oldest first."""
    end = _last_step(run)
    return [
        c
        for c in _saved(run)
        if int(c.name) <= end
        and (c / "pretrained_model" / "config.json").is_file()
        and _all_weights(c / "pretrained_model")
    ]


def cut_off(run: Path) -> list[Path]:
    """Checkpoints that were still being written when the training was killed."""
    end = _last_step(run)
    return [c for c in _saved(run) if int(c.name) > end]


def _saved(run: Path) -> list[Path]:
    folders = [c for c in (run / "checkpoints").glob("*") if c.name.isdigit()]
    return sorted(folders, key=lambda c: int(c.name))


def _last_step(run: Path) -> float:
    """LeRobot moves the link `last` when a checkpoint is complete, and never before. A newer folder
    can look like a model, and is only half of one."""
    last = run / "checkpoints" / "last"
    if last.is_symlink():
        name = last.resolve().name
        return int(name) if name.isdigit() else -1
    if not last.is_dir():
        return -1
    # Some programs copy the folder in place of the link. It still says after which step it is.
    try:
        return int(json.loads((last / "training_state" / "training_step.json").read_text())["step"])
    except (OSError, ValueError, KeyError, TypeError):
        return float("inf")  # nobody knows. Whether the weights are complete still counts


def all_runs() -> list[str]:
    """Every run that was started, also one that stopped before it made its folder."""
    names = {
        p.name
        for p in RUNS.glob("*")
        if (p / "checkpoints").is_dir() or (p / "config.json").is_file()
    }
    return sorted(names | {p.stem for p in RUNS.glob("*.log")})


def log_of(run: Path) -> Path:
    """Beside the run and not in it, because LeRobot wants to make that folder itself."""
    return run.with_name(f"{run.name}.log")


def _known() -> str:
    names = all_runs()
    return f"Runs: {', '.join(names)}" if names else "There are no runs here yet"
