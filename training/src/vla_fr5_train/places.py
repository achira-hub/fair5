"""Finds settings, runs and checkpoints by a short name, and says where new files go."""

from __future__ import annotations

from pathlib import Path

CONFIGS = Path(__file__).parents[2] / "configs"
RUNS = Path("runs")
PREPARED = Path("prepared")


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
                return folder
    raise FileNotFoundError(f"there is no trained model '{name}'. {_known()}")


def checkpoints(run: Path) -> list[Path]:
    """All complete checkpoints of a run, the oldest first."""
    found = [
        c
        for c in (run / "checkpoints").glob("*")
        if c.name.isdigit() and (c / "pretrained_model" / "config.json").is_file()
    ]
    return sorted(found, key=lambda c: int(c.name))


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
