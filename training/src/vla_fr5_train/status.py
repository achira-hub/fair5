"""`./vla status`: what is ready, how each training goes, and what to do next.

It loads neither LeRobot nor PyTorch, so it answers at once, also on a login computer without a GPU.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .places import RUNS, all_runs, checkpoints, find_started_run, log_of
from .progress import explain_failure, is_running, read_log
from .scores import PICTURE, read_scores, read_unseen

MODELS = {"pi05": "pi05_base", "groot": "GR00T-N1.7-3B"}
TOKENIZERS = {
    "pi05": "google/paligemma-3b-pt-224",
    "groot": "nvidia/Cosmos-Reason2-2B",
}
NOT_USABLE = (
    "do not use this model, because it is worse than a robot that never moves. Look at its picture "
    "and at `./vla check RECORDING`, and record more episodes"
)


@dataclass
class Item:
    """One line of the list. `do`: what to do if it is not ready."""

    ready: bool | None  # None: worth knowing, but nothing is missing
    text: str
    do: str = ""

    def __str__(self) -> str:
        mark = {True: "ok     ", False: "MISSING", None: "       "}[self.ready]
        return f"  {mark}  {self.text}"


def status(name: str | None = None) -> str:
    if name:
        return describe_run(find_started_run(name))
    items = setup()
    lines = ["This computer", *map(str, items), "", "Training runs"]
    runs = all_runs()
    lines += [f"  {name:<20} {summary(RUNS / name)}" for name in runs] or ["  none yet"]
    if jobs := queue():
        lines += ["", "Your jobs", *(f"  {job}" for job in jobs)]
    return "\n".join([*lines, "", f"Next: {next_step(items, runs)}"])


def setup() -> list[Item]:
    items = [Item(None, f"GPU: {graphics_card()}"), Item(None, f"Free disk space: {free_space()}")]
    have = [m for m, folder in MODELS.items() if (Path("models") / folder / "config.json").exists()]
    words = [m for m, repository in TOKENIZERS.items() if has_tokenizer(repository)]
    ready = [m for m in MODELS if m in have and m in words]
    items.append(
        Item(
            len(ready) == len(MODELS),
            "Downloaded models: "
            + (", ".join(ready) or "none")
            + "".join(f". Not complete: {m}" for m in MODELS if ready and m not in ready),
            "accept both licences, log in, then run ./vla download (step 1 of the guide)",
        )
    )
    for model in MODELS:
        report = Path("selftest") / model / "report.txt"
        result = [line for line in _lines(report) if line.startswith("RESULT")]
        tested = bool(result) and "The training works" in result[-1]
        text = result[-1] if result else "not finished" if report.exists() else "not done"
        items.append(Item(tested, f"Self-test of {model}: {text}", f"./vla selftest {model}"))
    return items


def next_step(items: list[Item], runs: list[str]) -> str:
    """One thing to do. What is running or trained counts more than an incomplete setup."""
    done = [r for r in runs if is_copied(RUNS / r) or read_log(log_of(RUNS / r)).finished]
    for run in runs:
        log = log_of(RUNS / run)
        progress = read_log(log)
        if is_running(log, progress):
            return f"wait for {run}. ./vla status {run} shows more"
        if progress.code and run not in done:
            return f"{run} stopped early. ./vla status {run} says why"
    if good := [r for r in done if usable(RUNS / r)]:
        return f"./vla serve {good[-1]}"
    if done:
        return NOT_USABLE
    if runs:
        return f"give the train command of {runs[-1]} again. It continues"
    models, *tests = (item for item in items if item.ready is not None)
    if not models.ready:
        return models.do
    if not any(test.ready for test in tests):
        return tests[0].do
    return "./vla train pi05 FOLDER-OF-YOUR-RECORDING"


def is_copied(run: Path) -> bool:
    """Only the model, without its training."""
    return (run / "config.json").is_file()


def usable(run: Path) -> bool:
    """Whether the newest checkpoint is better than a robot that never moves, or not measured."""
    scores = read_scores(run)
    newest = scores[max(scores, key=int)] if scores else None
    return newest is None or newest["joint_deg"] < newest["still_deg"]


def summary(run: Path) -> str:
    log = log_of(run)
    if is_copied(run):
        return "a trained model, copied from another computer"
    progress = read_log(log)
    if progress.finished:
        text = f"finished, {progress.steps} steps"
    elif is_running(log, progress):
        text = f"training, {progress}"
    else:
        text = f"STOPPED, {progress}"
    scores = read_scores(run)
    if scores:
        newest = scores[max(scores, key=int)]
        text += f". Error on new episodes: {newest['joint_deg']:.2f} degrees"
        text += "" if usable(run) else ", NOT USABLE"
    return text


def describe_run(run: Path) -> str:
    if is_copied(run):
        return f"{run.name}: {summary(run)}\n\nNext: ./vla serve {run.name}"
    log = log_of(run)
    progress = read_log(log)
    lines = [f"{run.name}: {summary(run)}"]
    scores, done = read_scores(run), checkpoints(run)
    if done:
        lines += ["", "Checkpoints, and their error on episodes the model has never seen"]
    for checkpoint in done:
        score = scores.get(str(int(checkpoint.name)))
        text = (
            f"{score['joint_deg']:.2f} degrees (never moving: {score['still_deg']:.2f}), "
            f"gripper right in {score['gripper']:.0%}"
            if score
            else "not measured"
        )
        lines.append(f"  {int(checkpoint.name):7d}  {text}")
    if done and len(scores) < len(done):
        lines.append(f"  To measure them all: ./vla evaluate {run.name}")
    if (run / PICTURE).exists():
        lines.append(f"  Picture: {run / PICTURE}")
    if unseen := read_unseen(run):
        numbers = " ".join(map(str, unseen))
        lines.append(f"  Episodes it has never seen, for the test of its answers: {numbers}")
    lines.append("")
    if progress.code:
        lines.append(explain_failure(log.read_text(errors="replace")[-20_000:], progress.code))
    elif progress.finished:
        lines.append(f"Next: ./vla serve {run.name}" if usable(run) else f"Next: {NOT_USABLE}")
    elif not is_running(log, progress):
        lines.append(
            "It was stopped, for example by the time limit. Give the same train command again: it "
            "continues from the newest checkpoint."
        )
    lines.append(f"Full log: {log}")
    return "\n".join(lines)


def graphics_card() -> str:
    found = _output(
        "nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"
    )
    return " | ".join(found) or "none here. That is normal on a login computer"


def free_space() -> str:
    free = shutil.disk_usage(".").free / 1e9
    enough = "" if free >= 172 else " (a training needs up to 172 GB, or 88 with --checkpoints 4)"
    return f"{free:.0f} GB{enough}"


def has_tokenizer(repository: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repository, "tokenizer_config.json"), str)


def queue() -> list[str]:
    """Your Slurm jobs."""
    return _output("squeue", "--me", "--noheader", "--format=%i  %j  %T  ran %M, starts %S")


def _lines(path: Path) -> list[str]:
    return path.read_text(errors="replace").splitlines() if path.is_file() else []


def _output(*command: str) -> list[str]:
    if shutil.which(command[0]) is None:
        return []
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in done.stdout.splitlines() if line.strip()] * (
        done.returncode == 0
    )
