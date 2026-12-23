"""One command that tests the whole training on a new GPU, and writes one report file."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .evaluate import evaluate, save_picture
from .practice import make_practice_dataset
from .prepare import prepare
from .probe import SAMPLES_PER_UPDATE, Result, choose
from .train import check_model, load_settings, train, with_options

# NVIDIA's example for a new robot. Its own table shows a large error after 500 and 1000 updates.
_UPDATES = 2000


def selftest(
    config: Path, out: Path, extra: list[str], updates: int = _UPDATES, device: str = "cuda",
    make_data: Callable[[Path], None] = make_practice_dataset,
) -> int:  # fmt: skip
    """Every finished part is kept, so the same command continues after a time limit."""
    settings = load_settings(config)
    check_model(with_options(settings, extra))  # before any slow work
    out.mkdir(parents=True, exist_ok=True)
    model = settings["policy"]["type"]
    report = out / "report.txt"
    lines = [f"Training test of {model}", *computer(), ""]

    def write(*new: str) -> None:
        lines.extend(new)
        report.write_text("\n".join(lines) + "\n")
        print(*new, sep="\n", flush=True)

    write()
    recording, data, run = out / "recording", out / "data", out / "run"
    if not data.exists():
        if not recording.exists():
            unfinished = out / f"recording-{int(time.time())}"
            make_data(unfinished)
            unfinished.rename(recording)
        checked = prepare(settings, recording, data, [])
        if checked.errors:
            raise RuntimeError("; ".join(checked.errors))

    name, best, options = choose(config, data, extra)
    if best is None:
        write("RESULT: this model does not fit on this GPU.")
        return 1
    write(f"What fits: {name}, {describe(best)}")
    frames = json.loads((data / "meta" / "info.json").read_text())["total_frames"]
    trained_frames = frames * (1 - settings["dataset"]["eval_split"])
    passes = updates * SAMPLES_PER_UPDATE / trained_frames
    write("", f"Practice training: {updates} updates")
    started = time.time()
    # Two checkpoints instead of ten, because each one needs 8 to 14 GB.
    if code := train(config, data, run, passes, [*options, *extra], checkpoints=2):
        write(f"RESULT: training stopped with error {code}. See the log above this report.")
        return code
    write(f"  finished after {(time.time() - started) / 60:.0f} minutes in this job")

    checkpoint = run / "checkpoints" / "last" / "pretrained_model"
    scores = {}
    for label, seen in (("episodes it was trained on", True), ("new episodes", False)):
        scores[seen] = evaluate(checkpoint, data, seen, device, limit=4)
        save_picture(scores[seen], out / f"{'trained' if seen else 'new'}-episode.png")
        write(f"  {label}: {scores[seen]}")
    learned = scores[True].joint_deg < 0.5 * scores[True].still_deg and scores[True].gripper > 0.9
    write(
        "",
        "RESULT: the model learned the practice task. The training works on this computer."
        if learned
        else "RESULT: everything ran, but the model did not learn the practice task well.",
        f"Send back this file ({report.name}) and the two pictures next to it.",
    )
    return 0 if learned else 2


def describe(r: Result) -> str:
    memory = f"{r.memory_gb:.1f} GB" if r.memory_gb is not None else "memory unknown"
    return f"batch {r.batch}, {memory}, {r.samples_per_s:.1f} samples/s"


def computer() -> list[str]:
    """What matters for training. No user name, host name or folder."""
    code = (
        "import torch, lerobot, importlib.metadata as m\n"
        "g = torch.cuda.is_available()\n"
        "print('PyTorch', torch.__version__, '| CUDA', torch.version.cuda, '| LeRobot',"
        " m.version('lerobot'))\n"
        "print('GPU:', torch.cuda.get_device_name() + f', {torch.cuda.mem_get_info()[1]/2**30:.1f}"
        " GB' if g else 'none')\n"
    )
    seen = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return [*seen.splitlines(), f"{platform.system()} {platform.machine()}, {cores} CPU cores"]
