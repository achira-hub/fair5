"""Measures GPU memory and speed for growing batch sizes, with a few real training steps."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .train import check_match, check_model, load_settings, with_options

MEASURED = Path("measured.json")
"""What fits on this GPU, so that it is measured only once."""
BATCHES = (4, 8, 16, 32)
SAMPLES_PER_UPDATE = 32
# From the most complete training to the smallest.
VARIANTS = {
    "pi05": {
        "everything trained": [],
        "vision encoder frozen": ["--policy.freeze_vision_encoder=true"],
        "only the action part trained": ["--policy.train_expert_only=true"],
    },
    "groot": {"NVIDIA's default": []},
}
_UPDATES = 4
_SPARE = 0.92  # leave 8% free: memory use varies a little between batches
_NUMBER = r":([\d.]+)"


@dataclass
class Result:
    batch: int
    memory_gb: float | None  # None if there is no NVIDIA GPU
    seconds: float

    @property
    def samples_per_s(self) -> float:
        return self.batch / self.seconds


def measure(config: Path, dataset: Path, batch: int, extra: list[str]) -> Result | None:
    """None if this batch does not fit. Any other failure is an error."""
    settings = with_options(load_settings(config), extra)
    accumulate = settings["accelerator"]["gradient_accumulation"]["steps"]
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run(
            [
                sys.executable, "-m", "lerobot.scripts.lerobot_train",
                f"--config_path={config}", *extra, f"--dataset.root={dataset}",
                f"--output_dir={folder}/run", f"--batch_size={batch}",
                f"--steps={_UPDATES * accumulate}", "--log_freq=1", "--save_checkpoint=false",
                "--dataset.eval_split=0", "--eval_steps=0", "--trackio.enable=false",
            ],
            capture_output=True, text=True,
        )  # fmt: skip
    log = done.stdout + done.stderr
    if done.returncode != 0:
        if "OutOfMemoryError" in log or "CUDA out of memory" in log:
            return None
        raise RuntimeError(f"the test run failed for another reason than memory:\n{log[-3000:]}")
    return parse(log, batch)


def parse(log: str, batch: int) -> Result:
    memory = [float(x) for x in re.findall("mem_gb" + _NUMBER, log)]
    seconds = [float(x) for x in re.findall("step_s" + _NUMBER, log)]
    if not seconds:
        raise RuntimeError(f"no training steps in the log:\n{log[-3000:]}")
    # The first steps include start-up work. The last half is closer to the real speed.
    late = sorted(seconds[len(seconds) // 2 :])
    return Result(batch, max(memory) if memory else None, late[len(late) // 2])


def gpu() -> tuple[str, float] | None:
    """Name and memory of the GPU or GPU slice, in the same units as LeRobot's log."""
    code = (
        "import torch\nif torch.cuda.is_available(): "
        "print(torch.cuda.get_device_name(), torch.cuda.mem_get_info()[1] / 2**30, sep=';')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    name, _, memory = out.strip().rpartition(";")
    return (name, float(memory)) if memory else None


def choose(
    config: Path, dataset: Path, extra: list[str], batches: Sequence[int] = BATCHES
) -> tuple[str, Result | None, list[str]]:
    """The most complete training that fits on this GPU: its name, what was measured, and its
    options. Without a result, nothing fits. Every measurement is kept in `measured.json`."""
    known = json.loads(MEASURED.read_text()) if MEASURED.exists() else {}
    model = load_settings(config)["policy"]["type"]
    info = json.loads((dataset / "meta" / "info.json").read_text())
    cameras = sum(f["dtype"] == "video" for f in info["features"].values())
    here = gpu()
    name = f"{here[0]}, {here[1]:.1f} GB" if here else "no GPU"
    for variant, options in VARIANTS[model].items():
        key = " | ".join([name, model, f"{cameras} cameras", variant, *extra])
        if key not in known:
            print(f"\nMemory test, a few minutes: {variant}", flush=True)
            best = probe(config, dataset, list(batches), [*options, *extra])
            known[key] = vars(best) if best else None
            MEASURED.write_text(json.dumps(known, indent=2) + "\n")
        if known[key]:
            result = Result(**known[key])
            accumulate = max(1, SAMPLES_PER_UPDATE // result.batch)
            return (
                variant,
                result,
                [
                    *options,
                    f"--batch_size={result.batch}",
                    f"--accelerator.gradient_accumulation.steps={accumulate}",
                ],
            )
    return "", None, []


def probe(config: Path, dataset: Path, batches: list[int], extra: list[str]) -> Result | None:
    """Print a table and return the largest batch that leaves enough spare memory."""
    settings = with_options(load_settings(config), extra)
    check_match(settings, dataset)
    check_model(settings)
    here = gpu()
    total = here[1] if here else None
    print(f"GPU memory: {f'{total:.1f} GB' if total else 'no NVIDIA GPU found'}", flush=True)
    best = None
    for batch in batches:
        result = measure(config, dataset, batch, extra)
        if result is None:
            print(f"batch {batch:4d}: does not fit", flush=True)
            break
        memory = f"{result.memory_gb:.1f} GB" if result.memory_gb is not None else "unknown"
        print(
            f"batch {batch:4d}: {memory}, {result.seconds:.2f} s per step, "
            f"{result.samples_per_s:.1f} samples/s",
            flush=True,
        )
        if total and result.memory_gb and result.memory_gb > _SPARE * total:
            print("            fits, but with too little spare memory for a long run")
            break
        best = result
    if best is None:
        print("No batch size fits.")
    else:
        print(f"Largest safe batch_size: {best.batch}")
    return best
