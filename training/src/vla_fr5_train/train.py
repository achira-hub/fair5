"""Starts or continues a LeRobot training run with a schedule that fits the dataset."""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from . import places
from .prepare import NOTE, forgotten_in, prepare_once, read_note
from .progress import MARK, Progress, explain_failure, is_running, read_log
from .serve import add_note

_CHECKPOINTS = 10
_MODEL_GB = {"pi05": 8, "groot": 14}
_OPTIMIZER_GB = 16
_WARMUP_UPDATES = 1000  # openpi's default for pi0.5
_CALCULATED = ("steps", "policy.max_steps", "policy.scheduler_decay_steps")
_TELL_S = 60.0
NOTHING_TO_DO = 3
"""Tells `./vla` that no job is needed."""
_NEW_ROBOT, _NEW_ROBOT_NUMBER = "new_embodiment", 10


def load_settings(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def with_options(settings: dict[str, Any], extra: list[str]) -> dict[str, Any]:
    """The settings after the extra LeRobot options, so that the schedule uses the same values."""
    settings = copy.deepcopy(settings)
    for option in extra:
        name, equals, value = option.removeprefix("--").partition("=")
        if not option.startswith("--") or not equals:
            raise ValueError(f"write extra options as --name=value, not '{option}'")
        if name in _CALCULATED:
            raise ValueError(f"--{name} is calculated. Use --passes instead")
        *path, last = name.split(".")
        part = settings
        for key in path:
            part = part.setdefault(key, {})
        part[last] = yaml.safe_load(value)
    return settings


def check_match(settings: dict[str, Any], dataset: Path) -> None:
    """Refuse a dataset that was prepared for another model or other action settings."""
    note, policy = read_note(dataset), settings["policy"]
    wanted = {
        "policy": policy["type"],
        "chunk_size": policy["chunk_size"],
        "use_relative_actions": policy["use_relative_actions"],
    }
    wrong = [
        f"{k}: prepared for {note[k]}, settings say {v}" for k, v in wanted.items() if note[k] != v
    ]
    if wrong:
        raise ValueError(
            f"{dataset} does not fit these settings. Prepare it again. {'; '.join(wrong)}"
        )


def add_groot_robot_number(model: Path) -> None:
    """Give our robot the number that NVIDIA reserves for new robots.

    NVIDIA's published list leaves it out. NVIDIA's own code then adds it, but LeRobot silently uses
    number 0. The number is saved in every checkpoint, so it must be right from the start.
    """
    path = model / "embodiment_id.json"
    numbers = json.loads(path.read_text())
    if numbers.get(_NEW_ROBOT) != _NEW_ROBOT_NUMBER:
        path.write_text(json.dumps({**numbers, _NEW_ROBOT: _NEW_ROBOT_NUMBER}, indent=2) + "\n")


def check_model(settings: dict[str, Any]) -> None:
    """The base model must be on this disk, because many GPU nodes have no internet."""
    policy = settings["policy"]
    groot = policy["type"] == "groot"
    model = Path(policy["base_model_path" if groot else "pretrained_path"])
    if not (model / "config.json").is_file():
        raise FileNotFoundError(f"no model in {model}. Run ./vla download first")
    if groot:
        add_groot_robot_number(model)


def schedule(
    settings: dict[str, Any], frames: int, passes: float, checkpoints: int = _CHECKPOINTS
) -> dict[str, int]:
    """LeRobot options for this many passes over the training frames.

    LeRobot counts small batches, not weight updates, everywhere: in `steps`, in the learning-rate
    schedule and in the save frequency.
    """
    accumulate = settings["accelerator"]["gradient_accumulation"]["steps"]
    training_frames = frames * (1 - settings["dataset"].get("eval_split", 0.0))
    updates = max(1, math.ceil(training_frames * passes / (settings["batch_size"] * accumulate)))
    steps = updates * accumulate
    every = max(1, math.ceil(updates / checkpoints)) * accumulate
    options = {"steps": steps, "save_freq": every, "eval_steps": every}
    if settings["policy"]["type"] == "pi05":
        options["policy.scheduler_decay_steps"] = steps
        warmup = min(_WARMUP_UPDATES, math.ceil(updates / 10)) * accumulate
        options["policy.scheduler_warmup_steps"] = warmup
    else:
        options["policy.max_steps"] = steps  # GR00T warms up over the first 5% of this
    return options


def command(
    config: Path,
    dataset: Path,
    output: Path,
    passes: float,
    extra: list[str],
    checkpoints: int = _CHECKPOINTS,
) -> list[str]:
    """The lerobot-train command that starts this run, or continues it after an interruption."""
    lerobot = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    last = output / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if last.is_file():
        return [*lerobot, f"--config_path={last}", "--resume=true", *extra]

    settings = with_options(load_settings(config), extra)
    check_match(settings, dataset)
    info = json.loads((dataset / "meta" / "info.json").read_text())
    options = schedule(settings, info["total_frames"], passes, checkpoints)
    return [
        *lerobot,
        f"--config_path={config}",
        f"--dataset.root={dataset}",
        f"--output_dir={output}",
        f"--job_name={output.name}",
        *(f"--{name}={value}" for name, value in options.items()),
        *extra,
    ]


def start(
    config: Path,
    dataset: Path,
    output: Path,
    passes: float,
    extra: list[str],
    exclude: list[int],
    keep: int = _CHECKPOINTS,
    only_prepare: bool = False,
) -> int:
    """Everything from a recording to a trained and tested model. Finished parts are not repeated,
    so the same command goes on after an interruption."""
    settings = with_options(load_settings(config), extra)
    if not (dataset / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"there is no recording in {dataset}")
    check_model(settings)
    if progress_note := finished(output):
        print(progress_note)
        return NOTHING_TO_DO if only_prepare else 0
    log = places.log_of(output)
    if is_running(log, read_log(log)):
        raise RuntimeError(
            f"{output.name} seems to be training already. See `./vla status`. If it was stopped "
            "just now, wait two minutes"
        )
    if (dataset / NOTE).is_file():
        if exclude:
            raise ValueError("leave out episodes when you give the recording, not a prepared copy")
        copy_, report = dataset, None
    else:
        copy_ = places.PREPARED / output.name
        if not copy_.exists():
            print(f"Checking {dataset} and preparing a copy in {copy_} ...", flush=True)
        report = prepare_once(settings, dataset, copy_, exclude)
        if report:
            print(report, flush=True)
            if report.errors:
                return 1
    if not report and (text := forgotten_in(copy_)):
        print(
            f"WARNING  {text} If that is not what you want, start a new run with --name NEW-NAME, "
            "and with --exclude and all numbers to leave out.",
            flush=True,
        )
    check_match(settings, copy_)
    going_on = bool(places.checkpoints(output))
    if not going_on:
        check_space(settings["policy"]["type"], keep)
    if only_prepare:
        print("Everything is ready to train.")
        return 0

    from .probe import choose, gpu

    options: list[str] = []
    given = any(option.startswith("--batch_size=") for option in extra)
    if not going_on and not given and gpu():  # without a GPU this is only a test
        name, best, options = choose(config, copy_, extra)
        if best is None:
            print("This model does not fit on this GPU. Ask for a GPU with 40 GB, all of it.")
            return 1
        print(f"What fits: {name}, batch {best.batch}.", flush=True)
    code = train(config, copy_, output, passes, [*options, *extra], keep)
    if code == 0:
        after_training(output, copy_)
    return code


def after_training(output: Path, dataset: Path) -> None:
    """Measure the finished model, and say what comes next."""
    from .evaluate import evaluate, held_out_episodes, save_picture
    from .scores import PICTURE, keep_score, keep_unseen

    print("\nTraining is finished. Testing the model on episodes it has never seen ...", flush=True)
    newest = places.checkpoints(output)[-1]
    try:
        device = json.loads((newest / "pretrained_model" / "config.json").read_text())["device"]
        unseen, total = held_out_episodes(newest / "pretrained_model", dataset)
        keep_unseen(output, unseen, read_note(dataset)["excluded_episodes"], total)
        score = evaluate(newest / "pretrained_model", dataset, device=device)
    except (ValueError, RuntimeError) as e:  # the model itself is safe on the disk
        print(f"This test failed: {e}")
    else:
        keep_score(output, int(newest.name), score)
        save_picture(score, output / PICTURE)
        print(f"  {score}\n  Picture: {output / PICTURE}")
        if score.joint_deg >= score.still_deg:
            print("  WARNING: that is no better than a robot that never moves. Do not use it.")
            return
    print(f"\nNext: let the robot computer use it, with\n  ./vla serve {output.name}")


def finished(output: Path) -> str | None:
    """What to say about a run that has reached its last step already."""
    done = places.checkpoints(output)
    if not done:
        return None
    settings = json.loads((done[-1] / "pretrained_model" / "train_config.json").read_text())
    if int(done[-1].name) < settings["steps"]:
        return None
    return (
        f"{output.name} is already finished, with {settings['steps']} steps. ./vla status "
        f"{output.name} shows its result.\nTo train again, add --name NEW-NAME."
    )


def check_space(model: str, keep: int) -> None:
    """A full disk would stop the training after hours."""
    needed = keep * _MODEL_GB[model] + 2 * _OPTIMIZER_GB
    free = shutil.disk_usage(Path.cwd()).free / 1e9
    if free < needed:
        fits = int((free - 2 * _OPTIMIZER_GB) / _MODEL_GB[model])
        advice = f"Or keep fewer checkpoints, with --checkpoints {fits}" if fits >= 1 else ""
        raise RuntimeError(
            f"this training needs about {needed} GB of disk space, and {free:.0f} GB is free. "
            f"Delete old runs or the selftest folder. {advice}".strip()
        )


def train(
    config: Path,
    dataset: Path,
    output: Path,
    passes: float,
    extra: list[str],
    checkpoints: int = _CHECKPOINTS,
) -> int:
    check_model(with_options(load_settings(config), extra))
    last = output / "checkpoints" / "last"
    if last.is_dir() and not last.is_symlink():
        raise RuntimeError(
            f"{last} is a folder, and LeRobot needs a link there: it could not save its next "
            "checkpoint. The run was copied without its links. Copy it again with `rsync -a`, or "
            "start a new run with --name NEW-NAME"
        )
    set_aside_cut_off(output)
    run = command(config, dataset, output, passes, extra, checkpoints)
    if output.exists() and "--resume=true" not in run:
        # Stopped before the first checkpoint. LeRobot refuses to reuse the folder.
        aside = output.with_name(f"{output.name}.stopped-{int(time.time())}")
        output.rename(aside)
        print(f"{output} has no checkpoint. Moved it to {aside} and starting again.")
    log = places.log_of(output)
    log.parent.mkdir(parents=True, exist_ok=True)
    count = counting(run, output)
    print(f"Training {output.name}. Loading the model takes a few minutes. Full log: {log}")
    with open(log, "a", encoding="utf-8") as file:
        file.write(f"{MARK}{json.dumps(count)}\n{' '.join(run)}\n")
        file.flush()
        first = file.tell()
        process = subprocess.Popen(
            run,
            stdout=file,
            stderr=subprocess.STDOUT,
            env={**os.environ, "TQDM_MININTERVAL": "60"},  # its progress bar is for terminals
        )
        try:
            progress = Progress(step=count["start"], steps=count["steps"], every=count["every"])
            follow(process, log, first, progress, output, dataset)
        except KeyboardInterrupt:
            print("\nStopping ...", flush=True)  # LeRobot receives the same Ctrl+C
        code = process.wait()
        file.write(f"\n{MARK}{json.dumps({'code': code})}\n")
    add_note(output, dataset)
    drop_old_optimizer_states(output)
    if code:
        with open(log, "rb") as file:
            file.seek(first)
            said = file.read().decode(errors="replace")
        print(f"\nThe training stopped early.\n{explain_failure(said, code)}", flush=True)
    return code


def set_aside_cut_off(output: Path) -> None:
    """The training was killed while it saved. LeRobot goes on from the checkpoint before, and would
    later write into this folder again, between what is left in it."""
    for half in places.cut_off(output):
        aside = half.with_name(f"{places.CUT_OFF}{half.name}-{int(time.time())}")
        half.rename(aside)
        print(f"Checkpoint {int(half.name)} was not finished. Moved it to {aside}.", flush=True)


def counting(run: list[str], output: Path) -> dict[str, int]:
    """Where this training starts and ends, and how often it reports."""
    if "--resume=true" in run:
        last = (output / "checkpoints" / "last").resolve()
        settings = json.loads((last / "pretrained_model" / "train_config.json").read_text())
        return {"start": int(last.name), "steps": settings["steps"], "every": settings["log_freq"]}
    given = dict(option.removeprefix("--").split("=", 1) for option in run if "=" in option)
    settings = load_settings(Path(given["config_path"]))
    every = given.get("log_freq", settings.get("log_freq", 200))
    return {"start": 0, "steps": int(given["steps"]), "every": int(every)}


def follow(
    process: subprocess.Popen, log: Path, first: int, progress: Progress, output: Path,
    dataset: Path,
) -> None:  # fmt: skip
    """Tell what matters until the training ends, and look after its checkpoints."""
    told, rest = 0.0, b""
    with open(log, "rb") as file:
        file.seek(first)
        while process.poll() is None:
            time.sleep(1)
            os.utime(log)  # a sign of life for `status`, also while nothing is written
            *lines, rest = (rest + file.read()).split(b"\n")
            before = progress.step
            for line in lines:
                if news := progress.read(line.decode(errors="replace")):
                    print(news, flush=True)
            if progress.step > before and time.monotonic() - told > _TELL_S:
                told = time.monotonic()
                print(f"  {progress}", flush=True)
            add_note(output, dataset)
            drop_old_optimizer_states(output)


def drop_old_optimizer_states(output: Path) -> None:
    """Keep every model, but the optimizer state only of the newest checkpoint.

    The state is about 16 GB for pi0.5 and is needed only to continue the run. LeRobot moves the
    `last` link when a checkpoint is complete, so everything older than it is safe to trim.
    """
    last = output / "checkpoints" / "last"
    newest = last.resolve().name  # still "last" while LeRobot replaces the link
    if not newest.isdigit() or not (last / "training_state").is_dir():
        return
    for checkpoint in (output / "checkpoints").iterdir():
        if checkpoint.name.isdigit() and int(checkpoint.name) < int(newest):
            shutil.rmtree(checkpoint / "training_state", ignore_errors=True)
