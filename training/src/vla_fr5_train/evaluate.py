"""Compares the actions a trained model predicts with the recorded ones. No robot is involved."""

from __future__ import annotations

import contextlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .checks import ACTION, GRIPPER, JOINT_NAMES, STATE, open_dataset
from .places import checkpoints
from .scores import PICTURE, keep_score


@dataclass
class Score:
    joint_deg: float  # mean error of the six joints
    still_deg: float  # the same error for a model that never moves
    gripper: float  # share of steps with the right open or closed
    steps: int
    predicted: np.ndarray  # the first episode, for the picture
    recorded: np.ndarray

    def __str__(self) -> str:
        return (
            f"joint error {self.joint_deg:.2f} degrees (a robot that never moves: "
            f"{self.still_deg:.2f}), gripper right in {self.gripper:.0%} of {self.steps} steps"
        )


def split_episodes(tasks: list[str], share: float) -> tuple[list[int], list[int]]:
    """Training and held-out episodes. Like LeRobot, hold out the last ones of each task."""
    by_task: dict[str, list[int]] = {}
    for number, task in enumerate(tasks):
        by_task.setdefault(task, []).append(number)
    held_out = [
        n for group in by_task.values() for n in group[len(group) - math.ceil(len(group) * share) :]
    ] if share else []  # fmt: skip
    return [n for n in range(len(tasks)) if n not in held_out], held_out


def held_out_episodes(checkpoint: Path, root: Path) -> tuple[list[int], int]:
    """The episodes that this model has never seen, and how many there are in all."""
    tasks = [t[0] for t in open_dataset(root).meta.episodes["tasks"]]
    split = json.loads((checkpoint / "train_config.json").read_text())["dataset"]["eval_split"]
    return split_episodes(tasks, split)[1], len(tasks)


def load_model(checkpoint: Path, device: str):
    """A function from one dataset step to the predicted actions, in our own units."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = device
    with contextlib.redirect_stdout(io.StringIO()):  # it prints a page about itself
        policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config).eval()
    before, after = make_pre_post_processors(
        config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    torch.manual_seed(0)  # both models start from random noise

    def predict(item: dict) -> np.ndarray:
        seen = {k: v for k, v in item.items() if k.startswith("observation.")}
        with torch.inference_mode():
            actions = after(policy.predict_action_chunk(before({**seen, "task": item["task"]})))
        return actions[0].float().cpu().numpy()

    return predict


def evaluate(
    checkpoint: Path, root: Path, training_episodes: bool = False, device: str = "cuda",
    horizon: int = 16, limit: int | None = None,
) -> Score:  # fmt: skip
    """`horizon` is the same for every model, because errors grow with the prediction length."""
    dataset = open_dataset(root)
    split = json.loads((checkpoint / "train_config.json").read_text())["dataset"]["eval_split"]
    train, held_out = split_episodes([t[0] for t in dataset.meta.episodes["tasks"]], split)
    episodes = (train if training_episodes else held_out)[:limit]
    if not episodes:
        raise ValueError("there are no held-out episodes. Use --training-episodes")
    predict = load_model(checkpoint, device)
    state = np.stack(dataset.hf_dataset.with_format("numpy")[STATE])
    action = np.stack(dataset.hf_dataset.with_format("numpy")[ACTION])

    predicted, recorded, still = [], [], []
    for number in episodes:
        episode = dataset.meta.episodes[number]
        first, end = episode["dataset_from_index"], episode["dataset_to_index"]
        parts = []
        for start in range(first, end, horizon):
            count = min(horizon, end - start)
            parts.append(predict(dataset[start])[:count, : GRIPPER + 1])
            still.append(np.repeat(state[start : start + 1], count, axis=0))
        predicted.append(np.concatenate(parts))
        recorded.append(action[first:end])
    p, r, s = np.concatenate(predicted), np.concatenate(recorded), np.concatenate(still)
    if not np.isfinite(p).all():
        raise RuntimeError("the model predicts missing or infinite values")

    def error(a: np.ndarray) -> float:
        return float(np.degrees(np.abs(a - r)[:, :GRIPPER].mean()))

    right = (p[:, GRIPPER] < 0.5) == (r[:, GRIPPER] < 0.5)
    return Score(error(p), error(s), float(right.mean()), len(p), predicted[0], recorded[0])


def evaluate_run(run: Path, dataset: Path | None = None, device: str = "cuda") -> dict[int, Score]:
    """Every checkpoint of a run on the held-out episodes. Prints a table as it goes."""
    print("Error on episodes that the model has never seen:", flush=True)
    scores: dict[int, Score] = {}
    for checkpoint in checkpoints(run):
        model = checkpoint / "pretrained_model"
        score = evaluate(model, dataset or dataset_of(model), device=device)
        scores[int(checkpoint.name)] = score
        print(f"  after step {int(checkpoint.name):6d}: {score}", flush=True)
        keep_score(run, int(checkpoint.name), score)
    if not scores:
        raise FileNotFoundError(f"{run} has no checkpoint yet")
    save_picture(score, run / PICTURE)
    print(
        f"Picture of the newest one: {run / PICTURE}\n"
        "Try the newest one first. Small differences here say nothing about the robot: only trials "
        "with `vla-fr5 run` can show which one is better."
    )
    return scores


def dataset_of(checkpoint: Path) -> Path:
    """The dataset that a model was trained on."""
    settings = json.loads((checkpoint / "train_config.json").read_text())
    return Path(settings["dataset"]["root"])


def save_picture(score: Score, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(7, 1, figsize=(9, 12), sharex=True, layout="constrained")
    for i, axis in enumerate(axes):
        scale = 1 if i == GRIPPER else 180 / math.pi
        axis.plot(score.recorded[:, i] * scale, color="#444444", label="recorded")
        axis.plot(score.predicted[:, i] * scale, color="#d1495b", label="predicted", linewidth=1)
        axis.set_ylabel("gripper" if i == GRIPPER else f"{JOINT_NAMES[i][:7]} (deg)")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("step")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110)
    plt.close(figure)
