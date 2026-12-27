"""`vla-fr5 check-model`: does the served model work, as seen from this computer? Nothing moves.

It shows recorded moments to the model, in the same way as `run` shows live ones, and compares the
answers with what was done in the recording. So a wrong unit, a swapped camera or a slow network
shows up here, and not on the FR5.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from . import drivers
from .config import Config, ConfigError
from .episodes import GRIPPER, Episode, load
from .interfaces import Array
from .remote_model import LeRobotModel, describe_delay
from .start_pose import unknown_tasks
from .validate import pictures

COMPARED_S = 0.5
"""How far ahead answers are compared. GR00T predicts no more than that."""
TRAILING_S = 0.15
"""How long the FR5 trails its target. This part of each prediction is over when it arrives."""
GRIPPER_RIGHT = 0.8
"""A model that opens and closes at the wrong time more often than this drops what it holds."""
PATIENCE_S = 60.0
"""A slow model is only reported here. On the FR5 it would be a fault."""


@dataclass
class Comparison:
    """All values are for one moment of a recording."""

    episode: int
    task: str
    joint_deg: float
    """Mean error of the six joints."""
    still_deg: float
    """The same error if the FR5 simply stood still."""
    closed: tuple[int, int]
    """In how many of the steps with a closed gripper the model says so too, and of how many."""
    opened: tuple[int, int]
    """The same for the steps with an open one."""
    delay_s: float


def share(results: Sequence[Comparison], which: Literal["closed", "opened"]) -> float:
    """In how many of these steps the gripper is right. NaN if there was none."""
    right, count = (sum(getattr(r, which)[i] for r in results) for i in (0, 1))
    return right / count if count else float("nan")


def moments(episode: Episode, count: int) -> list[int]:
    """Steps spread evenly over an episode. The last ones have too little after them."""
    last = max(0, len(episode.state) - round(COMPARED_S * episode.fps))
    return sorted({round(i) for i in np.linspace(0, last, count)})


def compare(
    answer: Array, episode: Episode, step: int
) -> tuple[float, float, tuple[int, int], tuple[int, int]]:
    """Joint error, joint error of standing still, and the right gripper values: see Comparison."""
    done = episode.action[step : step + round(COMPARED_S * episode.fps)]
    answer = answer[: len(done)]
    done = done[: len(answer)]
    error = np.degrees(answer[:, :GRIPPER]) - done[:, :GRIPPER]
    still = episode.state[step, :GRIPPER] - done[:, :GRIPPER]
    says, closed = answer[:, GRIPPER] < 0.5, done[:, GRIPPER] < 0.5
    return (
        float(np.abs(error).mean()), float(np.abs(still).mean()),
        (int((says & closed).sum()), int(closed.sum())),
        (int((~says & ~closed).sum()), int((~closed).sum())),
    )  # fmt: skip


def run_check_model(
    config: Config,
    folder: Path,
    only: Sequence[int] = (),
    per_episode: int = 5,
    show: Callable[[str], None] = print,
    seen: Callable[[Episode, int, Array, float], None] = lambda *_: None,
    known: Callable[[str], None] = lambda model: None,
    slower: int = 1,
) -> bool:
    """`seen` gets every answer: the episode, the step, the answer and its delay. `known` gets the
    identity of the model. `slower`: as fast as this it will run later. Its predictions then last
    longer, and its answers may take longer."""
    recording = load(folder)
    if unknown := set(only) - {e.number for e in recording.episodes}:
        raise ConfigError(f"there is no episode {min(unknown)} in {folder}")
    if recording.episodes[0].fps != config.dataset.fps:
        raise ConfigError(
            f"the recording has {recording.episodes[0].fps:g} steps per second, and dataset.fps is "
            f"{config.dataset.fps}"
        )
    if unknown := unknown_tasks(config.tasks, [e.task for e in recording.episodes]):
        show(f"WARNING  {unknown}\n")
    patient = {**config.model.options, "longest_wait_s": PATIENCE_S}
    config = replace(config, model=replace(config.model, options=patient))
    model = drivers.make_model(config, recording.robot_type)
    if not isinstance(model, LeRobotModel):
        raise ConfigError("model.driver: check-model needs a served model, so it must be lerobot")
    results = []
    try:
        model.connect()
        known(model.identity())
        for episode in recording.episodes:
            if only and episode.number not in only:
                continue
            found = _check_episode(config, model, episode, per_episode, seen)
            results += found
            show(f"Episode {episode.number}: {_describe(found)}  {episode.task}")
        good, text = judge(results, model.horizon_s, slower)
    finally:
        model.close()
    show(text)
    return good


def _check_episode(
    config: Config,
    model: LeRobotModel,
    episode: Episode,
    count: int,
    show_answer: Callable[[Episode, int, Array, float], None],
) -> list[Comparison]:
    steps = moments(episode, count)
    seen: list[dict[str, np.ndarray]] = []
    for step in steps:
        state = episode.state[step].copy()
        state[:GRIPPER] = np.radians(state[:GRIPPER])
        seen.append({"observation.state": state.astype(np.float32)})
    for camera, settings in config.cameras.items():
        if camera not in episode.videos:
            raise ConfigError(f"the recording has no camera '{camera}'")
        video = pictures(episode.videos[camera], episode.fps, "rgb24")
        shots = {i: picture for i, picture in enumerate(video) if i in steps}
        for step, values in zip(steps, seen, strict=True):
            picture = shots[step]
            if picture.shape != (settings.height, settings.width, 3):
                raise ConfigError(
                    f"cameras.{camera}: the recording has {picture.shape[1]}x{picture.shape[0]} "
                    f"pictures, and the settings say {settings.width}x{settings.height}"
                )
            values[f"observation.images.{camera}"] = picture
    results = []
    for step, values in zip(steps, seen, strict=True):
        answer, delay = model.predict(values, episode.task, round(COMPARED_S * episode.fps))
        show_answer(episode, step, answer, delay)
        results.append(
            Comparison(episode.number, episode.task, *compare(answer, episode, step), delay)
        )
    return results


def _describe(results: list[Comparison]) -> str:
    joint = np.mean([r.joint_deg for r in results])
    still = np.mean([r.still_deg for r in results])
    shares = {"closed": share(results, "closed"), "open": share(results, "opened")}
    gripper = ", ".join(f"{word} {x:.0%}" for word, x in shares.items() if x == x)
    return f"joints {joint:5.2f} deg off (standing still: {still:5.2f}), gripper right: {gripper}"


def judge(results: list[Comparison], horizon_s: float, slower: int = 1) -> tuple[bool, str]:
    delays = [r.delay_s for r in results]
    horizon_s *= slower
    at = f" at {slower} times slower" if slower > 1 else ""
    lines = [
        f"\nAll {len(results)} moments: {_describe(results)}",
        f"Delay: {describe_delay(delays)}. One prediction reaches {horizon_s:.2f} s ahead{at}.",
    ]
    good = True
    # The next prediction is asked for when one arrives, at the latest. So the rest of it must last
    # until the next one is there.
    if max(delays) > (horizon_s - TRAILING_S) / 2:
        good = False
        lines.append(
            "TOO SLOW: the FR5 would often wait for the model. Use a faster GPU or network, set "
            "model.options.jpeg_quality to 90, or do this check and the trials more slowly "
            "(--slower)."
        )
    if np.mean([r.joint_deg for r in results]) >= np.mean([r.still_deg for r in results]):
        good = False
        lines.append(
            "NOT USABLE: the model is no better than standing still. Compare with "
            "`./vla evaluate` in the training folder. If that is good, the settings here differ "
            "from those of the recording."
        )
    # Each by itself. In many recordings the gripper is open nearly all the time, and a model that
    # never closes it would be right in most steps.
    for word, right in (("closed", share(results, "closed")), ("open", share(results, "opened"))):
        if right < GRIPPER_RIGHT:
            good = False
            lines.append(
                f"NOT USABLE: where the gripper is {word} in the recording, the model says so in "
                f"only {right:.0%} of the steps. At least {GRIPPER_RIGHT:.0%} are needed. If both "
                "are near 0%, the model takes open for closed: look at the gripper in "
                "`./vla check`."
            )
        elif right != right:
            lines.append(
                f"NOTE: the gripper is never {word} in these moments, so nobody knows whether the "
                "model does that. Compare with more episodes."
            )
    if good:
        lines.append(
            "OK. This shows that the model fits this computer. It does not show that a task "
            "works.\n"
            "Next: a dry run, where nothing moves. Give `vla-fr5 run` with the same settings."
        )
    return good, "\n".join(lines)
