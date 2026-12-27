"""`vla-fr5 validate`: finds bad episodes before they reach a training program."""

from __future__ import annotations

import itertools
import os
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .episodes import GRIPPER, Episode, Recording, Video, left_out, load
from .interfaces import Array
from .mapping import JointLimits
from .recorder import MAX_GAP_STEPS, MAX_GRIPPER_AGE_S, PACE_WITHIN
from .store import StoreError

Picture = NDArray[np.uint8]

ROUNDING_DEG = 0.01
"""The dataset holds 32-bit radians."""
TRACKING_DEG = 0.5
"""The measured FR5 may pass a limit by this much when its command is just inside."""
MOVES_DEG = 1.0
"""With less motion than this, no delay can be measured."""
LONGEST_LAG_S = 0.5
SLOW_LAG_S = 0.2
FASTEST_LAG_S = 0.015
"""No robot gets there sooner. A shorter delay means that the angles were not measured."""
NEARLY, NEARLY_DEG = 1.2, 0.005
"""Two delays fit equally well if their errors differ by no more than this."""
COPIED_STEPS = 3
"""An old command that is saved as the state is a copy too."""
FAR_BEHIND_DEG = 0.5
"""What may remain of the error once the delay is taken out."""
GRIPPER_REST_S = 1.5
"""When the command has stayed the same for so long, the gripper must have reacted."""
GRIPPER_STEP, GRIPPER_REACTS, GRIPPER_THERE = 0.3, 0.05, 0.1
"""A change of the command that counts, the least that the sensor must then change, unless it is so
near to the command already."""
GRIPPER_DEAD = 0.01
"""A sensor that changes less than this in a whole episode is stuck. One that closes on an object as
wide as itself changes a little more."""
GRIPPER_CALM_S = 0.3
"""Standing still for so long before a command, the first movement afterwards belongs to it."""
JITTER_S = 0.01
OLD_READING_S = 0.03
"""The FR5 reports every 8 to 20 ms."""
DROPPED = 0.02
FLICKER_S = 0.3
STILL_S, STILL_DEG = 0.5, 5.0
"""A picture should not stay the same this long while a joint turns this far. That is only a hint:
video compression hides the noise that tells a live camera from a frozen one. The recorder sees the
original pictures, and never saves an episode with a frozen camera."""
SAME_LEVELS = 8.0
"""Two pictures are the same if no part of them differs by more than this, of 255. Compression alone
changed a frozen picture by up to 4.4."""
BLOCK = 16
STILL_START_S, STILL_START_DEG = 1.0, 0.6
"""A model that has seen arms waiting at the beginning may wait forever."""


@dataclass
class Result:
    """What was found in one episode."""

    episode: Episode
    errors: list[str] = field(default_factory=list)
    """Reasons to leave it out of training."""
    warnings: list[str] = field(default_factory=list)
    missing_steps: int = 0
    jitter_s: Array = field(default_factory=lambda: np.zeros(0))
    dropped: dict[str, int] = field(default_factory=dict)
    """Pictures that a camera left out, as counted while recording."""
    repeated: dict[str, int] = field(default_factory=dict)
    """Steps in which a camera had no new picture yet. With two cameras this is normal, because
    nothing keeps them in step. The picture is then at most one step older."""
    lag_s: float | None = None
    lag_error_deg: float | None = None


# --- the numbers ---------------------------------------------------------------------------------


def check_numbers(episode: Episode) -> Result:
    result = Result(episode)
    everything = [episode.state, episode.action, episode.time_s, *episode.ages_s.values()]
    if not all(np.isfinite(values).all() for values in everything):
        result.errors.append("some values are missing or infinite")
    elif len(episode.time_s) < 3:
        result.errors.append(f"it has only {len(episode.time_s)} steps")
    else:
        _check_timing(episode, result)
        _check_cameras(episode, result)
        _check_limits(episode, result)
        _check_gripper(episode, result)
        _check_start(episode, result)
        _check_lag(episode, result)
    return result


def _check_timing(e: Episode, result: Result) -> None:
    gaps = np.diff(e.time_s)
    result.jitter_s = np.abs(gaps - 1 / e.fps)
    result.missing_steps = int(np.maximum(0, np.round(gaps * e.fps) - 1).sum())
    if gaps.min() <= 0:
        result.errors.append("time runs backwards")
    elif gaps.max() > MAX_GAP_STEPS / e.fps:
        result.errors.append(f"there is a hole of {gaps.max() * 1000:.0f} ms between two steps")
    pace = len(gaps) / (e.time_s[-1] - e.time_s[0])
    if abs(pace / e.fps - 1) > PACE_WITHIN:
        result.errors.append(f"it has {pace:.1f} steps a second instead of {e.fps:g}")
    if (late := np.percentile(result.jitter_s, 99)) > JITTER_S:
        result.warnings.append(f"uneven steps: 1 in 100 is over {late * 1000:.0f} ms early or late")

    if (old := np.percentile(e.ages_s["follower"], 99)) > OLD_READING_S:
        result.warnings.append(
            f"the angles of the FR5 were {old * 1000:.0f} ms old in 1 of 100 steps, so they do not "
            "fit the pictures. Look at the network cable, and what else runs on this computer"
        )
    if "gripper" in e.ages_s and (oldest := e.ages_s["gripper"].max()) > MAX_GRIPPER_AGE_S:
        result.errors.append(f"the gripper gave no new position for {oldest:.2f} s")


def _check_cameras(e: Episode, result: Result) -> None:
    allowed = e.settings.get("dataset", {}).get("max_picture_age_s", 0.15)
    for camera in e.videos:
        taken = e.time_s - e.ages_s[camera]
        result.repeated[camera] = int((np.diff(taken) < 0.001).sum())
        dropped = e.note.get("dropped_pictures", {}).get(camera, 0)
        result.dropped[camera] = dropped
        if (oldest := e.ages_s[camera].max()) > allowed:
            result.errors.append(f"the {camera} camera was silent for {oldest:.2f} s")
        elif e.ages_s[camera].min() < 0:
            result.errors.append(f"the times of the {camera} camera lie in the future")
        elif dropped > DROPPED * len(taken):
            result.warnings.append(f"the {camera} camera dropped {dropped} pictures")


def _check_limits(e: Episode, result: Result) -> None:
    """Against the settings the episode was recorded with."""
    if not e.settings:
        result.warnings.append("its settings are unknown, so the limits were not checked")
        return
    limits, motion = e.settings["limits"], e.settings["motion"]
    allowed = JointLimits(
        np.array(limits["low_deg"]) + limits["margin_deg"],
        np.array(limits["high_deg"]) - limits["margin_deg"],
    )
    for name, rows, slack in (("command", e.action, ROUNDING_DEG), ("FR5", e.state, TRACKING_DEG)):
        joints = rows[:, :GRIPPER]
        beyond = np.maximum(allowed.low - joints, joints - allowed.high).max(axis=0)
        for i in np.flatnonzero(beyond > slack):
            result.errors.append(f"the {name} is {beyond[i]:.1f} deg outside the range of J{i + 1}")

    # The control loop sends a command every 8 ms, and each step holds the last one sent. So the
    # number of commands between two steps tells the exact speed. It can be wrong by one.
    period = 1 / motion["rate_hz"]
    sent = np.maximum(1, np.round(np.diff(e.time_s - e.ages_s["command"]) / period)) + 1
    speed = np.abs(np.diff(e.action[:, :GRIPPER], axis=0)) / (sent[:, None] * period)
    for i in np.flatnonzero(speed.max(axis=0) > motion["max_speed_deg_s"] * 1.02):
        result.errors.append(
            f"the command of J{i + 1} moves at {speed[:, i].max():.0f} deg/s, over the limit of "
            f"{motion['max_speed_deg_s']:g}"
        )
    error = np.abs(e.action[:, :GRIPPER] - e.state[:, :GRIPPER]).max(axis=0)
    for i in np.flatnonzero(error > e.settings["safety"]["max_tracking_error_deg"]):
        result.errors.append(f"J{i + 1} of the FR5 is {error[i]:.1f} deg away from its command")


def _check_gripper(e: Episode, result: Result) -> None:
    for name, rows in (("state", e.state), ("command", e.action)):
        if rows[:, GRIPPER].min() < 0 or rows[:, GRIPPER].max() > 1:
            result.errors.append(f"the gripper {name} is not between 0 and 1")
    if wrong := gripper_ignores(e.state[:, GRIPPER], e.action[:, GRIPPER], e.fps):
        result.errors.append(wrong)
    switches = e.time_s[1:][np.diff(e.action[:, GRIPPER] > 0.5)]
    if len(switches) > 1 and np.diff(switches).min() < FLICKER_S:
        result.warnings.append(f"the gripper switches twice within {FLICKER_S:g} s")


def gripper_ignores(state: Array, command: Array, fps: float) -> str:
    """What is wrong if the sensor of the gripper does not follow its command, or an empty text.

    A gripper that is told to close may stand still for ever, because it holds something. So only a
    gripper that is less open than its command must move. The training folder has a copy of this.
    """
    if _moves_away(state, command, fps):
        return "the gripper sensor moves the other way than its command. Is 0 closed and 1 open?"
    rest = round(GRIPPER_REST_S * fps)
    # The last step of every time in which the command stayed the same for long enough.
    still = [i for i in range(rest, len(command)) if np.ptp(command[i - rest : i + 1]) < 0.02]
    ends = [i for i in still if i + 1 not in set(still)]
    for a, b in itertools.pairwise(ends):
        asked = command[b] - command[a]
        if abs(asked) <= GRIPPER_STEP:
            continue
        moved = (state[b] - state[a]) * np.sign(asked)
        opens = state[b] < command[b] - GRIPPER_THERE and moved < GRIPPER_REACTS
        # Nothing is so wide that a fully open gripper cannot close on it at all.
        closes = asked < 0 and min(state[a], command[a]) > 0.9 and moved < GRIPPER_DEAD
        if opens or closes:
            return "the gripper sensor does not react to its command. Is it stuck, or unplugged?"
    if np.ptp(command) > 0.5 and np.ptp(state) < GRIPPER_DEAD:
        return "the gripper sensor always gives the same value, although the gripper was used"
    return ""


def _moves_away(state: Array, command: Array, fps: float) -> bool:
    """Whether the first movement after a command goes the wrong way."""
    calm, longest = max(2, round(GRIPPER_CALM_S * fps)), round(GRIPPER_REST_S * fps)
    for i in range(calm, len(command) - calm):
        asked = command[i + calm - 1] - command[i - 1]
        if (
            command[i] == command[i - 1] or abs(asked) <= GRIPPER_STEP
            or np.ptp(command[i - calm : i]) > 0.02 or np.ptp(state[i - calm : i]) > 0.02
        ):  # fmt: skip
            continue
        way = np.sign(asked)
        later = command[i : i + longest] * way
        back = np.flatnonzero(later < np.maximum.accumulate(later) - 0.1)
        until = i + (back[0] if len(back) else len(later))
        moved = (state[i:until] - state[i - 1]) * way
        if len(moved) and moved.min() < -GRIPPER_REACTS and moved.max() < 0.02:
            return True
    return False


def _check_start(e: Episode, result: Result) -> None:
    away = np.abs(e.action - e.action[0]) > [*[STILL_START_DEG] * GRIPPER, 0.05]
    moved = away.any(axis=1)
    waited = (int(moved.argmax()) if moved.any() else len(moved)) / e.fps
    if waited > STILL_START_S:
        result.warnings.append(
            f"nothing moves in the first {waited:.1f} s. Begin the task as soon as recording starts"
        )


def _check_lag(e: Episode, result: Result) -> None:
    # Only the joints: the gripper may well differ, and would hide that the others are copied.
    state, action = e.state[:, :GRIPPER], e.action[:, :GRIPPER]
    if copied := copied_steps(state, action):
        when = "" if copied == 1 else f" of {copied - 1} steps before"
        result.errors.append(
            f"the joint angles are only a copy of the command{when}, and not measured, so a model "
            "would learn to copy"
        )
        return
    found = measure_lag(e)
    if found is None:
        result.warnings.append(f"no joint turns more than {MOVES_DEG:g} deg")
        return
    result.lag_s, result.lag_error_deg = found
    if result.lag_s <= 0:
        result.errors.append("the FR5 moves before its command. Are state and action swapped?")
    elif result.lag_s < FASTEST_LAG_S:
        result.errors.append(
            f"the FR5 follows only {result.lag_s * 1000:.0f} ms after its command. No robot is so "
            "fast, so its angles were probably not measured"
        )
    elif result.lag_s > SLOW_LAG_S:
        result.warnings.append(f"the FR5 follows {result.lag_s * 1000:.0f} ms after its command")
    if result.lag_error_deg > FAR_BEHIND_DEG:
        result.warnings.append(
            f"the FR5 is {result.lag_error_deg:.1f} deg away from its command on average, also "
            "without the delay"
        )


def copied_steps(state: Array, action: Array) -> int:
    """0 if the state was measured. Otherwise 1 more than how many steps old the copy is."""
    moving = np.ptp(action, axis=0) > MOVES_DEG
    for late in range(COPIED_STEPS + 1):
        a, b = state[late:, moving], action[: len(action) - late, moving]
        if a.size and np.allclose(a, b, rtol=0, atol=1e-4):
            return late + 1
    return 0


def measure_lag(e: Episode) -> tuple[float, float] | None:
    """How long after its command the FR5 gets there, and the error that remains, in degrees."""
    moving = np.flatnonzero(np.ptp(e.action[:, :GRIPPER], axis=0) > MOVES_DEG)
    if not len(moving):
        return None
    measured_t = e.time_s - e.ages_s["follower"]
    sent_t = e.time_s - e.ages_s["command"]
    # Leave out the ends, where a shifted command would not exist.
    inside = (measured_t > sent_t[0] + LONGEST_LAG_S) & (measured_t < sent_t[-1] - LONGEST_LAG_S)
    if inside.sum() < 10:
        return None

    def error(lag: float, beside: bool = False) -> float:
        """`beside`: without what is the same all the time."""
        shifted = [np.interp(measured_t[inside] - lag, sent_t, e.action[:, i]) for i in moving]
        away = np.array(shifted).T - e.state[inside][:, moving]
        return float(np.sqrt(np.mean((away - away.mean(axis=0) * beside) ** 2)))

    lags = np.arange(-LONGEST_LAG_S, LONGEST_LAG_S, 0.002)
    errors = np.array([error(float(lag)) for lag in lags])
    best = int(np.argmin(errors))
    if lags[best] < FASTEST_LAG_S:
        # With little motion, an arm that always stands a little beside its command looks as if it
        # were too fast. So this counts only if no possible delay fits nearly as well.
        beside = np.array([error(float(lag), True) for lag in lags])
        possible = lags >= FASTEST_LAG_S
        if beside[possible].min() <= NEARLY * beside[~possible].min() + NEARLY_DEG:
            best = int(np.flatnonzero(possible)[np.argmin(errors[possible])])
    return float(lags[best]), float(errors[best])


# --- the pictures --------------------------------------------------------------------------------


def pictures(
    video: Video, fps: float, colours: Literal["gray", "rgb24"] = "gray"
) -> Iterator[Picture]:
    """The pictures of one episode, one after the other."""
    import av

    with av.open(str(video.path)) as file:
        stream = file.streams.video[0]
        if video.start_s > 0:
            file.seek(int(video.start_s / float(stream.time_base or 1)), stream=stream)
        half = 0.5 / fps
        for picture in file.decode(stream):
            if picture.time is None or picture.time < video.start_s - half:
                continue
            if picture.time > video.end_s - half:
                return
            yield np.asarray(picture.to_ndarray(format=colours), np.uint8)


def check_pictures(e: Episode, camera: str) -> tuple[list[str], list[str]]:
    """Errors and warnings about the video of one camera."""
    reference, since, count = None, 0, 0
    still_s = turned = brightest = 0.0
    joints = e.state[:, :GRIPPER]
    try:
        for picture in pictures(e.videos[camera], e.fps):
            step, count = count, count + 1
            if step >= len(joints):
                continue
            brightest = max(brightest, float(np.ptp(picture[::4, ::4])))
            if reference is None or _difference(picture, reference) > SAME_LEVELS:
                reference, since = picture, step
            elif (seconds := (step - since) / e.fps) >= max(STILL_S, still_s):
                angle = float(np.ptp(joints[since : step + 1], axis=0).max())
                if angle > STILL_DEG:
                    still_s, turned = seconds, angle
    except Exception as error:  # whatever the decoder says, this episode cannot be used
        return [f"the {camera} video cannot be read: {error}"], []
    if count != len(joints):
        return [f"the {camera} video has {count} pictures for {len(joints)} steps"], []
    if brightest < 10:
        return [f"the {camera} pictures show nothing. Is the lens covered?"], []
    if still_s:
        text = f"the {camera} picture stays the same for {still_s:.1f} s while a joint turns "
        return [], [f"{text}{turned:.0f} deg. Watch the video: does the camera see the arm?"]
    return [], []


def _difference(a: Picture, b: Picture) -> float:
    """The mean difference of the part of the picture that differs most."""
    difference = np.abs(a[::2, ::2].astype(np.int16) - b[::2, ::2])
    size = BLOCK // 2
    height, width = (n // size * size for n in difference.shape)
    blocks = difference[:height, :width].reshape(height // size, size, width // size, size)
    return float(blocks.mean(axis=(1, 3)).max())


# --- the whole dataset ---------------------------------------------------------------------------


def validate(recording: Recording, only: Sequence[int] = ()) -> list[Result]:
    episodes = [e for e in recording.episodes if not only or e.number in only]
    if unknown := set(only) - {e.number for e in episodes}:
        raise StoreError(f"there is no episode {', '.join(map(str, sorted(unknown)))}")
    results = [check_numbers(e) for e in episodes]
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [(r, pool.submit(check_pictures, r.episode, c)) for r in results for c in r.repeated]
        for result, job in jobs:
            errors, warnings = job.result()
            result.errors += errors
            result.warnings += warnings
    return results


def summary(recording: Recording, results: list[Result]) -> str:
    episodes = [r.episode for r in results]
    steps = sum(len(e.time_s) for e in episodes)
    lines = [
        f"{recording.root}: {len(episodes)} episodes, {steps} steps, "
        f"{sum(e.duration_s for e in episodes) / 60:.1f} minutes, robot '{recording.robot_type}'",
        "",
        "Episodes per task",
    ]
    tasks = Counter(e.task for e in episodes)
    lines += [f"  {count:4d} x {task}" for task, count in tasks.most_common()]

    jitter = np.concatenate([r.jitter_s for r in results] or [np.zeros(0)])
    lines.append("")
    if len(jitter):
        lines.append(
            f"Timing    {sum(r.missing_steps for r in results)} missing steps. Early or late by "
            f"{np.median(jitter) * 1000:.1f} ms typically, {np.percentile(jitter, 99) * 1000:.1f} "
            f"ms for 1 in 100, {jitter.max() * 1000:.1f} ms at most"
        )
    for camera in episodes[0].videos if episodes else ():
        dropped = sum(r.dropped.get(camera, 0) for r in results)
        repeated = sum(r.repeated.get(camera, 0) for r in results)
        oldest = max(e.ages_s[camera].max() for e in episodes)
        lines.append(
            f"Camera    {camera}: {dropped} pictures dropped, {repeated} steps without a new one, "
            f"oldest picture {oldest * 1000:.0f} ms"
        )
    lags = [(r.lag_s, r.lag_error_deg) for r in results if r.lag_s is not None]
    if lags:
        lag, error = np.array(lags, float).T
        lines.append(
            f"FR5       follows its command after {np.median(lag) * 1000:.0f} ms "
            f"({lag.min() * 1000:.0f} to {lag.max() * 1000:.0f}), remaining error "
            f"{np.median(error):.2f} deg"
        )
    still = [r.episode.number for r in results if not np.ptp(r.episode.action[:, GRIPPER])]
    moving = len(episodes) - len(still)
    lines.append(f"Gripper   opens or closes in {moving} of {len(episodes)} episodes")

    lines.append("")
    if len(tasks) > 1 and min(tasks.values()) < max(tasks.values()) / 2:
        lines.append("WARNING  some tasks have less than half as many episodes as others")
    for r in results:
        lines += [f"WARNING  episode {r.episode.number}: {text}" for text in r.warnings]
    for r in results:
        lines += [f"ERROR    episode {r.episode.number}: {text}" for text in r.errors]
    bad = {r.episode.number for r in results if r.errors}
    ticked = set(left_out(recording.root)) - bad
    if bad or ticked:
        lines.append(f"Leave out {len(bad)} of {len(episodes)} episodes when you train:")
        if ticked:
            lines[-1] = (
                f"Leave out {len(bad | ticked)} episodes when you train: {len(bad)} with an error, "
                f"and {len(ticked)} that you left out on the page:"
            )
        numbers = " ".join(map(str, sorted(bad | ticked)))
        lines.append(f"  ./vla train pi05 RECORDING --exclude {numbers}")
    else:
        lines.append("Every episode is usable.")
    return "\n".join(lines)


def run_validate(folder: Path, only: Sequence[int] = (), plots: bool = True) -> bool:
    recording = load(folder)
    results = validate(recording, only)
    text = summary(recording, results)
    print(text)
    report = recording.root.with_name(f"{recording.root.name}_report")
    report.mkdir(exist_ok=True)
    (report / "report.txt").write_text(text + "\n", encoding="utf-8")
    if plots:
        for result in results:
            save_plot(result, report / f"episode_{result.episode.number:04d}.png")
    print(f"\nThis report{' and one plot per episode' if plots else ''}: {report}")
    return not any(r.errors for r in results)


# --- the plot ------------------------------------------------------------------------------------

ACTION, STATE, INK, QUIET, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
CAMERAS = (ACTION, STATE, "#00b894")


def save_plot(result: Result, path: Path) -> None:
    """Command against measurement for every joint and the gripper, then the timing."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    e = result.episode
    t = e.time_s - e.time_s[0]
    figure, axes = plt.subplots(9, 1, figsize=(10, 15), sharex=True, layout="constrained")
    for i, axis in enumerate(axes[:7]):
        axis.plot(t, e.action[:, i], color=ACTION, linewidth=2, label="action (command)")
        axis.plot(t, e.state[:, i], color=STATE, linewidth=1.5, label="state (measured)")
        axis.set_ylabel("gripper" if i == GRIPPER else f"J{i + 1} (deg)")
    axes[GRIPPER].set_ylim(-0.1, 1.1)
    axes[GRIPPER].set_yticks([0, 1], ["closed", "open"])
    axes[7].plot(t[1:], np.diff(e.time_s) * 1000, color=INK, linewidth=1)
    axes[7].set_ylabel("step (ms)")
    axes[7].set_ylim(0, max(2.2 / e.fps, 1.1 * np.diff(e.time_s).max()) * 1000)
    for (name, _), color in zip(e.videos.items(), CAMERAS, strict=False):
        axes[8].plot(t, e.ages_s[name] * 1000, color=color, linewidth=1.5, label=name)
    axes[8].set_ylabel("picture age (ms)")
    axes[8].set_ylim(bottom=0)
    axes[8].set_xlabel("time (s)")
    for axis in axes:
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(GRID)
        axis.tick_params(colors=QUIET, labelsize=8)
        axis.yaxis.label.set_color(INK)
    for axis in (axes[0], axes[8]):
        axis.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False, fontsize=9)
    title = f"Episode {e.number}: {e.task}"
    if result.errors:
        title += f"\nERROR: {result.errors[0]}"
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    figure.savefig(path, dpi=100)
    plt.close(figure)
