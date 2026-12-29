"""`vla-fr5 replay`: the FR5 repeats a recorded episode, slowly.

The recording takes the place of the UR3. Everything after it is the same as in teleoperation: the
same control loop, start checks, limits, fault rules and hold-to-run pedal. When the pedal is
released, the recording waits too, and goes on from there with the next press.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from . import drivers
from .config import Config, ConfigError
from .controller import Reason, State
from .episodes import GRIPPER, Episode, Recording
from .interfaces import Array, Leader, LeaderSample
from .kinematics import D4_MM, Workspace
from .mapping import JointLimits
from .messages import explain
from .session import TeleopSession

LONGEST_CYCLE_S = 0.02
"""After a pause of this computer, the recording goes on from where it was. It never jumps ahead."""
ARRIVED_DEG = 0.3
WAIT_AT_END_S = 3.0
DIFFERENT_DEG = 2.0
TRAILING_S = 1.0
"""The FR5 never trails the recording by more than this. It stops before that."""


class ReplayError(RuntimeError):
    """This episode cannot be replayed."""


class ReplayLeader(Leader):
    """Plays recorded FR5 commands in place of a UR3, but only while the FR5 follows."""

    is_an_arm = False

    def __init__(
        self,
        q_deg: Array,
        fps: float,
        speed: float,
        ip: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._q_deg = np.array(q_deg, float)
        self._times = np.arange(len(q_deg)) / fps
        self._speed, self._clock = speed, clock
        self._following = False
        self._progress_s = self._last = 0.0

    def connect(self) -> None:
        self._last = self._clock()

    def close(self) -> None:
        pass

    def set_following(self, following: bool) -> None:
        self._following = following

    def read(self) -> LeaderSample:
        now = self._clock()
        passed, self._last = min(now - self._last, LONGEST_CYCLE_S), now
        if self._following:
            self._progress_s = min(self._progress_s + passed * self._speed, float(self._times[-1]))
        q = at(self._times, self._q_deg, self._progress_s)
        return LeaderSample(np.radians(q), now, True, progress_s=self._progress_s)


def at(times: Array, rows: Array, t: float) -> Array:
    """The joints at time `t`, between two steps if need be."""
    return np.array([np.interp(t, times, column) for column in rows.T])


# --- before anything is connected ----------------------------------------------------------------


def why_not(config: Config, recording: Recording, episode: Episode, speed: float) -> list[str]:
    """Every reason not to replay this episode with the settings in use now."""
    problems = []
    if not config.motion.all_joints:
        # The others would stand still, and the tool would take a way that nobody has recorded.
        problems.append("motion.joints: a replay needs all six joints")
    if recording.robot_type == "mock" and not drivers.is_mock(config.follower.driver):
        problems.append("it was recorded with stand-ins, not with an FR5")
    joints = episode.action[:, :GRIPPER]
    if not np.isfinite(episode.action).all() or len(joints) < 2:
        return [*problems, "some of its values are missing"]
    limits = JointLimits.from_config(config.limits)
    outside = limits.outside(joints.min(axis=0)) | limits.outside(joints.max(axis=0))
    for i in np.flatnonzero(outside):
        problems.append(
            f"J{i + 1} goes from {joints[:, i].min():.1f} to {joints[:, i].max():.1f} deg. Allowed "
            f"are {limits.low[i]:g} to {limits.high[i]:g}"
        )
    fastest, limit = fastest_deg_s(episode) * speed, config.motion.max_speed_deg_s
    if fastest.max() > limit:
        possible = np.floor(limit / fastest.max() * speed * 100) / 100
        problems.append(
            f"J{int(fastest.argmax()) + 1} would need {fastest.max():.1f} deg/s, but your limit is "
            f"{limit:g}. Repeat it at {possible:g} of its speed or less (--speed)"
        )
    tool, allowed = fastest_tool_mm_s(config, episode) * speed, config.motion.max_tool_speed_mm_s
    if tool > 1.05 * allowed:
        possible = np.floor(allowed / tool * speed * 100) / 100
        problems.append(
            f"the tool would move at {tool:.0f} mm/s, but your limit is {allowed:g}. Repeat it at "
            f"{possible:g} of its speed or less (--speed)"
        )
    # Which FR5 it is, V5 or V6, is only known once it is connected. The control loop then checks
    # every step again.
    boxes = [Workspace.from_config(config.workspace, generation) for generation in D4_MM]
    if all(box and not all(box.contains(q) for q in joints) for box in boxes):
        problems.append("the tool leaves the workspace box")
    return problems


def fastest_deg_s(episode: Episode) -> Array:
    """The highest speed of each joint, over a tenth of a second, at the original speed."""
    joints = episode.action[:, :GRIPPER]
    n = min(max(1, round(0.1 * episode.fps)), len(joints) - 1)
    return np.abs(joints[n:] - joints[:-n]).max(axis=0) * episode.fps / n


def fastest_tool_mm_s(config: Config, episode: Episode) -> float:
    """The highest speed of the tool point, over a tenth of a second, at the original speed."""
    space = config.workspace
    tool = Workspace(np.array(space.tool_offset_mm), np.zeros(3), np.zeros(3))
    n = min(max(1, round(0.1 * episode.fps)), len(episode.action) - 1)
    points = np.array([tool.tool_point(q) for q in episode.action[:, :GRIPPER]])
    return float(np.linalg.norm(points[n:] - points[:-n], axis=1).max()) * episode.fps / n


def replay_config(config: Config, episode: Episode, speed: float) -> Config:
    """The same settings, with the recording in place of the UR3. The recorded angles are already
    those of the FR5, so nothing is mapped."""
    follower = config.follower
    if follower.driver == "mock":  # the stand-in starts where the episode does
        start = episode.action[0, :GRIPPER].tolist()
        follower = replace(follower, options={**follower.options, "pose_deg": start})
    return replace(
        config,
        follower=follower,
        leader=replace(
            config.leader,
            driver="vla_fr5.replay:ReplayLeader",
            freedrive_driver="mock",
            options={"q_deg": episode.action[:, :GRIPPER], "fps": episode.fps, "speed": speed},
        ),
        mapping=replace(
            config.mapping,
            sign=(1, 1, 1, 1, 1, 1),
            offset_deg=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            calibrated="not needed for a replay",
        ),
    )


def describe(config: Config, episode: Episode, speed: float) -> str:
    joints, fastest = episode.action[:, :GRIPPER], fastest_deg_s(episode) * speed
    recorded = episode.note.get("saved", "at an unknown time")
    lines = [
        f"Episode {episode.number}: {episode.task}",
        f"Recorded {recorded}, {episode.duration_s:.1f} s long. At speed {speed:g} it takes "
        f"{episode.duration_s / speed:.1f} s.",
        "",
        "Joint   starts at   lowest   highest   fastest",
    ]
    for i in range(GRIPPER):
        lines.append(
            f"J{i + 1}      {joints[0, i]:8.1f} {joints[:, i].min():8.1f} {joints[:, i].max():9.1f}"
            f" {fastest[i]:7.1f} deg/s"
        )
    lines.append(f"Speed limit in your settings: {config.motion.max_speed_deg_s:g} deg/s")
    return "\n".join(lines)


CHECKLIST = """
THE FR5 WILL MOVE. Check each point first:
  1. A second person has the emergency stop of the FR5 in their hand, watches only the FR5, and
     has tested it today.
  2. Nobody is within reach of the FR5, and nobody can walk in.
  3. The objects stand as they did in the recording, or the table is empty. The FR5 repeats angles.
     It sees nothing, and pushes away whatever is in its path.
  4. The gripper is empty, and no hand is near it. It JUMPS to its recorded position as soon as the
     FR5 follows. Something that it holds now may fall.
  5. Speed limits, joint limits and collision detection are on in the FR5's own controller.
  6. The FR5 stands within {tolerance:g} deg of the start in the table above. Move it there with its
     own pendant. This program never does that for you.
The FR5 moves only while you hold the pedal. Release it to stop."""


# --- the replay ----------------------------------------------------------------------------------


@dataclass
class Played:
    """What the FR5 did, one row for each moment in which it followed."""

    finished: bool = False
    problem: str = ""
    """Why it ended early, if it was not the operator."""
    progress_s: Array = field(default_factory=lambda: np.zeros(0))
    """How far the recording was."""
    measured_deg: Array = field(default_factory=lambda: np.zeros((0, 6)))
    differences_deg: Array = field(default_factory=lambda: np.zeros((0, 6)))
    """Measured now, minus measured in the recording at the same moment."""


def play(
    config: Config,
    episode: Episode,
    speed: float,
    enable_motion: bool,
    stop: Callable[[], object] = bool,
    say: Callable[[str], None] = print,
    watch: Callable[[np.void, float], None] = lambda snapshot, gripper: None,
    every_s: float = 0.02,
    move_gripper: bool = True,
) -> Played:
    """Connect, play the episode once while the pedal is held, and disconnect. The caller has
    checked `why_not` and asked the operator. `watch` gets every snapshot and the gripper."""
    config = replay_config(config, episode, speed)

    def gripper(snapshot: np.void) -> float | None:
        if not move_gripper or State(int(snapshot["state"])) is not State.FOLLOWING:
            return None
        return opening_at(episode, snapshot["progress_s"], snapshot["command_deg"])

    with TeleopSession(config, enable_motion, gripper) as session:
        was, now = (x.get("generation") for x in (episode.robots, session.control.details))
        if not was and now and enable_motion:
            say(
                "NOTE: this recording does not say whether it was made with an FR5 V5.0 or V6.0. "
                "Their links differ in length. Start slowly, and watch where the tool goes."
            )
        if was and now and was != now:
            raise ReplayError(
                f"it was recorded with an FR5 {was}, and this is an FR5 {now}. Their links differ "
                "in length, so the same angles bring the tool to another place"
            )
        say("Hold the pedal to start.")
        return _watch(config, episode, session, stop, say, watch, every_s)


def opening_at(episode: Episode, progress_s: float, command_deg: Array) -> float:
    """What the gripper should do now. The FR5 trails the recording a little, so the gripper acts
    when the arm has got to the place where it did so in the recording."""
    last = min(int(progress_s * episode.fps + 1e-6), len(episode.action) - 1)
    first = max(0, last - round(TRAILING_S * episode.fps))
    rows = episode.action[first : last + 1]
    distance = np.abs(rows[:, :GRIPPER] - command_deg).max(axis=1)
    # If the arm stood still for a while, the newest of these steps counts.
    near = np.flatnonzero(distance <= distance.min() + 0.01)
    return float(np.clip(rows[near[-1], GRIPPER], 0, 1))


def run_replay(
    config: Config,
    recording: Recording,
    number: int,
    speed: float = 0.5,
    enable_motion: bool = False,
    watch_for_stop: Callable[[], object] = bool,
    ask: Callable[[str], str] = input,
    still_allowed: Callable[[], None] = lambda: None,
) -> int:
    """`watch_for_stop` is called once you have confirmed. Its result becomes true to stop.
    `still_allowed` raises if something has changed until then."""
    if not 0.05 <= speed <= 1:
        raise ConfigError("--speed must be 0.05 to 1, where 1 is the original speed")
    episode = next((e for e in recording.episodes if e.number == number), None)
    if episode is None:
        raise ReplayError(f"{recording.root} has no episode {number}")
    if problems := why_not(config, recording, episode, speed):
        raise ReplayError("\n  ".join([f"Episode {number} cannot be replayed:", *problems]))

    print(describe(config, episode, speed))
    if enable_motion:
        print(CHECKLIST.format(tolerance=config.safety.align_tolerance_deg))
        try:
            answer = ask(f'Type "replay {number}" to go on: ')
        except EOFError:
            answer = ""
        if answer.strip() != f"replay {number}":
            print("Not confirmed. Nothing moved.")
            return 1
        still_allowed()
    else:
        print("\nDry run: the FR5 is read, but will not move.")

    stop, count = watch_for_stop(), 0

    def status(s: np.void, gripper: float) -> None:
        nonlocal count
        if count % 5 == 0:
            print(f"\r{_status(s, episode.duration_s, gripper)}\x1b[K", end="")
            sys.stdout.flush()
        count += 1

    print("Ctrl+C quits.")
    played = play(
        config, episode, speed, enable_motion, lambda: stop, lambda text: print(f"\n{text}"), status
    )
    if played.problem:
        print(f"\nStopped: {played.problem}", file=sys.stderr)
    done = f"{'Finished' if played.finished else 'Stopped before the end'}."
    if len(played.differences_deg):
        largest = np.abs(played.differences_deg).max(axis=0)
        joint = int(largest.argmax())
        done += (
            f" Largest difference from the recording: {largest[joint]:.1f} deg, at J{joint + 1}."
        )
        if largest[joint] > DIFFERENT_DEG:
            done += " That is a lot: the FR5 did not repeat what was recorded."
    print(f"\n{done}")
    return 0 if played.finished else 1


def _watch(
    config: Config,
    episode: Episode,
    session: TeleopSession,
    stop: Callable[[], object],
    say: Callable[[str], None],
    watch: Callable[[np.void, float], None],
    every_s: float,
) -> Played:
    limits = JointLimits.from_config(config.limits)
    times = np.arange(len(episode.state)) / episode.fps
    shown, rows = Reason.NONE, []
    ended_at: float | None = None
    result, cycle = Played(), -1
    while not stop():
        if problem := session.problem():
            result.problem = problem
            break
        s = session.control.snapshot()
        if s is None:
            break
        state, reason, progress = State(int(s["state"])), Reason(int(s["reason"])), s["progress_s"]
        if reason is not shown and reason is not Reason.NONE:
            text = explain(
                reason, s["target_deg"], s["follower_deg"], limits,
                config.safety.align_tolerance_deg, "recording",
            )  # fmt: skip
            say(text)
            if reason is Reason.RELEASED:
                say("Hold the pedal again to go on.")
        shown = reason
        if state is State.FAULT:
            result.problem = "The FR5 does not follow after a fault."
            break
        if state is State.FOLLOWING and s["cycle"] != cycle:
            rows.append((progress, s["follower_deg"]))
        cycle = s["cycle"]
        watch(s, session.gripper.state)
        if progress >= times[-1]:
            ended_at = ended_at or time.monotonic()
            near = np.abs(s["target_deg"] - s["follower_deg"]).max() < ARRIVED_DEG
            if near or time.monotonic() - ended_at > WAIT_AT_END_S:
                result.finished = True
                break
        time.sleep(every_s)
    if rows:
        result.progress_s = np.array([progress for progress, _ in rows])
        result.measured_deg = np.array([measured for _, measured in rows])
        recorded = [at(times, episode.state[:, :GRIPPER], t) for t in result.progress_s]
        result.differences_deg = result.measured_deg - np.array(recorded)
    return result


def _status(s: np.void, length_s: float, gripper: float) -> str:
    gap = s["target_deg"] - s["follower_deg"]
    worst = int(np.abs(gap).argmax())
    return (
        f"{State(int(s['state'])).name:<9} {s['progress_s']:5.1f} of {length_s:.1f} s  "
        f"FR5 is {-gap[worst]:+.1f} deg off at J{worst + 1}  gripper {gripper:.2f}  "
        f"late cycles {s['missed']}"
    )
