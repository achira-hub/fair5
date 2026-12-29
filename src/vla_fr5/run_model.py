"""`vla-fr5 run`: a trained model moves the FR5, one trial at a time.

The model takes the place of the UR3. Everything after it is the same as in teleoperation: the same
control process, limits, fault rules and hold-to-run pedal. The model cannot reach the FR5 in any
other way.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import drivers
from .camera import Cameras
from .config import CAP_LEADER_AGE_S, CAP_LEADER_GAP_DEG, Config, ConfigError
from .controller import Reason, State
from .dataset_fields import seen_by_model
from .interfaces import Frame, Model
from .mapping import JointLimits
from .messages import explain
from .record import Keyboard, Screen, _show
from .recorder import MAX_GRIPPER_AGE_S, PACE_WITHIN
from .results import hardly_moved, same_model_elsewhere
from .session import TeleopSession
from .start_pose import StartPose, read_start_poses
from .store import lasting
from .trials import ANY_START, Stage, Trials

Watch = Callable[["np.void", "dict[str, Frame]", "Trials", "Guide", float], None]

PACE_S = 3.0
"""The pace is judged over this time while a trial runs."""
MAX_SNAPSHOT_AGE_S = 0.05
TRAILING_STEPS = 12
"""The FR5 never trails farther than this many steps, unless the model is faster than allowed."""

HARDLY_MOVED = """  The arm hardly moved. Usual causes: it did not stand where the recordings begin,
  the instruction has other words, or nothing moves at the beginning of the recordings.
"""

CHECKLIST = """
THE FR5 WILL MOVE BY ITSELF, AND NOBODY KNOWS EXACTLY WHERE. Check each point first:
  1. A second person has the emergency stop of the FR5 in their hand, watches only the FR5, and
     has tested it today.
  2. Nobody is within reach of the FR5, and nobody can walk in.
  3. `check-model` and a dry run with this model went well.
  4. The cameras stand exactly as they did in the recordings.
  5. Speed limits, joint limits and collision detection are on in the FR5's own controller.
  6. Only things that may be hit or dropped are on the table.
The model moves the FR5 only while you hold the pedal. Release it to stop."""


def check_setup(config: Config, enable_motion: bool) -> str | None:
    """The kind of robot that the model must be trained for. None: any, because nothing is real."""
    if not config.motion.all_joints:
        raise ConfigError("motion.joints: a model needs all six joints")
    if not config.cameras:
        raise ConfigError("cameras: a VLA model needs at least one camera")
    if drivers.is_mock(config.follower.driver):
        return None
    parts = {
        "model.driver": config.model.driver,
        **{f"cameras.{name}.driver": c.driver for name, c in config.cameras.items()},
    }
    if enable_motion:
        parts["gripper.driver"] = config.gripper.driver
    if names := [name for name, driver in parts.items() if drivers.is_mock(driver)]:
        raise ConfigError(f"{', '.join(names)}: still a mock. The model would see made-up values.")
    return "fr5"


def settings_of_trial(config: Config) -> dict[str, Any]:
    """Everything that decides how the FR5 follows the model, as in the settings. Trials with other
    values are no fair comparison."""
    return {
        "motion": asdict(config.motion), "safety": asdict(config.safety),
        "limits": asdict(config.limits), "workspace": asdict(config.workspace),
        "model": {"max_gap_deg": config.model.max_gap_deg, "options": config.model.options},
        "dataset": {
            "fps": config.dataset.fps, "max_episode_s": config.dataset.max_episode_s,
            "max_picture_age_s": config.dataset.max_picture_age_s,
        },
        "gripper": asdict(config.gripper) | {"options": lasting(config.gripper.options)},
        "cameras": {
            name: asdict(camera) | {"options": lasting(camera.options)}
            for name, camera in config.cameras.items()
        },
    }  # fmt: skip


def model_config(config: Config, enable_motion: bool, slower: int = 1) -> Config:
    """The same settings, with the model in place of the UR3. Its angles are already those of the
    FR5, so nothing is mapped. `slower` lowers the speed limits too. Otherwise the FR5 would answer
    a sudden wrong jump of the model with its full speed."""
    # In a dry run the model always starts again from where the real FR5 stands, and the pretended
    # one is somewhere else. Then a large difference is normal.
    gap = config.model.max_gap_deg if enable_motion else CAP_LEADER_GAP_DEG
    return replace(
        config,
        motion=replace(
            config.motion,
            max_speed_deg_s=config.motion.max_speed_deg_s / slower,
            max_tool_speed_mm_s=config.motion.max_tool_speed_mm_s / slower,
        ),
        leader=replace(
            config.leader,
            driver="vla_fr5.targets:TargetLeader",
            freedrive_driver="mock",
            options={},
        ),
        mapping=replace(
            config.mapping,
            sign=(1, 1, 1, 1, 1, 1),
            offset_deg=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            calibrated="not needed for a model",
        ),
        safety=replace(
            config.safety,
            max_leader_gap_deg=gap,
            # Targets come 30 times a second from a busy program, not 125 times from a robot. If one
            # is late, the FR5 only stands still a little longer.
            leader_max_age_s=CAP_LEADER_AGE_S,
        ),
    )


def run_model(
    config: Config,
    folder: Path | None,
    enable_motion: bool = False,
    slower: int = 1,
    stop: Callable[[], bool] = lambda: False,
    keys: Callable[[], str | None] | None = None,
    show: Callable[[str], None] = _show,
    ask: Callable[[str], str] = input,
    recording: Path | dict[str, StartPose] | None = None,
    approve: Callable[[str], None] = lambda model: None,
    screen: Screen | None = None,
    watch: Watch = lambda snapshot, pictures, trials, guide, gripper: None,
) -> int:
    """Trials until `q`, Ctrl+C or a fault. Results are kept in `folder`.

    `slower`: the FR5 takes so many times longer than in the recordings.
    `recording`: show where its episodes begin.
    `approve` gets the identity of the model before anything can move, and raises to refuse it.
    `watch` is called at every step, for a page that shows more than one line.
    """
    robot = check_setup(config, enable_motion)
    if enable_motion and folder is None:
        raise ConfigError("give a folder for the results, for example results/pi05-a")
    starts = recording or {}
    if isinstance(starts, Path):
        starts = read_start_poses(starts, config.tasks)
    asked, config = config, model_config(config, enable_motion, slower)
    if enable_motion and not drivers.is_mock(config.follower.driver):
        drivers.check_model_address(config)  # before anybody there hears from this program
    model = drivers.make_model(config, robot, slower)
    with ExitStack() as stack:
        stack.callback(model.close)
        practice = drivers.is_mock(config.model.driver)
        if practice:
            show("Practice: the model and the FR5 are made up. Nothing real can move.\n")
        else:
            show(f"Connecting to the model at {config.model.address} ...\n")
        model.connect()
        show(f"This model answers: {model.identity()}\n")
        approve(model.identity())
        screen, guide = screen or Screen(show), Guide(model, slower)
        pace = Pace(config.dataset.fps)
        trials = Trials(
            config.tasks,
            folder if enable_motion else None,
            model.identity(),
            config.dataset.max_episode_s * slower,
            screen.say,
            slower=slower,
            start=lambda task: f"this pose ({starts[task]})" if starts else ANY_START,
            remark=lambda s: HARDLY_MOVED if hardly_moved(guide.moved_deg, s) else "",
            unfair=pace.whole,
        )
        if enable_motion:
            if practice:
                show("\nWith the real FR5, this comes first:\n")
            show(f"{CHECKLIST}\n")
            for name in same_model_elsewhere(folder, model.identity()) if folder else []:
                show(f"NOTE: {name} holds trials of this same model. Is the right one running?\n")
            if ask('Type "run" to go on: ').strip() != "run":
                show("Not confirmed. Nothing moved.\n")
                return 1
            approve(model.identity())  # again: the question may have stayed open over night
        else:
            show("\nDry run: the FR5 is read, but will not move. Nothing is kept.\n")
        keyboard = keys or stack.enter_context(Keyboard())
        cameras = stack.enter_context(Cameras(drivers.make_cameras(config)))
        session = stack.enter_context(
            TeleopSession(
                config,
                enable_motion,
                guide.opening_now,
                guide_period_s=slower / config.dataset.fps,
            )
        )
        trials.invite()
        code = _loop(
            config,
            session,
            cameras,
            model,
            guide,
            trials,
            keyboard,
            screen,
            stop,
            starts,
            watch,
            pace,
            settings_of_trial(asked),
        )
        if enable_motion:
            screen.say(trials.summary())
        if folder and enable_motion and trials.done:
            screen.say(f"Results: {folder}. To compare models: vla-fr5 results FOLDER FOLDER")
    return code


class Pace:
    """How many steps a second the model really gets. The camera sets that pace. In weak light many
    cameras slow down, and others give more pictures than were asked for. The movement is then
    slower or faster than in the recordings, and the trial says nothing about the model."""

    def __init__(self, fps: float) -> None:
        self._fps = fps
        self._steps: list[float] = []

    def begin(self) -> None:
        self._steps = []

    def step(self, now: float) -> None:
        self._steps.append(now)

    @property
    def steps_per_s(self) -> float | None:
        """None if there were too few steps to say."""
        return _rate(self._steps, 1.0)

    def now(self) -> str:
        """Why this trial cannot go on, or an empty text. Looks only at the last moments."""
        newest = self._steps[-1] if self._steps else 0.0
        while_ago = next((i for i, t in enumerate(self._steps) if t >= newest - PACE_S), 0)
        rate = _rate(self._steps[while_ago:], 0.9 * PACE_S)
        return self._wrong(rate, 2 * PACE_WITHIN)

    def whole(self) -> str:
        """Why this trial does not count, or an empty text."""
        return self._wrong(self.steps_per_s, PACE_WITHIN)

    def _wrong(self, rate: float | None, within: float) -> str:
        if rate is None or abs(rate / self._fps - 1) <= within:
            return ""
        return (
            f"The model got {rate:.1f} steps a second instead of {self._fps:g}, so it moved at the "
            "wrong speed. Look at the light, the cameras and what else runs on this computer."
        )


def _rate(times: list[float], at_least_s: float) -> float | None:
    if len(times) < 2 or times[-1] - times[0] < at_least_s:
        return None
    return (len(times) - 1) / (times[-1] - times[0])


class Guide:
    """Turns the answers of the model into targets for the arm and the gripper."""

    def __init__(self, model: Model, slower: int = 1) -> None:
        self._model, self.slower = model, slower
        self._steps = 0
        self._moving = False
        self._target = np.zeros(6)
        self.opening: float | None = None
        """What the gripper should do now, or None: leave it as it is."""
        self.answers = 0
        """How often the model said where to go, in all trials."""
        self.waits = 0
        """How often the FR5 had to wait for a late prediction in this trial."""
        self.moved_deg = 0.0
        """How far any joint got away from where this trial began."""
        self.began_deg = np.zeros(6)
        """Where the FR5 stood when this trial began."""
        self._waiting = True
        self._given: deque[tuple[np.ndarray, float]] = deque(maxlen=TRAILING_STEPS)
        """The last targets: joints in degrees, and the gripper."""
        self._count = 0
        """How many targets this trial had."""
        self._got_to = 0
        """The number of the target that the FR5 has reached. It never goes back."""

    def opening_now(self, snapshot: np.void) -> float | None:
        """For the thread of the gripper, with the newest state of the arm. An answer may come after
        the pedal was released: then the gripper keeps what it has, like the arm."""
        moves = State(int(snapshot["state"])) is State.FOLLOWING and bool(snapshot["hold"])
        return self.opening if moves else None

    def step(
        self,
        allowed: bool,
        following: bool,
        task: str,
        snapshot: np.void,
        pictures: dict[str, Frame],
        gripper_state: float,
    ) -> np.ndarray:
        """The next target, in radians. The model decides only while `allowed`."""
        if allowed and not self._moving:
            self._model.start(task)
            self.opening = None  # nothing that was meant for the trial before
            self.waits, self._waiting = 0, True  # the first wait is normal
            self._steps = 0
            self._given.clear()
            self._count = self._got_to = 0
            self.began_deg, self.moved_deg = np.array(snapshot["follower_deg"], float), 0.0
        elif self._moving and not allowed:
            self._model.pause()
            self.opening = None
        self._moving = allowed
        if allowed:
            moved = float(np.abs(snapshot["follower_deg"] - self.began_deg).max())
            self.moved_deg = max(self.moved_deg, moved)

        if allowed and self._steps % self.slower:
            self._steps += 1
        elif allowed:
            self._steps += 1
            seen = seen_by_model(snapshot, pictures, gripper_state)
            t = min(float(snapshot["follower_t"]), *(p.t for p in pictures.values()))
            # The newest target is reached only at the end of this step, so it counts as well.
            behind = self._reached(snapshot) + 1 if self._given else 0
            answer = self._model.step(seen, t, behind)
            if answer is not None and np.isfinite(answer).all():
                self.answers += 1
                self._target = np.array(answer[:6], float)
                self._given.append((np.degrees(self._target), float(np.clip(answer[6], 0, 1))))
                self._count += 1
                self._waiting = False
            elif not self._waiting:
                self.waits += 1
                self._waiting = True
            if self._given:
                # The arm trails its targets, and the gripper does not. In the recording, both were
                # noted at the same moment. So the gripper acts when the arm gets there.
                self.opening = self._given[-1 - self._reached(snapshot)][1]
        elif not following:
            # So the first target after the next press is where the FR5 stands.
            self._target = np.radians(snapshot["follower_deg"])
        # Otherwise the trial has just ended, and the FR5 brakes.
        return self._target

    def _reached(self, snapshot: np.void) -> int:
        """Which target the FR5 is told to be at now. 0 is the newest, 1 the one before.

        While the arm stands still to grasp, the targets of a model tremble around one place. An
        older one may then be the nearest again. It is over all the same: otherwise the gripper
        would open once more, just after it has closed."""
        nearest, reached = np.inf, 0
        for i, (target, _) in enumerate(reversed(self._given)):
            distance = float(np.abs(target - snapshot["command_deg"]).max())
            if distance < nearest - 1e-3:  # the newest one counts if it stands still
                nearest, reached = distance, i
        self._got_to = max(self._got_to, self._count - reached)
        return self._count - self._got_to


def _loop(
    config: Config,
    session: TeleopSession,
    cameras: Cameras,
    model: Model,
    guide: Guide,
    trials: Trials,
    keys: Callable[[], str | None],
    screen: Screen,
    stop: Callable[[], bool],
    starts: dict[str, StartPose],
    watch: Watch,
    pace: Pace,
    settings: dict[str, Any],
) -> int:
    def facts() -> dict[str, Any]:
        delays = model.delays_s() or [0.0]
        return {
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "waits": guide.waits,
            "moved_deg": round(guide.moved_deg, 2),
            "start_deg": guide.began_deg.round(2).tolist(),
            "delay_ms": [round(float(np.median(delays)) * 1000), round(max(delays) * 1000)],
            "steps_per_s": round(pace.steps_per_s or 0.0, 2) or None,
            "settings": settings,
        }

    try:
        return _run_trials(
            config,
            session,
            cameras,
            model,
            guide,
            trials,
            keys,
            screen,
            stop,
            starts,
            watch,
            facts,
            pace,
        )
    finally:
        # Ctrl+C at the question, or an error. A failed trial must not vanish because of that.
        trials.give_up(time.monotonic(), facts)


def _run_trials(
    config: Config,
    session: TeleopSession,
    cameras: Cameras,
    model: Model,
    guide: Guide,
    trials: Trials,
    keys: Callable[[], str | None],
    screen: Screen,
    stop: Callable[[], bool],
    starts: dict[str, StartPose],
    watch: Watch,
    facts: Callable[[], dict[str, Any]],
    pace: Pace,
) -> int:
    limits = JointLimits.from_config(config.limits)
    period = 1 / config.dataset.fps
    stepped, count, shown = float("-inf"), 0, Reason.NONE
    while trials.stage is not Stage.FINISHED:
        # The first camera sets the pace, as in a recording. So the model sees pictures and angles
        # with the same small time difference as in its training.
        cameras.wait(1.5 * period)
        if time.monotonic() - stepped < 0.6 * period:
            continue
        stepped = time.monotonic()
        if stop():
            screen.say("Stopping.")
            return 0
        s, pictures = session.control.snapshot(), cameras.newest()
        now = time.monotonic()  # after them, so that nothing can seem to come from the future
        if s is None:  # only if the control process died while writing
            screen.say("Stopped: the control process sends no data.")
            return 1
        state, reason = State(int(s["state"])), Reason(int(s["reason"]))
        text = explain(
            reason, s["target_deg"], s["follower_deg"], limits, config.safety.align_tolerance_deg,
            "model",
        )  # fmt: skip

        broken = session.problem() or cameras.problem() or model.problem()
        if not broken and state is State.FAULT:
            broken = text
        gripper_age_s = session.gripper.age_s(now)
        blind = _blind(now, s, pictures, config.dataset.max_picture_age_s, gripper_age_s)
        if trials.running and (broken or blind):
            trials.end(now, f"Stopped. {broken or blind}")
        # The first picture of a trial counts too, and not only those after it.
        hindered = blind if trials.stage is Stage.WAITING else ""
        if hindered and not trials.hindrance:
            screen.say(f"The model cannot start yet. {hindered} Release the pedal, and try again.")
        trials.hindrance = hindered
        if broken and trials.stage is not Stage.REVIEW:  # a trial still gets its verdict
            screen.say(f"Stopped. {broken}\nFix the cause, then give the same command.")
            return 1
        if reason is not shown and reason not in (Reason.NONE, Reason.RELEASED):
            if trials.stage in (Stage.READY, Stage.WAITING):
                screen.say(text)
        shown = reason

        following = state is State.FOLLOWING and bool(s["command_valid"])
        ran = trials.running
        trials.step(now, following, text or "The FR5 stopped.", keys(), facts)
        if trials.running:
            if not ran:
                pace.begin()
            pace.step(now)
            if wrong := pace.now():
                trials.end(now, f"Stopped. {wrong}")
        target = guide.step(
            trials.running and following, following, trials.task, s, pictures, session.gripper.state
        )
        session.control.send_target(target, go=trials.may_move, ok=model.problem() is None)
        watch(s, pictures, trials, guide, session.gripper.state)
        if count % 5 == 0:
            screen.status(status_line(s, trials, guide, model, session.gripper.state, starts))
        count += 1
    return 0


def _blind(
    now: float, s: np.void, pictures: dict[str, Frame], max_age_s: float, gripper_age_s: float
) -> str:
    """Why the model does not see what is happening now, or an empty text."""
    if not 0 <= now - s["t"] <= MAX_SNAPSHOT_AGE_S:
        return "The control loop was silent."
    for name, picture in pictures.items():
        if not 0 <= now - picture.t <= max_age_s:
            return f"The {name} camera gave no new picture for {now - picture.t:.2f} s."
    if not gripper_age_s <= MAX_GRIPPER_AGE_S:  # the same limit as in a recording
        return (
            f"The gripper gave no new position for {gripper_age_s:.2f} s. If its driver waits "
            "until it has finished moving, see `can_read_while_moving` in interfaces.py."
        )
    return ""


def status_line(
    s: np.void,
    trials: Trials,
    guide: Guide,
    model: Model,
    gripper: float,
    starts: dict[str, StartPose],
) -> str:
    """The most important first, because a narrow window cuts off the end."""
    parts = [f"[{trials.stage.value}] trial {trials.number}"]
    if not trials.running:
        parts.append(f"FR5 {State(int(s['state'])).name.lower()}")
    start = starts.get(trials.task)
    if start and trials.stage in (Stage.READY, Stage.WAITING):
        parts.append(start.compare(s["actual_deg"]))
    else:
        ahead = s["target_deg"] - s["actual_deg"]
        worst = int(np.argmax(np.abs(ahead)))
        parts.append(f"model: turn J{worst + 1} by {ahead[worst]:+.1f} deg")
    parts.append(f"gripper {gripper:.2f}")
    if trials.running and (delays := model.delays_s()):
        parts.append(f"delay {max(delays) * 1000:.0f} ms")
        parts.append(f"waits {guide.waits}")
    return "  ".join(parts)
