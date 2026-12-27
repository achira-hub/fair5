"""Recording, a check of what was recorded, and repeating it on the FR5."""

from __future__ import annotations

import threading
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .. import drivers
from ..camera import Cameras
from ..config import Config, ConfigError
from ..episodes import GRIPPER, Episode, load
from ..interfaces import Array
from ..kinematics import flange_pose
from ..mapping import JointLimits
from ..practice import Panel, with_screen_pedal
from ..record import Screen, run_record
from ..recorder import DISCARD, NO, QUIT, START_STOP, YES, Moment, Recorder, Stage
from ..replay import Played, ReplayError, fastest_deg_s, play, why_not
from ..validate import check_numbers, check_pictures, measure_lag, pictures
from .arms import Arms, session_live
from .motion import ask_first, fr5_now
from .paths import backwards
from .setup import Bench
from .talk import Status, Talk, Verdict

LATE_PICTURE_S = 0.12
"""A picture that shows the arm this much later than its angles say is noted as slow."""
ALIKE = 0.6
"""How well the changes in the pictures must match the speed of the arm (1 is exactly)."""
SURE_S = 0.1
"""When delays further apart than this fit equally well, none of them is reported."""
CLOSE_DEG, FAR_DEG = 1.0, 2.0
OPEN = 0.5


class PageScreen(Screen):
    """What the terminal would show goes into the log. The page has its own status."""

    def __init__(self, talk: Talk) -> None:
        super().__init__(lambda text: None)
        self._talk = talk

    def say(self, text: str) -> None:
        self._talk.say(text.replace("\a", "").strip("\n"))

    def status(self, text: str) -> None:
        pass


# --- recording ------------------------------------------------------------------------------------

BUTTONS: dict[Stage, dict[str, str]] = {
    Stage.READY: {START_STOP: "Record", QUIT: "Finish"},
    Stage.WAITING: {DISCARD: "Not now"},
    Stage.RECORDING: {START_STOP: "Stop", DISCARD: "Throw away and redo"},
    Stage.REVIEW: {YES: "It worked. Save it", NO: "It failed", DISCARD: "Throw it away"},
}


def folder_named(root: Path, name: str) -> Path:
    """A folder directly inside `root`. A name from a web page must not lead anywhere else."""
    if not name or name.startswith(".") or not all(c.isalnum() or c in "-_." for c in name):
        raise ConfigError("give a name of letters, digits, - and _, for example cube")
    return root / name


def _record(b: Bench, talk: Talk, folder: Path, one: bool, text: str) -> int:
    """Returns how many episodes were saved."""
    shown: Any = None
    saved, began = 0, 0.0

    def keys() -> str | None:
        if one and saved:
            return QUIT
        return talk.pressed()

    def watch(m: Moment, recorder: Recorder) -> None:
        nonlocal shown, saved, began
        saved = recorder.episode - 1
        stage = recorder.stage
        if stage is Stage.RECORDING and (shown or [None])[0] is not stage:
            began = m.now
        state = [stage, recorder.episode, recorder.task, recorder.saving]
        if state != shown and stage is not Stage.FINISHED:
            shown = state
            titles = {
                Stage.READY: f"Next: {recorder.task}",
                Stage.WAITING: "Hold the pedal. The recording starts with it",
                Stage.RECORDING: f"Recording: {recorder.task}",
                Stage.REVIEW: "Did it work?",
            }
            texts = {
                Stage.READY: "Place the objects and line the arms up. Then press Record.",
                Stage.WAITING: "Begin to move at once. Release the pedal to end the episode.",
                Stage.RECORDING: text,
                Stage.REVIEW: "Only good demonstrations should be saved.",
            }
            talk.now(titles[stage], texts[stage], BUTTONS[stage])
        talk.live(
            **session_live(b.config, m.snapshot, m.gripper_state), stage=stage.value,
            steps=recorder.steps, dropped=sum(recorder.dropped.values()), saved=saved,
            progress=m.now - began if stage is Stage.RECORDING else None,
            length=b.config.dataset.max_episode_s, saving=recorder.saving,
        )  # fmt: skip
        talk.pictures(m.pictures)
        talk.saving(recorder.saving)

    code = run_record(
        b.config, folder, bool(b.params.get("keep_failures")), talk.stopped, keys,
        screen=PageScreen(talk), watch=watch,
    )  # fmt: skip
    if code:
        talk.result("Recording", "fail", "it stopped by itself. The reason is in the log")
    return saved


def record(b: Bench, talk: Talk) -> Verdict:
    folder = folder_named(b.recordings, str(b.params.get("folder", "")))
    ask_first(
        b, talk, "The FR5 will copy the UR3",
        "At most "
        f"{b.config.motion.max_speed_deg_s:g} degrees a second. The UR3 becomes loose at once, so "
        "hold it.", ur3=True,
    )  # fmt: skip
    before = _count(folder)
    saved = _record(b, talk, folder, False, "Release the pedal, or press Stop, when it is done.")
    talk.result("Episodes", "ok" if saved else "skip", f"{saved} in {folder.name}, {before} before")
    return talk.verdict(
        f"{max(0, saved - before)} new episodes. Look at them next.", folder=folder.name
    )


def _count(folder: Path) -> int:
    try:
        return len(load(folder).episodes)
    except Exception:  # new, or empty
        return 0


def test_recording(b: Bench, talk: Talk) -> Verdict:
    """One short episode, and then everything that can be measured in it."""
    folder = b.recordings / f"test-{datetime.now():%Y%m%d-%H%M%S}"
    ask_first(
        b, talk, "You will record one test episode of about 15 seconds",
        f"At most {b.config.motion.max_speed_deg_s:g} degrees a second. The FR5 copies the UR3. "
        "The UR3 becomes loose at once, so hold it.", ur3=True,
    )  # fmt: skip
    if not _record(
        b, talk, folder, True,
        "Turn every joint by about 10 degrees. Start and stop briskly, several times, and wait a "
        "second after each stop. Open and close the gripper twice. Release the pedal after about "
        "15 seconds.",
    ):  # fmt: skip
        talk.result("Episode", "skip", "none was saved")
        return talk.verdict()
    talk.now("Checking what was recorded", "")
    judge_episode(talk, load(folder).episodes[-1])
    return talk.verdict(folder=folder.name)


def judge_episode(talk: Talk, e: Episode) -> None:
    found = check_numbers(e)
    gaps = np.diff(e.time_s)
    timing: Status = "ok" if not found.missing_steps else "warn"
    talk.result(
        "Steps", timing,
        f"{len(e.time_s)} steps, {(len(gaps)) / (e.time_s[-1] - e.time_s[0]):.1f} a second "
        f"(wanted {e.fps:g}), {found.missing_steps} missing",
    )  # fmt: skip
    if lag := measure_lag(e):
        status: Status = "ok" if 0 < lag[0] < 0.2 else "fail"
        talk.result("FR5 against its command", status, f"it follows {lag[0] * 1000:.0f} ms later")
    else:
        talk.result("FR5 against its command", "skip", "it moved too little to measure this")
    switched = int(np.abs(np.diff(e.action[:, GRIPPER] > OPEN)).sum())
    text = f"opened or closed {switched} times"
    talk.result("Gripper", "ok" if switched else "skip", text)
    for camera in e.videos:
        errors, warnings = check_pictures(e, camera)
        dropped = found.dropped.get(camera, 0)
        text = "; ".join(errors + warnings) or f"complete, {dropped} pictures dropped"
        talk.result(f"{camera} video", "fail" if errors else "warn" if warnings else "ok", text)
        found_delay = None if errors else camera_delay(e, camera)
        name = f"{camera} against the arm"
        if found_delay is None:
            text = "could not be measured. The arm must start and stop briskly, in the picture"
            talk.result(name, "skip", text)
        else:
            late = found_delay[0]
            talk.result(
                name, "ok" if abs(late) <= LATE_PICTURE_S else "warn",
                f"the pictures show the arm {late * 1000:.0f} ms later than its angles",
            )  # fmt: skip
    for text in found.errors:
        talk.result(f"Error: {text[:40]}", "fail", text)
    for text in found.warnings:
        talk.result(f"Note: {text[:40]}", "warn", text)


def camera_delay(e: Episode, camera: str) -> tuple[float, float] | None:
    """How much later the pictures show a movement than the joint angles do, and how sure that is.

    The pictures change most while the arm is fastest. So the change from picture to picture is
    compared with the speed of the joints, shifted by every possible delay. An arm that moves
    evenly looks alike with many delays, and then there is no answer.
    """
    taken = e.time_s - e.ages_s[camera]
    seen, seen_t = [], []
    before, before_t = None, 0.0
    for t, picture in zip(taken, pictures(e.videos[camera], e.fps), strict=False):
        now = _blocks(picture)
        if before is None:
            before, before_t = now, t
        elif t - before_t > 0.005:  # otherwise it is the same picture once more
            change = np.abs(now - before)
            change = np.maximum(0, change - 2 * np.median(change) - 1)  # without the noise
            seen.append(float(change.mean()) / (t - before_t))
            seen_t.append((t + before_t) / 2)
            before, before_t = now, t
    read = e.time_s - e.ages_s["follower"]
    speed = np.abs(np.diff(e.state[:, :GRIPPER], axis=0)).sum(axis=1)
    speed = speed / np.maximum(1e-3, np.diff(read))
    speed_t = (read[1:] + read[:-1]) / 2
    if len(seen) < 2 * e.fps:
        return None
    grid = np.arange(max(seen_t[0], speed_t[0]) + 0.5, min(seen_t[-1], speed_t[-1]) - 0.5, 0.01)
    changes = _smooth(np.array(seen_t), np.array(seen), grid)
    if len(grid) < 100 or changes.std() < 1e-6 or speed.std() < 1.0:
        return None
    delays = np.arange(-0.1, 0.4, 0.004)
    alike = np.array(
        [np.corrcoef(changes, _smooth(speed_t, speed, grid - d))[0, 1] for d in delays]
    )
    best = int(np.argmax(alike))
    also = delays[alike > alike[best] - 0.02]
    if alike[best] < ALIKE or best in (0, len(delays) - 1) or np.ptp(also) > SURE_S:
        return None
    return float(delays[best]), float(alike[best])


def _blocks(picture: np.ndarray, size: int = 8) -> np.ndarray:
    """A small picture whose points are averages, which removes most of the camera's noise."""
    h, w = (n // size for n in picture.shape[:2])
    cut = picture[: h * size, : w * size].reshape(h, size, w, size)
    return cut.mean(axis=(1, 3), dtype=np.float32)


def _smooth(t: Array, x: Array, at: Any, width_s: float = 0.2) -> Array:
    """The average of x over this time around each moment. It adds no delay."""
    area = np.concatenate([[0], np.cumsum((x[1:] + x[:-1]) / 2 * np.diff(t))])
    high, low = np.interp(at + width_s / 2, t, area), np.interp(at - width_s / 2, t, area)
    return (high - low) / width_s


# --- repeating a recorded episode ----------------------------------------------------------------


def replay(b: Bench, talk: Talk) -> Verdict:
    """The FR5 repeats an episode, as often as you like. Then: how alike were they?"""
    recording = load(folder_named(b.recordings, str(b.params.get("folder", ""))))
    number, speed = int(b.params.get("episode", 0)), float(b.params.get("speed", 0.5))
    times, dry = int(b.params.get("times", 3)), bool(b.params.get("dry")) or not b.motion
    episode = next((e for e in recording.episodes if e.number == number), None)
    if episode is None:
        raise ReplayError(f"{recording.root.name} has no episode {number}")
    config = b.config
    if dry and b.panel is None and (screen := b.params.get("screen_pedal")):
        if drivers.is_mock(config.inputs.hold.driver):
            config = with_screen_pedal(config, screen)
    if problems := why_not(config, recording, episode, speed):
        raise ReplayError("\n".join([f"Episode {number} cannot be repeated:", *problems]))
    if not dry:
        ask_first(
            b, talk, f"The FR5 will repeat episode {number} at {speed:.0%} of its speed",
            f"At most {fastest_deg_s(episode).max() * speed:.3g} degrees a second. "
            "It repeats angles and sees nothing. Put the objects where they were, or clear the "
            "table. The gripper must be empty: it JUMPS to its recorded position when the FR5 "
            "begins to follow.",
        )  # fmt: skip
    _, generation = fr5_now(b)
    runs: list[Played] = []
    worked: list[bool] = []
    with ExitStack() as stack:
        views = _cameras(config, stack)
        film = stack.enter_context(Film(episode))
        while len(runs) < times:
            _line_up(b, config, talk, episode, len(runs) + 1, times)
            talk.now(
                f"Hold the pedal: repetition {len(runs) + 1} of {times}",
                "Only a dry run: the FR5 stands still, and the faint arm shows it."
                if dry
                else "Release it at the first surprise. Compare with the recorded pictures.",
            )

            def show(s: np.void, gripper: float) -> None:
                talk.live(
                    **session_live(config, s, gripper, "recording"),
                    progress=s["progress_s"], length=episode.duration_s,
                )  # fmt: skip
                now: dict[str, Any] = dict(views.newest()) if views else {}
                talk.pictures(now | film.at(float(s["progress_s"])))

            result = play(config, episode, speed, not dry, talk.stopped, talk.say, show)
            if result.problem:
                talk.result(f"Repetition {len(runs) + 1}", "fail", result.problem)
                break
            runs.append(result)
            _judge_run(talk, len(runs), result, episode, generation)
            if dry:
                continue
            answer = talk.choose(
                "Did it do the task again?",
                "If the objects stood in the same places, a good recording works again.",
                {"yes": "Yes", "no": "No", "none": "There was nothing to do"},
            )
            if answer != "none":
                worked.append(answer == "yes")
            if len(runs) < times and not _back(b, config, talk, episode):
                break
    if worked:
        share = sum(worked) / len(worked)
        talk.result(
            "Task", "ok" if share == 1 else "warn" if share else "fail",
            f"it worked in {sum(worked)} of {len(worked)} repetitions",
        )  # fmt: skip
    data = _judge_runs(talk, runs, episode, generation)
    return talk.verdict(folder=recording.root.name, episode=number, **data)


def _cameras(config: Config, stack: ExitStack) -> Cameras | None:
    if any(c.driver == "mock" for c in config.cameras.values()):
        return None
    return stack.enter_context(Cameras(drivers.make_cameras(config)))


def _line_up(b: Bench, config: Config, talk: Talk, e: Episode, run: int, times: int) -> None:
    """Wait until someone has brought the FR5 to the start. The program never does that."""
    start, tolerance = e.action[0, :GRIPPER], config.safety.align_tolerance_deg
    limits = JointLimits.from_config(config.limits)
    buttons = {"put": "Put the practice arm there"} if b.panel else {}
    with Arms(b.config, ("fr5",)) as arms:
        since: float | None = None

        def near() -> bool | None:
            nonlocal since
            now = arms.q_deg("fr5")
            off = start - now
            talk.live(fr5=now, target=start, turn=off, allowed=tolerance, limits=vars(limits))
            if np.abs(off).max() >= tolerance:
                since = None
                return None
            since = since or time.monotonic()
            return True if time.monotonic() - since > 1 else None

        talk.pressed()
        talk.now(
            "Bring the FR5 to the start of the episode",
            f"Repetition {run} of {times}. {b.how('Use its pendant.', 'Use the orange sliders.')} "
            "The faint arm shows the start, and the "
            f"table shows how far each joint still has to turn. {tolerance:g} degrees are close "
            "enough.",
            buttons,
        )
        while talk.wait(near) == "put" and b.panel:
            Panel(b.panel).set_arm("fr5", start)


def _back(b: Bench, config: Config, talk: Talk, episode: Episode) -> bool:
    """Ready for the next repetition? The way back is offered only with an open gripper."""
    buttons = {
        "self": b.how("I bring it back with the pendant", "I bring it back with the sliders"),
        "end": "Finish",
    }
    text = "Then put the objects back."
    if episode.action[-1, GRIPPER] > OPEN:
        buttons = {"back": "Go back the same way, while I hold the pedal", **buttons}
        text = "It can go back exactly the way it came, with the gripper left open. " + text
    answer = talk.choose("The FR5 has to go back to the start", text, buttons)
    if answer == "back":
        talk.now("Hold the pedal: the FR5 goes back the same way", "")
        way = backwards(episode)

        def show(s: np.void, gripper: float) -> None:
            talk.live(
                **session_live(config, s, gripper, "recording"),
                progress=s["progress_s"], length=way.duration_s,
            )  # fmt: skip

        speed = float(b.params.get("speed", 0.5))
        result = play(
            config, way, speed, b.motion, talk.stopped, talk.say, show, move_gripper=False
        )
        return not result.problem
    return answer == "self"


def _judge_run(talk: Talk, run: int, r: Played, e: Episode, generation: str) -> None:
    name = f"Repetition {run}"
    if not len(r.differences_deg):
        return talk.result(name, "skip", "the FR5 never followed")
    largest = np.abs(r.differences_deg).max(axis=0)
    joint = int(largest.argmax())
    step = max(1, len(r.progress_s) // 300)
    now = r.measured_deg[::step]
    before = now - r.differences_deg[::step]
    mm = np.linalg.norm(_flange(now, generation) - _flange(before, generation), axis=1)
    status: Status = (
        "ok" if largest[joint] <= CLOSE_DEG else "warn" if largest[joint] <= FAR_DEG else "fail"
    )
    done = "" if r.finished else "Stopped before the end. "
    talk.result(
        name, status if r.finished else "warn",
        f"{done}At most {largest[joint]:.2f} deg from the recording, at J{joint + 1}. The flange "
        f"was {mm.mean():.1f} mm away on average, {mm.max():.1f} mm at most",
    )  # fmt: skip
    return None


def _flange(rows: Array, generation: str) -> Array:
    return np.array([flange_pose(q, generation)[:3, 3] for q in rows])


def _judge_runs(talk: Talk, runs: list[Played], e: Episode, generation: str) -> dict[str, Any]:
    """The curves of every repetition, and how far apart they were."""
    whole = [r for r in runs if r.finished and len(r.progress_s) > 10]
    grid = np.linspace(0, e.duration_s, 200)
    times = np.arange(len(e.state)) / e.fps

    def on_grid(t: Array, rows: Array) -> Array:
        return np.array([np.interp(grid, t, column) for column in rows.T]).T

    curves = [on_grid(r.progress_s, r.measured_deg) for r in whole]
    data = {
        "t": grid, "recorded": on_grid(times, e.state[:, :GRIPPER]).T,
        "runs": [c.T for c in curves],
    }  # fmt: skip
    if len(whole) >= 2:
        points = np.array([_flange(c, generation) for c in curves])
        apart = np.linalg.norm(points - points.mean(axis=0), axis=2).max(axis=0)
        status: Status = "ok" if apart.max() <= 1 else "warn" if apart.max() <= 3 else "fail"
        talk.result(
            "Alike", status,
            f"the {len(whole)} repetitions differ by {apart.mean():.2f} mm on average, "
            f"{apart.max():.2f} mm at most, from their middle",
        )  # fmt: skip
        data["apart_mm"] = apart
    return data


class Film:
    """The recorded pictures, small and ready to show. Read in the background, because that takes
    longer than starting the repetition."""

    def __init__(self, episode: Episode, every: int = 3) -> None:
        self._e, self._every = episode, every
        self._pictures: dict[str, list[bytes]] = {name: [] for name in episode.videos}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)

    def __enter__(self) -> Film:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _read(self) -> None:
        for name, video in self._e.videos.items():
            for i, picture in enumerate(pictures(video, self._e.fps, "rgb24")):
                if self._stop.is_set():
                    return
                if i % self._every == 0:
                    self._pictures[name].append(jpeg(picture))

    def at(self, t: float) -> dict[str, bytes]:
        i = int(t * self._e.fps / self._every)
        return {f"recorded {n}": p[min(i, len(p) - 1)] for n, p in self._pictures.items() if p}


def jpeg(image: np.ndarray, quality: int = 80) -> bytes:
    import cv2

    good, data = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    return data.tobytes() if good else b""
