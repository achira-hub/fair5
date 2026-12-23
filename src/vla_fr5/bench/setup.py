"""Setting up: connections, this computer, the joint readings, the calibration and the cameras.
The program only reads here. The person moves the arms by hand."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import drivers
from ..calibrate import (
    ASKED_MOVE_DEG,
    MIN_MOVE_DEG,
    CalibrationError,
    compare,
    read_still,
    save,
    unusual,
)
from ..camera import Cameras
from ..check import FAILED, OK, Report, run_check
from ..config import CALIBRATION, PROJECT_ROOT, Config
from ..controller import Reason, State
from ..interfaces import Array, DriverError, Frame
from ..mapping import JointLimits, JointMapping
from ..messages import explain
from ..session import TeleopSession
from .arms import NAMES, Arms
from .talk import Status, Talk, Verdict

if TYPE_CHECKING:
    from .history import History

TURNED_DEG = 15.0
"""A joint that turned this far was meant. A smaller movement may be a shaking hand."""
CLEARLY = 2.0
"""And this many times farther than any other joint."""
EYE_DEG, WRONG_DEG = 5.0, 10.0
"""How well two arms can be brought into the same pose by eye, and what is more than that."""
DARK = 0.5
"""A covered camera gets darker than this share of its picture before."""
MOVED_PX = 4.0
"""A camera that was not touched gives less than this, of 640 pixels."""
SURE = 0.08
"""Below this, two pictures have too little in common to say how far they are apart."""


@dataclass
class Bench:
    """What every test gets."""

    config: Config
    params: dict[str, Any] = field(default_factory=dict)
    motion: bool = False
    """Whether the FR5 and the gripper may move at all."""
    calibration: Path = CALIBRATION
    references: Path = PROJECT_ROOT / "config" / "camera_reference"
    recordings: Path = PROJECT_ROOT / "datasets"
    results: Path = PROJECT_ROOT / "results"
    history: History = field(default_factory=lambda: _history())
    """What was passed before. The real FR5 does not move without it."""
    panel: Path | None = None
    """The arms on the screen. None if the settings name the real ones."""
    still_allowed: Callable[[], object] = bool  # one with a name, because this is sent elsewhere
    """Checked again after the checklist, which may have stayed open over night."""
    moved: bool = False
    """The FR5 got a command in this test."""
    facts: dict[str, Any] = field(default_factory=dict)
    """Goes into the verdict, however the test ends."""


def _history() -> History:
    from .history import History

    return History()


def hardware(b: Bench) -> dict[str, str]:
    """Model and firmware of both robots. If they change, every test has to be done again."""
    drivers_ = {"UR3": b.config.leader.driver, "FR5": b.config.follower.driver}
    with Arms(b.config) as arms:
        assert arms.leader and arms.follower
        found = {"UR3": arms.leader.version(), "FR5": arms.follower.version()}
    for name, version in found.items():
        if not version and b.panel is None and not drivers.is_mock(drivers_[name]):
            raise DriverError(
                f"the driver of the {name} does not tell its model and firmware, so nobody would "
                "notice an exchanged robot. It needs the method `version`"
            )
    b.facts["hardware"] = found
    return found


# --- connections ---------------------------------------------------------------------------------


def connections(b: Bench, talk: Talk) -> Verdict:
    words: dict[str, Status] = {OK: "ok", FAILED: "fail"}
    missing = drivers.stand_ins(b.config) if b.panel is None else []

    class Page(Report):
        def add(self, name: str, status: str, text: str) -> None:
            self.failed |= status == FAILED
            name = name.removesuffix(" (mock)").replace("hold-to-run", "pedal")
            made_up = name in missing or (name == "gripper position" and "gripper" in missing)
            if status == FAILED or not made_up:  # a stand-in that answers proves nothing
                talk.result(name, words.get(status, "warn"), text)

    seconds = float(b.params.get("seconds", 5))
    inputs = [name for name in ("pedal", "gripper input") if name not in missing]
    talk.now(
        f"Press and release the {' and the '.join(inputs)} now" if inputs else "Wait",
        f"The program connects to everything and measures for {seconds:g} seconds. Nothing moves.",
    )
    run_check(b.config, seconds, talk.say, Page(talk.say))
    for name in missing:
        talk.result(name, "skip", "only a stand-in in your settings, so it was not tested")
    if any(r["status"] == "fail" for r in talk.results):
        return talk.verdict()
    hardware(b)
    return talk.verdict()


# --- this computer -------------------------------------------------------------------------------


def computer(b: Bench, talk: Talk) -> Verdict:
    """The real control loop with made-up arms: is this computer punctual enough?"""
    seconds = float(b.params.get("seconds", 20))
    talk.now(
        "Wait",
        f"The control loop runs for {seconds:g} seconds with made-up arms. Use this computer as "
        "you will while recording. A late command would make the FR5 jerk or stop.",
    )
    config = drivers.with_mocks(b.config)
    late: list[float] = []
    followed, fault = False, ""
    with TeleopSession(config, enable_motion=False) as session:
        first = session.control.snapshot()
        end, cycle = time.monotonic() + seconds, -1

        def look() -> bool | None:
            nonlocal cycle, followed, fault
            s = session.control.snapshot()
            if s is not None and s["cycle"] != cycle:
                followed |= State(int(s["state"])) is State.FOLLOWING
                if State(int(s["state"])) is State.FAULT:
                    fault = explain(
                        Reason(int(s["reason"])), s["target_deg"], s["follower_deg"],
                        JointLimits.from_config(config.limits), config.safety.align_tolerance_deg,
                    )  # fmt: skip
                cycle = int(s["cycle"])
                late.append(float(s["lateness_s"]) * 1000)
                left = end - time.monotonic()
                talk.live(progress=seconds - left, length=seconds, late_ms=late[-1])
            return True if time.monotonic() > end or session.problem() else None

        talk.wait(look, every_s=0.002)
        last = session.control.snapshot()
        problem = session.problem()
    if problem or first is None or last is None or last["cycle"] == first["cycle"]:
        talk.result("Control loop", "fail", problem or "it did not run")
        return talk.verdict()
    if fault or not followed:
        text = f"it stopped with a fault: {fault}" if fault else "the made-up FR5 never followed"
        talk.result("Control loop", "fail", text)
    else:
        talk.result("Control loop", "ok", "the made-up FR5 followed the whole time")
    rate = (last["cycle"] - first["cycle"]) / (last["t"] - first["t"])
    wanted, missed = config.motion.rate_hz, int(last["missed"] - first["missed"])
    good = abs(rate / wanted - 1) < 0.01
    talk.result("Rate", "ok" if good else "fail", f"{rate:.1f} cycles a second, wanted {wanted:g}")
    text = f"{missed} late cycles in {seconds:g} s"
    if missed:
        text += ". Close other programs, connect the power supply, and switch off power saving"
    talk.result("Late cycles", "ok" if not missed else "warn", text)
    worst, limit = max(late), config.safety.deadline_hard_s * 1000
    talk.result(
        "Largest delay", "ok" if worst < limit / 2 else "fail",
        f"{worst:.1f} ms. At {limit:g} ms the FR5 would stop",
    )  # fmt: skip
    return talk.verdict(late_ms=late[:: max(1, len(late) // 1500)])


# --- what the program reads from the arms --------------------------------------------------------


def state(b: Bench, talk: Talk) -> Verdict:
    with Arms(b.config) as arms:

        def show() -> None:
            talk.live(**arms.live())

        key = talk.choose(
            "Compare these numbers with both pendants",
            "Do both pendants show the same angles for every joint? Move an arm a little by hand: "
            "the picture and the numbers should follow at once.",
            {"same": "All numbers are the same", "different": "Some are different",
             "end": "Only look, then finish"},
            meanwhile=show,
        )  # fmt: skip
        now = arms.read()
    for arm, values in now.items():
        name = f"{NAMES[arm]} state"
        if values["problem"]:
            talk.result(name, "fail", f"the {NAMES[arm]} {values['problem']}")
        elif arm == "fr5" and not values["ready"]:
            talk.result(name, "warn", "no fault, but not enabled, or in drag mode")
        else:
            talk.result(name, "ok", f"{values['rate']} readings a second, no fault")
    if key != "end":
        same = key == "same"
        talk.result(
            "Joint angles", "ok" if same else "fail",
            "the same as on both pendants" if same else "different from the pendants. Check that "
            "the pendant shows joint angles in degrees, and that the addresses are not swapped",
        )  # fmt: skip
    return talk.verdict()


# --- joint by joint ------------------------------------------------------------------------------


def joints(b: Bench, talk: Talk) -> Verdict:
    """Each joint is turned by hand. It must be the one that the program sees turning."""
    which = tuple(b.params.get("arms") or ("ur3", "fr5"))
    how = {
        "ur3": "Hold the freedrive button on the back of its pendant, or use its Move screen.",
        "fr5": "Use the pendant of the FR5 at low speed, or its drag button.",
    }
    with Arms(b.config, which) as arms:
        for arm in which:
            for j in range(6):
                _one_joint(talk, arms, arm, j, how[arm])
    return talk.verdict()


def _one_joint(talk: Talk, arms: Arms, arm: str, j: int, how: str) -> None:
    label = f"{NAMES[arm]} J{j + 1}"
    while True:
        start = arms.q_deg(arm)
        talk.pressed()
        talk.now(
            f"Turn joint {j + 1} of the {NAMES[arm]} by about 20 degrees",
            f"Only this joint, in any direction. {how}",
            {"skip": "Skip this joint"},
        )

        def turned(start: Array = start) -> int | None:
            now = arms.q_deg(arm)
            away = np.abs(now - start)
            talk.live(**arms.live(), marked={"arm": arm, "joint": j, "away": now - start})
            k = int(away.argmax())
            others = np.delete(away, k).max()
            return k if away[k] >= TURNED_DEG and away[k] >= CLEARLY * others else None

        seen = talk.wait(turned)
        if seen == "skip":
            return talk.result(label, "skip", "not tested")
        if seen == j:
            return talk.result(label, "ok", "the program saw the same joint turning")
        answer = talk.choose(
            f"The program sees joint {int(seen) + 1} turning, not joint {j + 1}",  # type: ignore[arg-type]
            "Which one did you turn?",
            {"again": "I turned another one. Try again", "sure": f"I really turned joint {j + 1}"},
        )
        if answer == "sure":
            return talk.result(
                label, "fail", f"the program saw J{int(seen) + 1} turning. Do not go on"  # type: ignore[arg-type]
            )  # fmt: skip


# --- calibration ---------------------------------------------------------------------------------


def calibration(b: Bench, talk: Talk) -> Verdict:
    """Two poses give sign and offset of every joint. A third one checks them."""
    how = (
        "UR3: hold the freedrive button on the back of its pendant. FR5: use its drag button or "
        "its pendant at low speed. Same pose means: it looks the same from behind each base."
    )
    with Arms(b.config) as arms:
        assert arms.leader and arms.follower
        poses: list[tuple[Array, Array]] = []

        def show() -> None:
            now = arms.live()
            if poses and "ur3" in now and "fr5" in now:
                now["moved"] = {"ur3": now["ur3"] - poses[-1][0], "fr5": now["fr5"] - poses[-1][1]}
            talk.live(**now, asked_deg=ASKED_MOVE_DEG)

        def take(title: str, text: str) -> tuple[Array, Array]:
            while True:
                talk.choose(title, text, {"still": "Both arms are still"}, meanwhile=show)
                try:
                    return read_still(arms.leader, arms.follower, b.config)  # type: ignore[arg-type]
                except CalibrationError as e:
                    talk.say(str(e))

        while True:
            poses.clear()
            poses.append(take("Pose 1: bring both arms into the same pose", how))
            poses.append(
                take(
                    f"Pose 2: turn every joint by about {ASKED_MOVE_DEG:g} degrees",
                    "The same way on both arms. The bars show how far each joint has turned. Every "
                    "bar should reach its mark.",
                )
            )
            ur3, fr5 = (np.array(rows) for rows in zip(*poses, strict=True))
            try:
                found = compare(ur3, fr5, bool(b.params.get("exact")))
            except CalibrationError as e:
                talk.choose("This does not fit yet", str(e), {"again": "Start again"})
                continue
            table = vars(found)
            talk.live(**arms.live(), calibration=table)
            answer = talk.choose(
                "Do these values look right?",
                "Sign +1 and offset 0 are normal for most joints. Look twice at any other value.",
                {
                    "save": "Yes. Check them with a third pose",
                    "again": "Start again",
                    "drop": "Stop, and save nothing",
                },
            )
            if answer == "drop":
                talk.result("Calibration", "skip", "not saved")
                return talk.verdict(calibration=table)
            if answer == "save" and (odd := unusual(found)):
                sure = talk.choose(
                    "Look at these joints once more", f"{odd} Turn each of them on both arms, and "
                    "watch from behind each base.",
                    {"sure": "I have checked them. Go on", "again": "Start again"},
                )  # fmt: skip
                answer = "save" if sure == "sure" else "again"
            if answer == "save":
                break

        # Not saved yet: a wrong one would replace the one that worked until now.
        mapping = JointMapping(np.array(found.sign, float), np.array(found.offset_deg, float))
        text = (
            "Bring both arms into the same pose once more. Every joint must be at least "
            f"{MIN_MOVE_DEG:g} degrees away from where it was in both poses before. Only then a "
            "wrong sign shows."
        )
        while True:
            ur3_deg, fr5_deg = take("Pose 3: check it with a new pose", text)
            near = np.min(
                [np.minimum(abs(ur3_deg - a), abs(fr5_deg - b)) for a, b in poses], axis=0
            )
            if not (same := np.flatnonzero(near < MIN_MOVE_DEG)).size:
                break
            text = (
                f"{', '.join(f'J{i + 1}' for i in same)} still stand almost as in pose 1 or 2. "
                f"Turn them by at least {MIN_MOVE_DEG:g} degrees more, on both arms."
            )
        error = mapping.to_follower_deg(np.radians(ur3_deg)) - fr5_deg
        for i, deg in enumerate(error):
            status: Status = "ok" if abs(deg) <= EYE_DEG else "warn"
            text = f"{deg:+.1f} deg apart"
            if abs(deg) > WRONG_DEG:
                status, text = "fail", f"{text}. Its sign or offset is wrong. Calibrate again"
            talk.result(f"J{i + 1}", status, text)
    if (abs(error) > WRONG_DEG).any():
        talk.result("Calibration", "fail", "not saved. The one from before is still in its file")
    else:
        b.calibration.parent.mkdir(parents=True, exist_ok=True)
        save(found, b.calibration)
        far = float(found.leftover_deg.max())
        talk.result("Calibration", "ok", f"saved. The first two poses agreed within {far:.1f} deg")
    return talk.verdict(calibration=table, error_deg=error)


# --- cameras -------------------------------------------------------------------------------------


def cameras(b: Bench, talk: Talk) -> Verdict:
    """Which camera is which, how good its pictures are, and whether it was moved."""
    import cv2

    config = b.config
    if missing := [n for n, c in config.cameras.items() if c.driver == "mock"]:
        for name in missing:
            talk.result(name, "skip", "only a stand-in in your settings. Add your camera there")
        if len(missing) == len(config.cameras):
            return talk.verdict("No camera is set up yet.")
    before = _references(b)
    with ExitStack() as stack:
        views = stack.enter_context(Cameras(drivers.make_cameras(config)))
        began = {name: (f.index, f.t) for name, f in views.newest().items()}

        def show() -> dict[str, Frame]:
            if problem := views.problem():
                raise DriverError(problem)
            now = views.newest()
            talk.pictures(now | {f"before {n}": Frame(p, 0, 1) for n, p in before.items()})
            facts: dict[str, dict[str, Any]] = {n: quality(f.image) for n, f in now.items()}
            for name, picture in before.items():
                if name in now:
                    facts[name]["shift"] = shift(picture, now[name].image)
            talk.live(cameras=facts)
            time.sleep(0.05)
            return now

        for name in config.cameras:
            _which_camera(talk, show, name)
        talk.choose(
            "Look at every picture",
            "Is it sharp and bright? Can you see the gripper, the objects and the whole table? "
            "Nothing important may leave the picture while the arm moves."
            + (" Move the slider to compare with the saved picture." if before else ""),
            {"good": "All pictures are good"},
            meanwhile=show,
        )
        last = show()
        for name, frame in last.items():
            index, t = began[name]
            rate = (frame.index - index) / max(1e-6, frame.t - t)
            wanted = config.cameras[name].fps
            q = quality(frame.image)
            text = f"{rate:.0f} pictures a second, wanted {wanted}. Brightness {q['bright']:.0%}"
            status: Status = "ok" if rate > 0.9 * wanted else "fail"
            if not 0.12 < q["bright"] < 0.9:
                status = "warn" if status == "ok" else status
                text += ", which is too dark" if q["bright"] < 0.5 else ", which is too bright"
            talk.result(f"{name} picture", status, text)
            if name in before:
                _place(talk, name, before[name], frame.image)
        answer = talk.choose(
            "Remember these pictures?",
            "Before every recording and every trial, this test then shows whether a camera was "
            "moved. A model that sees from another place than in its recordings fails."
            + (" This replaces the pictures that are saved now." if before else ""),
            {"save": "Save as the right places", "keep": "Do not save"},
        )
        if answer == "save":
            b.references.mkdir(parents=True, exist_ok=True)
            for name, frame in last.items():
                bgr = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(b.references / f"{name}.png"), bgr)
            talk.result("Camera places", "ok", "saved")
    return talk.verdict()


def _which_camera(talk: Talk, show: Any, name: str) -> None:
    first = {n: quality(f.image)["bright"] for n, f in show().items()}
    talk.pressed()
    talk.now(
        f"Cover the {name} camera with your hand",
        "This shows whether two cameras are swapped. That is easy to miss and ruins a model.",
        {"skip": "Skip"},
    )

    def covered() -> str | None:
        now = {n: quality(f.image)["bright"] for n, f in show().items()}
        dark = [n for n in now if now[n] < DARK * first[n]]
        return f"covered {dark[0]}" if len(dark) == 1 else None

    seen = talk.wait(covered)
    if seen == "skip":
        return talk.result(name, "skip", "not tested whether this is the right camera")
    if seen == f"covered {name}":
        talk.result(name, "ok", "this is the right camera")
    else:
        other = str(seen).removeprefix("covered ")
        talk.result(name, "fail", f"the picture of '{other}' went dark. Swap them in the settings")
    talk.now("Take your hand away", "")
    talk.wait(
        lambda: all(quality(f.image)["bright"] > 0.8 * first[n] for n, f in show().items()) or None,
        timeout_s=20,
    )


def quality(image: np.ndarray) -> dict[str, float]:
    import cv2

    gray = cv2.cvtColor(image[::2, ::2], cv2.COLOR_RGB2GRAY)
    return {
        "bright": float(gray.mean()) / 255,
        "sharp": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def shift(before: np.ndarray, now: np.ndarray) -> list[float] | None:
    """How far the picture has moved, in pixels of a 640 wide one. None: too different to say."""
    import cv2

    if before.shape != now.shape:
        return None
    a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (before, now))
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    found: Any = cv2.phaseCorrelate(a, b, window)  # type: ignore
    (x, y), sure = found
    if sure < SURE:
        return None
    scale = 640 / before.shape[1]
    return [x * scale, y * scale]


def _place(talk: Talk, name: str, before: np.ndarray, now: np.ndarray) -> None:
    label = f"{name} place"
    if (moved := shift(before, now)) is None:
        return talk.result(
            label, "warn", "too different from the saved picture to measure. Compare it by eye"
        )
    far = float(np.linalg.norm(moved))
    if far > MOVED_PX:
        text = f"it has moved: the picture is {far:.0f} pixels away. Turn it back with the slider"
        return talk.result(label, "fail", text)
    talk.result(label, "ok", f"it stands where it was, within {far:.1f} pixels")


def _references(b: Bench) -> dict[str, np.ndarray]:
    """The saved pictures. Or, if an episode is named, its first ones."""
    import cv2

    if folder := b.params.get("folder"):
        from ..episodes import load
        from ..validate import pictures

        episode = load(b.recordings / folder).episodes[int(b.params.get("episode", 0))]
        return {
            name: next(iter(pictures(video, episode.fps, "rgb24")))
            for name, video in episode.videos.items()
            if name in b.config.cameras
        }
    out = {}
    for name in b.config.cameras:
        if (path := b.references / f"{name}.png").is_file():
            image = cv2.imread(str(path))
            if image is not None:
                out[name] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return out
