"""Tests in which the FR5 moves. Only while the pedal is held, through the same control loop, start
checks and limits as everything else.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import drivers
from ..config import Config, ConfigError
from ..controller import TOOL_SPEED_AIM, Reason, State
from ..episodes import Episode, Recording
from ..interfaces import Array, DriverError
from ..kinematics import Workspace, flange_pose, identify, skeleton_mm
from ..mapping import JointLimits
from ..messages import explain
from ..motion_log import Motion, MotionLog
from ..replay import Played, ReplayError, fastest_tool_mm_s, play, why_not
from ..session import TeleopSession
from .arms import NAMES, Arms, session_live
from .paths import Path as Path_
from .paths import back_and_forth, swinging
from .setup import Bench, joints_of
from .talk import Status, Talk, Verdict

BEFORE = (
    "A second person has the emergency stop of the FR5 in their hand, watches only the FR5, and "
    "has tested it today",
    "Nobody is within reach of the FR5, and nobody can walk in",
    "The FR5 can turn as far as this test asks, without touching the table, its cables or itself",
    "On the FR5's pendant, its speed limit, joint limits and collision detection are on",
)
HOLD = "I hold the UR3 with one hand. It becomes loose as soon as this starts"
SMALLEST_TURN = 5.0
"""Less than this in degrees is too little to judge a movement."""
STRAY_DEG = 0.1
SLOW_S, REMAINING_DEG = 0.1, 0.5
QUEUED = 3
STILL_DEG_S = 0.3
"""Slower than this counts as standing still."""
REACHED = 0.85
"""A test counts for a speed only if at least this share of it was really reached."""
FAST_SHARE = 0.9
"""A stop from less than this share of the top speed says little, so it does not count."""
EVEN_S = 0.4
"""At least so long, a swing must keep its top speed. Nobody could release the pedal in time."""
FAST_WINDOW_S = 0.05
"""The speed of a joint is measured over at least this time."""
MOVED_DEG = 0.3
"""If the FR5 stands so far from where it stood, somebody has moved it in the meantime."""
REACHED_S = 0.4
"""The mean over this time at the end of a rest is where the FR5 stopped."""


def ask_first(
    b: Bench, talk: Talk, title: str, text: str, ur3: bool = False, more: tuple[str, ...] = ()
) -> None:
    """Every test with motion begins with this. `ur3`: hand-guiding will be switched on. `more`:
    points for the checklist that only this test has."""
    if not b.motion:
        raise ConfigError("this test moves the FR5, and motion is not enabled")
    note = "This is practice: only the arm on the screen moves. " if b.panel else ""
    talk.choose(
        title,
        note + text,
        {"go": "I checked all of this. Start"},
        checks=(*BEFORE, *more, *((HOLD,) if ur3 else ())),
    )
    b.still_allowed()


def fr5_now(b: Bench) -> tuple[Array, str]:
    """Where the FR5 stands, and which generation it is."""
    with Arms(b.config, ("fr5",)) as arms:
        assert arms.follower
        return arms.q_deg("fr5"), identify(arms.follower.flange_mm)


def height_of_the_tip(config: Config, q_deg: Array, generation: str) -> tuple[str, ...]:
    """A wrong length of the tool can only be noticed with a ruler, and only before it matters."""
    box = Workspace.from_config(config.workspace, generation)
    if not box:
        return ()
    what = "flange" if config.workspace.no_tool else "tip of the tool"
    now = float(box.tool_point(q_deg)[2])
    room = ""
    if (lowest := config.workspace.min_tool_height_mm) is not None:
        room = (
            f". The program lets it go {max(0.0, now - lowest):.0f} mm lower than that, and I "
            "measured that this is still above the table"
        )
    return (
        f"I measured it: the {what} is about {now:.0f} mm above the base of the FR5 now{room}. If "
        "not, the length of the tool or its lowest height in the settings is wrong",
    )


def still_there(b: Bench, start: Array) -> None:
    """The way was checked from where the FR5 stood before the checklist. Somebody may have moved it
    with its pendant since then, and it would first go back with every joint."""
    now, _ = fr5_now(b)
    off = np.abs(now - start)
    if off.max() > MOVED_DEG:
        raise ConfigError(
            f"J{int(off.argmax()) + 1} of the FR5 was moved by {off.max():.1f} degrees after this "
            "test had looked where it stands. Start the test again"
        )


def possible(config: Config, episode: Episode) -> None:
    kind = "mock" if drivers.is_mock(config.follower.driver) else "fr5"
    if problems := why_not(config, Recording(Path(), kind, [episode]), episode, 1.0):
        raise ReplayError("\n".join(["The FR5 cannot do this from where it stands:", *problems]))


def way_of_the_hand(episode: Episode, generation: str) -> str:
    """How low and how far aside the flange gets, for the checklist."""
    q = episode.action[:: max(1, len(episode.action) // 200), :6]
    points = np.array([flange_pose(x, generation)[:3, 3] for x in q])
    down = max(0.0, float(points[0, 2] - points[:, 2].min()))
    aside = float(np.linalg.norm(points[:, :2] - points[0, :2], axis=1).max())
    return (
        f"The flange gets {down:.0f} mm lower and {aside:.0f} mm to the side of where it is now. "
    )


def slower(config: Config, speed: float) -> Config:
    """`speed` in deg/s, but never more than the limit in the settings."""
    speed = min(speed, config.motion.max_speed_deg_s)
    return replace(config, motion=replace(config.motion, max_speed_deg_s=speed))


def noted(b: Bench, s: np.void) -> None:
    """From now on, a test that ends badly has failed. Before, it was only not done."""
    b.moved |= bool(s["command_valid"])


def covered(config: Config, m: Motion | None, joints: list[int]) -> dict[int, float]:
    """For which joints and speeds, in deg/s, this counts as tested. Often the hand moves more
    slowly than it may. Or the tool gets to its own limit first: then a joint counts as tested to
    the full only if it was the one that moved the tool so fast."""
    if m is None:
        return {}
    limit, tool = config.motion.max_speed_deg_s, config.motion.max_tool_speed_mm_s
    found = {}
    for i in joints:
        if m.moved_deg[i] < 0.9 * SMALLEST_TURN:
            continue
        share = max(m.fastest_deg_s[i] / limit, m.tool_by_joint_mm_s[i] / (TOOL_SPEED_AIM * tool))
        found[i + 1] = limit * min(1.0, share / REACHED)
    return found


def say_covered(talk: Talk, found: dict[int, float], joints: list[int]) -> None:
    text = ", ".join(f"J{j} up to {speed:.3g} deg/s" for j, speed in found.items())
    if still := [f"J{i + 1}" for i in joints if i + 1 not in found]:
        text = f"{text or 'nothing'}. {', '.join(still)} turned less than {SMALLEST_TURN:g} deg"
    talk.result("Counts for", "ok" if found else "skip", text)


def judge_motion(talk: Talk, config: Config, m: Motion | None, joints: list[int]) -> None:
    """The same limits as in docs/FIRST_MOTION.md. They are cautious guesses."""
    if m is None:
        return talk.result("Motion", "skip", "the FR5 was never in motion")
    far = float(m.moved_deg[joints].max())
    talk.result(
        "Motion", "ok" if far >= 0.9 * SMALLEST_TURN else "skip",
        f"turned by {far:.1f} deg. At least {SMALLEST_TURN:g} are needed to judge it",
    )  # fmt: skip
    limit = config.motion.max_speed_deg_s
    fastest = float(m.fastest_deg_s.max())
    talk.result(
        "Speed", "ok" if fastest <= limit * 1.02 else "fail",
        f"fastest command {fastest:.1f} deg/s, allowed {limit:g}",
    )  # fmt: skip
    others = [i for i in range(6) if i not in joints]
    if others:
        stray = float(m.moved_deg[others].max())
        status: Status = "ok" if stray <= STRAY_DEG else "fail"
        talk.result("Other joints", status, f"moved by at most {stray:.2f} deg")
    if m.lag_s is None or m.lag_error_deg is None:
        talk.result("Delay", "skip", "too little motion to measure it")
    else:
        status = "ok" if m.lag_s <= SLOW_S else "fail"
        talk.result("Delay", status, f"the FR5 follows its command after {m.lag_s * 1000:.0f} ms")
        status = "ok" if m.lag_error_deg <= REMAINING_DEG else "fail"
        text = f"{m.lag_error_deg:.2f} deg away from its command, without the delay"
        talk.result("Precision", status, text)
    late = "none" if not m.late else f"{m.late}. Close other programs on this computer"
    talk.result("Late cycles", "ok" if m.late <= QUEUED else "warn", late)
    waiting: Status = "ok" if m.waiting < QUEUED else "fail"
    talk.result("Commands waiting in the FR5", waiting, f"at most {m.waiting}")
    return None


# --- following the UR3 ---------------------------------------------------------------------------


def follow(b: Bench, talk: Talk) -> Verdict:
    """The FR5 copies the UR3, with one joint at first."""
    joint = int(b.params.get("joint", 6))
    joints = joints_of(joint)
    config = slower(b.config, float(b.params.get("speed", 5)))
    config = replace(config, motion=replace(config.motion, joints=joints))
    what = "all joints" if joint == 0 else f"only joint {joint}"
    ask_first(
        b, talk, f"The FR5 will copy the UR3, {what}",
        f"At most {config.motion.max_speed_deg_s:g} degrees a second. The UR3 becomes loose at "
        "once, so hold it. If the arms differ a little, the FR5 closes that difference by itself.",
        ur3=True,
    )  # fmt: skip
    with TeleopSession(config, enable_motion=True) as session:
        log = MotionLog(config, session.control.details.get("generation", ""))
        talk.now(
            "Hold the pedal and move the UR3 slowly",
            "Watch the FR5: it must turn the same way. Release the pedal at the first surprise. "
            "Then try it again: release the pedal while the arm turns."
            + b.how("", ' In practice, "Move by itself" at the bottom moves the UR3 for you.'),
            {"end": "Finish"},
        )

        def look() -> None:
            if problem := session.problem():
                raise DriverError(problem)
            if (s := session.control.snapshot()) is not None:
                log.add(s)
                noted(b, s)
                talk.live(**session_live(config, s, session.gripper.state))
                if State(int(s["state"])) is State.FAULT and not s["hold"]:
                    why = session_live(config, s, 0.0)["why"]
                    talk.result("Fault", "fail", why)
                    raise DriverError(f"The FR5 does not follow after a fault. {why}")

        talk.wait(look, every_s=0.004)
    m, which = log.numbers(), [j - 1 for j in joints]
    judge_motion(talk, config, m, which)
    if m is None:
        return talk.verdict("The FR5 never followed.")
    found = covered(config, m, which)
    say_covered(talk, found, which)
    same = talk.choose(
        "Did the FR5 turn the same way as the UR3?", "And without shaking or noise?",
        {"yes": "Yes", "no": "No, something was wrong"},
    )  # fmt: skip
    if same == "yes":
        talk.result("What you saw", "ok", "the same way, without shaking or noise")
    else:
        talk.result("What you saw", "fail", "something was wrong. Do not go on before it is clear")
    return talk.verdict(tested=found)


# --- every way to stop ---------------------------------------------------------------------------

HOLD_NOW = (
    "I hold the UR3 now. It becomes loose as soon as I go on, and I let go only when I feel that "
    "it is stiff again"
)
UR3_LOST = {Reason.LEADER_STALE, Reason.LEADER_FAULT, Reason.SHUTDOWN}
"""The program also ends by itself when hand-guiding is lost, which may be noticed first."""
FR5_LOST = {Reason.FOLLOWER_STALE, Reason.FOLLOWER_ERROR}
FR5_STOPPED = {Reason.FOLLOWER_FAULT, Reason.FOLLOWER_NOT_READY} | FR5_LOST
WAYS: tuple[tuple[str, str, str, set[Reason], str], ...] = (
    ("Pedal", "Release the pedal", "It must slow down within a moment.", {Reason.RELEASED}, ""),
    (
        "End of the program", "", "", set(), "",
    ),
    (
        "Emergency stop", "Press the emergency stop of the FR5",
        "The FR5 must stop at once. Keep the pedal pressed and keep turning the UR3.", FR5_STOPPED,
        "Release the emergency stop, and clear it on the FR5's pendant",
    ),
    (
        "UR3 cable", "Pull out the network cable of the UR3",
        "Hold the UR3. The FR5 must slow down, and the UR3 locks itself. Keep the pedal pressed.",
        UR3_LOST, "Plug the UR3's cable in again, and unlock the protective stop on its pendant",
    ),
    (
        "FR5 cable", "Pull out the network cable of the FR5",
        "The FR5 must stand still within a moment. Keep the pedal pressed and keep turning.",
        FR5_LOST, "Plug the cable of the FR5 in again, and clear what its pendant shows",
    ),
)  # fmt: skip
"""Name of the result, what to do, what must happen, what the program should notice, and how to
clear it."""
DOUBTFUL = {"Emergency stop": FR5_STOPPED, "UR3 cable": UR3_LOST - {Reason.LEADER_STALE}}
"""What the program may notice instead. The FR5 stops as well, but it can have another cause. An
emergency stop is certain only if the FR5 itself says so."""
SAYS_SO_S = 1.0
"""So long the FR5 may need for that, after it has stopped."""


def every_stop(b: Bench, talk: Talk) -> Verdict:
    """The FR5 follows joint 6 of the UR3, and is stopped in every way that there is."""
    config = slower(b.config, float(b.params.get("speed", 5)))
    config = replace(config, motion=replace(config.motion, joints=(6,)))
    ask_first(
        b, talk, "The FR5 will copy joint 6 of the UR3, and you will stop it in five ways",
        f"At most {config.motion.max_speed_deg_s:g} degrees a second. Before each of them, line up "
        "joint 6 of both arms. The UR3 becomes loose every time, so hold it.", ur3=True,
    )  # fmt: skip
    speeds: list[float] = []
    for name, do, text, wanted, clear in WAYS:
        while not (done := _stop_once(b, talk, config, name, do, text, wanted, speeds)):
            clear_ = b.how("Clear what stopped the robots, on their pendants",
                           "Set the arms at the bottom back to normal")  # fmt: skip
            _wait_until_both_run(b, talk, clear_)
        if clear and done != "skip":
            button, arm = ("Pull cable", name[:3]) if "cable" in name else ("Emergency stop", "FR5")
            again = f'Press "{button}" beside {arm} at the bottom again'
            _wait_until_both_run(b, talk, b.how(clear, again))
        if talk.results[-1]["status"] == "fail":
            break
    if len(speeds) < len(WAYS) or any(r["status"] != "ok" for r in talk.results):
        return talk.verdict(tested={})
    # A stop from a slow movement says nothing about one from a fast one. The slowest one counts.
    limit = config.motion.max_speed_deg_s
    speed = limit * min(1.0, min(speeds) / limit / REACHED)
    enough: Status = "ok" if speed >= limit else "warn"
    more = "" if enough == "ok" else f", not {limit:g}. Turn it faster in every way to stop"
    talk.result("Counts for", enough, f"J6 up to {speed:.3g} deg/s{more}")
    return talk.verdict(tested={6: speed})


def _turning_speed(rows: list[np.void]) -> float:
    """The highest speed of joint 6 of the FR5 in these snapshots, in deg/s."""
    seen = [
        (float(s["follower_t"]), float(s["follower_deg"][5]))
        for s in rows if State(int(s["state"])) is State.FOLLOWING
    ]  # fmt: skip
    speeds = [
        abs(b - a) / (t1 - t0)
        for i, (t0, a) in enumerate(seen)
        for t1, b in seen[i + 1 :]
        if t1 - t0 >= FAST_WINDOW_S
    ]
    return max(speeds, default=0.0)


def _stop_once(
    b: Bench, talk: Talk, config: Config, name: str, do: str, text: str, wanted: set[Reason],
    speeds: list[float],
) -> str:  # fmt: skip
    """ "" if it has to be repeated, because something else stopped it. Adds to `speeds` how fast
    joint 6 turned when it was stopped."""
    fast = REACHED * config.motion.max_speed_deg_s
    with Arms(b.config) as arms:  # the picture must show how they stand now, not before
        talk.choose(
            f"Next: {name[0].lower() + name[1:] if name[:3] not in ('UR3', 'FR5') else name}",
            "Line up joint 6 of both arms. The UR3 becomes loose when you go on."
            + b.how("", ' In practice, press "Same pose as FR5" at the bottom.'),
            {"go": "I hold the UR3. Go on"}, checks=(HOLD_NOW,),
            meanwhile=lambda: talk.live(**arms.live()),
        )  # fmt: skip
    b.still_allowed()
    last: list[np.void] = []

    def fresh(session: TeleopSession) -> np.void | None:
        s = session.control.snapshot()
        if s is not None:
            last[:] = [*last[-40:], s]
            noted(b, s)
            talk.live(**session_live(config, s, session.gripper.state))
        return s

    def turning(session: TeleopSession) -> bool | None:
        if problem := session.problem():
            raise DriverError(problem)
        s = fresh(session)
        if s is None or State(int(s["state"])) is not State.FOLLOWING or len(last) < 20:
            return None
        return True if _turning_speed(last) >= fast else None

    def ended(session: TeleopSession) -> Reason | None:
        s = fresh(session)
        # The control process ends by itself when the UR3 is lost. Its last words count.
        if s is None or session.problem() or State(int(s["state"])) is not State.FOLLOWING:
            return Reason(int(last[-1]["reason"]))
        return None

    skip = {"skip": "Skip this one"}
    certain = False
    """The FR5 itself says that its emergency stop was pressed."""
    with TeleopSession(config, enable_motion=True) as session:
        tip = b.how("", ' In practice, "Keep it held" and "Move by itself" leave a hand free.')
        talk.now(
            "Hold the pedal and turn joint 6 of the UR3",
            f"Turn it evenly, so that the FR5 reaches {fast:.3g} degrees a second. It is never "
            f"faster than {config.motion.max_speed_deg_s:g}. Keep turning it.{tip}",
            skip,
        )
        if talk.wait(lambda: turning(session), every_s=0.004) == "skip":
            talk.result(name, "skip", "not tested")
            return "skip"
        if do:
            talk.now(
                f"{do}, while joint 6 turns",
                text + b.how("", " In practice, the buttons for this are at the bottom."),
                {"nothing": "I did it, and the FR5 went on", **skip},
            )  # fmt: skip
            answer = talk.wait(lambda: ended(session), every_s=0.004)
            speed = _turning_speed(last)  # now, because the last moments do not stay for long
            until = time.monotonic() + SAYS_SO_S * (name == "Emergency stop" and answer in wanted)
            while not certain and time.monotonic() < until:
                s = fresh(session)
                certain = s is not None and bool(s["emergency_stop"])
                time.sleep(0.01)
        else:  # the program ends in the middle of the movement, as if you had pressed Stop
            answer, speed = None, _turning_speed(last)
    if answer == "skip":
        talk.result(name, "skip", "not tested")
        return "skip"
    if answer == "nothing":
        talk.result(name, "fail", "the FR5 went on. Do not let it move again before this is clear")
        return "done"
    if do and answer not in wanted:
        why = explain(answer, last[-1]["target_deg"], last[-1]["follower_deg"],  # type: ignore[arg-type]
                      JointLimits.from_config(config.limits), 3.0)  # fmt: skip
        talk.say(f"{name}: something else stopped it. {why} Try again.")
        return ""
    noticed = answer.name.lower().replace("_", " ") if do else ""  # type: ignore[union-attr]
    text, other = "", {}
    if not do:
        text = "The program ended by itself while the pedal was held, as the Stop button does, or "
        text += "closing this page."
    elif answer in DOUBTFUL.get(name, ()) and not certain:
        text = (
            f'The program noticed "{noticed}", which can also have another cause. Did you really '
        )
        text += f"do this: {do[0].lower() + do[1:]}?"
        other = {"other": "I did something else"}
    still = talk.choose(
        "Does the FR5 stand still now, and did it stop within a moment?", text,
        {"yes": "Yes, at once", "no": "No, it went on", **other},
    )  # fmt: skip
    if still == "other":
        talk.say(f"{name}: something else stopped it. Try again.")
        return ""
    if still == "yes":
        text = f"noticed as {'emergency stop' if certain else noticed}. " if do else ""
        talk.result(name, "ok", f"{text}The FR5 stood still at once, from {speed:.1f} deg/s")
        speeds.append(speed)
    else:
        talk.result(name, "fail", "it went on. Do not let it move again before this is clear")
    return "done"


def _wait_until_both_run(b: Bench, talk: Talk, clear: str) -> None:
    def running() -> bool | None:
        try:
            with Arms(b.config) as arms:
                time.sleep(0.3)
                now = arms.read()
                talk.live(**arms.live(now))
                open_ = [
                    f"The {NAMES[arm]} {x['problem']}." for arm, x in now.items() if x["problem"]
                ]
                if not open_ and not now["fr5"]["ready"]:
                    open_ = ["The FR5 is not enabled. Enable it on its pendant."]
        except DriverError as e:
            open_ = [f"{e}."]
            time.sleep(0.5)
        ask(" ".join(open_))
        return None if open_ else True

    asked = None

    def ask(open_: str) -> None:
        nonlocal asked
        if open_ != asked:  # a new text only when something has changed
            asked = open_
            talk.now(clear, f"The program goes on as soon as both arms are running again. {open_}")

    ask("")
    talk.wait(running, every_s=0.2)


# --- movements made by the program ---------------------------------------------------------------


def played(b: Bench, talk: Talk, config: Config, episode: Episode, **more) -> Played:
    result = play(
        config, episode, 1.0, b.motion, talk.stopped, talk.say,
        lambda s, gripper: _show(b, talk, config, s, gripper, episode.duration_s, **more), 0.004,
        move_gripper=False,
    )  # fmt: skip
    if result.problem:
        raise DriverError(result.problem)
    return result


def _show(b: Bench, talk: Talk, config: Config, s: np.void, gripper: float, length: float,
          see: Callable[[np.void], None] | None = None) -> None:  # fmt: skip
    noted(b, s)
    talk.live(
        **session_live(config, s, gripper, "recording"), progress=s["progress_s"], length=length
    )
    if see:
        see(s)


def one_joint(b: Bench, talk: Talk) -> Verdict:
    """One joint swings a little by itself. It shows how exactly the FR5 does what it is told."""
    joint, angle = int(b.params.get("joint", 6)), float(b.params.get("angle", 10))
    if abs(angle) < SMALLEST_TURN:
        raise ConfigError(f"turn it by at least {SMALLEST_TURN:g} degrees, one way or the other")
    config = slower(b.config, float(b.params.get("speed", 5)))
    start, generation = fr5_now(b)
    speed, accel = config.motion.max_speed_deg_s, config.motion.max_accel_deg_s2
    away = angle * np.eye(6)[joint - 1]
    path = back_and_forth(start, away, 0.9 * speed, accel, int(b.params.get("times", 2)))
    possible(config, path.episode)
    ask_first(
        b, talk, f"Joint {joint} of the FR5 will turn by {angle:+g} degrees and back",
        way_of_the_hand(path.episode, generation)
        + f"At most {speed:g} degrees a second, for {path.episode.duration_s:.0f} seconds. It "
        "moves only while you hold the pedal.",
        more=height_of_the_tip(config, start, generation),
    )  # fmt: skip
    still_there(b, start)
    config = replace(config, motion=replace(config.motion, joints=(joint,)))  # the others hold
    talk.now(
        f"Hold the pedal: joint {joint} turns by {angle:+g} degrees and back",
        "Release the pedal at the first surprise. The movement goes on with the next press.",
    )
    log = MotionLog(config, generation)
    result = played(b, talk, config, path.episode, see=log.add)
    if result.finished:
        talk.result("Movement", "ok", "finished")
    else:
        talk.result("Movement", "skip", "stopped before the end")
    m = log.numbers()
    judge_motion(talk, config, m, [joint - 1])
    if m is None:
        return talk.verdict("Nothing moved.")
    found = covered(config, m, [joint - 1])
    say_covered(talk, found, [joint - 1])
    talk.live(**{"fr5": result.measured_deg[-1]} if len(result.measured_deg) else {})
    answer = talk.choose(
        f"Was it joint {joint}, and which way did it turn?",
        b.how("Its pendant should have shown", "It should have turned by")
        + f" {angle:+g} degrees first.",
        {"yes": f"Yes, joint {joint} by {angle:+g} first", "no": "No"},
    )
    text = "the right joint in the right direction" if answer == "yes" else "wrong. Do not go on"
    talk.result("Joint and direction", "ok" if answer == "yes" else "fail", text)
    curve = _curve(result, path.episode, joint - 1)
    return talk.verdict(curve=curve, tested=found)


def _curve(result: Played, episode: Episode, joint: int) -> dict:
    wanted = np.interp(
        result.progress_s, np.arange(len(episode.action)) / episode.fps, episode.action[:, joint]
    )
    keep = slice(None, None, max(1, len(wanted) // 600))
    return {
        "t": result.progress_s[keep], "command": wanted[keep],
        "measured": result.measured_deg[keep, joint], "joint": joint + 1,
    }  # fmt: skip


# --- how far it goes after the pedal is released -------------------------------------------------


def stopping(b: Bench, talk: Talk) -> Verdict:
    joint, angle = int(b.params.get("joint", 6)), float(b.params.get("angle", 20))
    config = slower(b.config, float(b.params.get("speed", 5)))
    wanted = int(b.params.get("times", 3))
    start, generation = fr5_now(b)
    m = config.motion
    path, top = _swing(config, start, joint, angle)
    possible(config, path.episode)
    ask_first(
        b, talk, f"Joint {joint} will swing by {angle:+g} degrees, again and again",
        way_of_the_hand(path.episode, generation)
        + f"At {top:.3g} degrees a second. You release the pedal {wanted} times "
        "while it turns. The program measures how far the FR5 still goes.",
    )  # fmt: skip
    still_there(b, start)
    config = replace(config, motion=replace(config.motion, joints=(joint,)))  # the others hold
    stops_: list[Stop] = []
    watch = StopWatch(joint - 1, generation, FAST_SHARE * top, stops_.append)

    def ask() -> None:
        text = f"{len(stops_)} of {wanted} stops measured."
        if watch.slow:
            text += (
                f" You released it at {watch.slow[-1]:.1f} deg/s, which is too slow to count. "
                "Release it in the middle of a swing."
            )
        talk.now("Hold the pedal, and release it while the joint turns fast", text)

    ask()
    seen = 0

    def see(s: np.void) -> None:
        nonlocal seen
        watch.add(s)
        if len(stops_) + len(watch.slow) != seen:
            seen = len(stops_) + len(watch.slow)
            ask()

    config_, stop = config, lambda: talk.stopped() or len(stops_) >= wanted
    result = play(
        config_, path.episode, 1.0, b.motion, stop, talk.say,
        lambda s, g: _show(b, talk, config_, s, g, path.episode.duration_s, see), 0.002,
        move_gripper=False,
    )  # fmt: skip
    if result.problem:
        raise DriverError(result.problem)
    if not stops_:
        talk.result("Stops", "skip", "none was measured")
        return talk.verdict()
    for i, x in enumerate(stops_, 1):
        talk.result(
            f"Stop {i}", "ok",
            f"from {x.speed:.1f} deg/s: at rest after {x.seconds * 1000:.0f} ms and {x.deg:.2f} "
            f"deg. The flange went {x.mm:.1f} mm",
        )  # fmt: skip
    # Slowing down at the limit, then what the FR5 itself still has.
    expected = max(x.speed for x in stops_) / m.max_accel_deg_s2 + 0.35
    slowest = max(x.seconds for x in stops_)
    talk.result(
        "Slowest stop", "ok" if slowest <= expected else "fail",
        f"{slowest * 1000:.0f} ms. Expected at most {expected * 1000:.0f} ms at this speed",
    )  # fmt: skip
    # Not the whole limit if the tool was at its own limit before. Near the base, this joint may
    # turn faster than here, and the way to a standstill is longer then.
    counts = m.max_speed_deg_s * min(1.0, top / m.max_speed_deg_s / REACHED)
    text = f"J{joint} up to {counts:.3g} deg/s"
    if counts < m.max_speed_deg_s:
        near = 0.9 * m.max_tool_speed_mm_s / np.radians(REACHED * m.max_speed_deg_s)
        text += (
            f", because the tool was at its own limit then. For {m.max_speed_deg_s:g} deg/s, bend "
            f"the arm until the tool is within {near:.0f} mm of the axis of J{joint}, and repeat"
        )
    talk.result("Counts for", "ok", text)
    result_ = talk.verdict(stops=[vars(x) for x in stops_], tested={joint: counts})
    if result_.status != "fail" and len(stops_) < wanted:
        return Verdict("skip", f"Only {len(stops_)} of {wanted} stops measured.", result_.data)
    return result_


def _swing(config: Config, start: Array, joint: int, angle: float) -> tuple[Path_, float]:
    """The swing, and the speed that it really reaches. That is the limit of the joint, or less if
    the tool gets to its own limit before."""
    m, away = config.motion, angle * np.eye(6)[joint - 1]
    accel = 0.6 * m.max_accel_deg_s2

    def needs(speed: float) -> float:
        return speed**2 / accel + speed * EVEN_S

    top = 0.97 * m.max_speed_deg_s
    slow = swinging(start, away, min(1.0, abs(angle)), accel, 1)
    per_deg = fastest_tool_mm_s(config, slow.episode) / min(1.0, abs(angle))
    if per_deg:
        top = min(top, 0.9 * m.max_tool_speed_mm_s / per_deg)
    if abs(angle) < needs(top):
        raise ConfigError(
            f"a swing of {abs(angle):g} degrees is too short to reach {top:.3g} deg/s. Swing by at "
            f"least {np.ceil(needs(top)):g} degrees, or choose a lower speed"
        )
    return swinging(start, away, top, accel, 50), top


class Stop:
    def __init__(self, speed: float, seconds: float, deg: float, mm: float) -> None:
        self.speed, self.seconds, self.deg, self.mm = speed, seconds, deg, mm


class StopWatch:
    """Finds releases of the pedal in the snapshots, and measures until the FR5 stands still."""

    def __init__(
        self, joint: int, generation: str, fast_deg_s: float, found: Callable[[Stop], None]
    ) -> None:
        self._joint, self._generation, self._found = joint, generation, found
        self._fast_deg_s = fast_deg_s
        self.slow: list[float] = []
        """The speeds of releases that did not count."""
        self._last: np.void | None = None
        self._recent: list[tuple[float, Array]] = []
        self._began: tuple[float, float, Array] | None = None

    def add(self, s: np.void) -> None:
        last, self._last = self._last, s
        if last is None or s["follower_t"] == last["follower_t"]:
            return
        t, q = float(s["t"]), s["follower_deg"].copy()
        self._recent = [x for x in self._recent if t - x[0] < 0.08] + [(t, q)]
        if last["hold"] and not s["hold"]:
            speed = self._speed()
            fast = speed >= self._fast_deg_s
            self._began = (t, speed, q) if fast else None
            if not fast:
                self.slow.append(speed)
        elif s["hold"]:
            self._began = None
        if self._began is None:
            return
        began, speed, from_ = self._began
        if t - began > 0.1 and self._speed() < STILL_DEG_S:
            at_rest = self._recent[0][0]  # it was already still when this short time began
            hand = [flange_pose(x, self._generation)[:3, 3] for x in (from_, q)]
            deg = abs(float((q - from_)[self._joint]))
            mm = float(np.linalg.norm(hand[1] - hand[0]))
            self._found(Stop(speed, max(0.0, at_rest - began), deg, mm))
            self._began = None

    def _speed(self) -> float:
        (t0, a), (t1, b) = self._recent[0], self._recent[-1]
        return abs(float((b - a)[self._joint])) / (t1 - t0) if t1 > t0 else 0.0


# --- repeatability -------------------------------------------------------------------------------


def repeatability(b: Bench, talk: Talk) -> Verdict:
    """The same two poses many times. How far apart are the places where the FR5 stops?"""
    times, angle = int(b.params.get("times", 30)), float(b.params.get("angle", 10))
    config = slower(b.config, float(b.params.get("speed", 5)))
    start, generation = fr5_now(b)
    m = config.motion
    away = safest_way(config, start, angle, int(b.params.get("joint", 0)), generation)
    path = back_and_forth(start, away, 0.9 * m.max_speed_deg_s, m.max_accel_deg_s2, times, 1.2)
    possible(config, path.episode)
    turns = "  ".join(f"J{i + 1} {x:+g}" for i, x in enumerate(away) if x)
    ask_first(
        b, talk, f"The FR5 will go to a second pose and back, {times} times",
        way_of_the_hand(path.episode, generation)
        + f"At most {m.max_speed_deg_s:g} degrees a second. "
        f"From where it stands now, it turns by these degrees: {turns}. That takes "
        f"{path.episode.duration_s / 60:.1f} minutes, while you hold the pedal. You may release it "
        "in between.",
    )  # fmt: skip
    still_there(b, start)
    talk.now(
        "Hold the pedal until it is finished",
        "You can rest: release the pedal, and press it again to go on.",
    )
    shown = 0

    def see(s: np.void) -> None:
        nonlocal shown
        done = sum(s["progress_s"] >= end for name, _, end in path.rests if name == "B")
        if done != shown:
            shown = done
            talk.result("Rounds", "ok" if done >= times else "skip", f"{done} of {times}")

    result = played(b, talk, config, path.episode, see=see)
    poses = arrivals(result, path.rests)
    return _judge_repeats(talk, poses, generation, times)


def safest_way(config: Config, start: Array, angle: float, joint: int, generation: str) -> Array:
    """Which way each joint should turn: inside its limits, and with the arm as high as possible,
    away from the table."""
    limits = JointLimits.from_config(config.limits)
    middle = (limits.low + limits.high) / 2
    best, highest = np.where(start > middle, -1.0, 1.0), -np.inf
    for signs in itertools.product((1.0, -1.0), repeat=3):  # J2 to J4 lift the arm
        way = np.where(start > middle, -1.0, 1.0)
        way[1:4] = signs
        turn = way * angle * (np.eye(6)[joint - 1] if joint else 1)
        if limits.outside(start + turn).any():
            continue
        lowest = min(
            skeleton_mm(start + share * turn, generation)[4:, 2].min()
            for share in np.linspace(0, 1, 6)
        )
        if lowest > highest + 1e-6:
            best, highest = way, lowest
    return best * angle * (np.eye(6)[joint - 1] if joint else 1)


def arrivals(result: Played, rests: list[tuple[str, float, float]]) -> dict[str, Array]:
    """Where the FR5 stopped each time, for both poses. One row for each arrival, in degrees."""
    found: dict[str, list[Array]] = {"A": [], "B": []}
    for i, (name, _, end) in enumerate(rests):
        # At the very end, the program waits until the FR5 has arrived, so take the last values.
        inside = (result.progress_s > end - REACHED_S) & (result.progress_s <= end + 1e-9)
        if i and inside.any():  # the first rest is only where it stood
            found[name].append(result.measured_deg[inside].mean(axis=0))
    return {name: np.array(rows) for name, rows in found.items()}


def pose_repeatability(points_mm: Array) -> float:
    """RP of ISO 9283: the radius of the ball that nearly all arrivals lie in, in mm."""
    away = np.linalg.norm(points_mm - points_mm.mean(axis=0), axis=1)
    return float(away.mean() + 3 * away.std(ddof=1))


def _judge_repeats(talk: Talk, poses: dict[str, Array], generation: str, times: int) -> Verdict:
    data = {}
    for name, rows in poses.items():
        if len(rows) < 3:
            talk.result(f"Pose {name}", "skip", f"only {len(rows)} arrivals. At least 3 are needed")
            continue
        points = np.array([flange_pose(q, generation)[:3, 3] for q in rows])
        rp = pose_repeatability(points)
        off = rows - rows.mean(axis=0)
        worst = int(np.ptp(rows, axis=0).argmax())
        # FAIRINO names 0.02 mm. This is measured with the FR5's own sensors at low speed.
        status: Status = "ok" if rp <= 0.1 else "warn" if rp <= 0.5 else "fail"
        talk.result(
            f"Pose {name}", status,
            f"repeatability {rp:.3f} mm over {len(rows)} arrivals. Largest spread "
            f"{np.ptp(rows[:, worst]):.3f} deg, at J{worst + 1}",
        )  # fmt: skip
        third = max(1, len(rows) // 3)
        drift = float(np.linalg.norm(points[-third:].mean(axis=0) - points[:third].mean(axis=0)))
        status = "ok" if drift <= max(0.05, rp) else "warn"
        talk.result(
            f"Pose {name} drift", status, f"{drift:.3f} mm from the first to the last third"
        )
        data[name] = {"off_deg": off, "off_mm": points - points.mean(axis=0), "rp_mm": rp}
    done = min(len(rows) for rows in poses.values())
    talk.result("Rounds", "ok" if done >= times else "warn", f"{done} of {times}")
    return talk.verdict("" if done >= 3 else "Too few rounds to say anything.", poses=data)


# --- gripper -------------------------------------------------------------------------------------


def gripper(b: Bench, talk: Talk) -> Verdict:
    """Close and open it a few times, and compare with what it reports."""
    if b.panel is None and drivers.is_mock(b.config.gripper.driver):
        talk.result("Gripper", "skip", "only a stand-in in your settings")
        return talk.verdict("No gripper is set up yet.")
    times = int(b.params.get("times", 5))
    if not b.motion:
        raise ConfigError("this test moves the gripper, and motion is not enabled")
    talk.choose(
        f"The gripper will close and open {times} times",
        "The FR5 itself stands still. Put something soft between the fingers, or nothing.",
        {"go": "I checked all of this. Start"},
        checks=("No hand is near the gripper", "The emergency stop is within reach"),
    )
    b.still_allowed()
    device = drivers.make_gripper(b.config, enable_motion=True)
    took: dict[float, list[float]] = {0.0: [], 1.0: []}
    ended: dict[float, list[float]] = {0.0: [], 1.0: []}
    try:
        device.connect()
        sensor = device.opening() is not None
        for i in range(times):
            for goal, word in ((0.0, "Closing"), (1.0, "Opening")):
                talk.now(f"{word}, round {i + 1} of {times}", "Watch the fingers.")
                began = time.monotonic()
                device.command(goal)
                values: list[tuple[float, float]] = []

                def look(began: float = began, values: list = values) -> bool | None:
                    now = device.opening()
                    if now is None:
                        return True if time.monotonic() - began > 1.5 else None
                    values.append((time.monotonic() - began, now))
                    talk.live(gripper=now)
                    recent = [x for t, x in values if t > values[-1][0] - 0.3]
                    still = values[-1][0] > 0.5 and np.ptp(recent) < 0.005
                    return True if still or values[-1][0] > 5 else None

                talk.wait(look, every_s=0.01)
                if values:
                    ended[goal].append(values[-1][1])
                    at_end = [t for t, x in values if abs(x - values[-1][1]) > 0.02]
                    took[goal].append(max(at_end, default=0.0))
    finally:
        device.close()
    if sensor:
        for goal, word in ((0.0, "Closing"), (1.0, "Opening")):
            off = max(abs(x - goal) for x in ended[goal])
            text = f"{np.mean(took[goal]):.2f} s, and it reports {np.mean(ended[goal]):.2f}"
            text += f" (wanted {goal:g}), spread {np.ptp(ended[goal]):.3f}"
            talk.result(word, "ok" if off < 0.05 else "warn", text)
    else:
        talk.result("Sensor", "warn", "it reports no position, so a lost object stays unnoticed")
    seen = talk.choose(
        "Did it close and open every time, all the way?", "",
        {"yes": "Yes", "no": "No", "swapped": "It opened when it should close"},
    )  # fmt: skip
    text = {
        "yes": "it closed and opened every time",
        "no": "it did not always reach both ends",
        "swapped": "open and closed are swapped in its driver: 0 must be closed, 1 open",
    }[seen]
    talk.result("What you saw", "ok" if seen == "yes" else "fail", text)
    return talk.verdict()
