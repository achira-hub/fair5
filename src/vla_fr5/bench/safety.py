"""Safety tests without motion: does the program notice every stop and every lost connection?"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .. import drivers
from ..config import Config
from ..controller import Reason, State
from ..interfaces import Button, ButtonSample, DriverError
from ..pedal import read_pedal
from ..practice import with_screen_pedal
from ..session import TeleopSession
from .arms import Arms, session_live
from .motion import HOLD_NOW
from .setup import Bench, hardware
from .talk import Talk, Verdict

PRESSES = 3
FOLLOWED_DEG, FOLLOWED_S = 5.0, 2.0
MOVING_DEG_S, MOVING_S = 1.0, 0.2
"""The UR3 was moving when the pedal was released if it was faster than this, for this time."""
APART_DEG = 10.0
FEW = 3
"""Late cycles that mean nothing yet."""
SKIP = {"skip": "Skip this test"}
AGAIN = 'Press "Emergency stop" beside {} at the bottom again'
"""In practice, where a stop is a button on the page."""
NOTHING = {"nothing": "I did it, and nothing happened here"}
"""Without this button, a stop that the program does not notice could only be skipped."""
NOT_HELD = "not tested, because the pedal was not held down when its plug came out"
IGNORED = "it was not noticed. Do not let the FR5 move before this is clear"
JUST_NOW_S = 0.5
OTHER_STOP_S = 1.0
RADIO = (
    "a pedal without a cable can count as pressed for ever when its battery is empty. Use one with "
    "a cable"
)
STEADY_S, SILENT_S = 1.0, 1.0
"""The data must come steadily for so long, and then stay away for so long. A short gap is no
pulled cable."""


def stops(b: Bench, talk: Talk) -> Verdict:
    """Emergency stops, cables and the pedal, one after the other. The person causes each one."""
    hardware(b)
    _pedal(b, talk)
    _emergency_stop(
        b, talk, "fr5", "Press the emergency stop of the FR5",
        b.how("Release it again, and clear the stop on the FR5's pendant", AGAIN.format("FR5")),
    )  # fmt: skip
    _emergency_stop(
        b, talk, "ur3", "Press the emergency stop of the UR3",
        b.how(
            "Release it again. On the UR3's pendant, clear the stop, switch the arm on and release "
            "the brakes", AGAIN.format("UR3"),
        ),
    )  # fmt: skip
    if b.params.get("what") != "daily":
        _cable(b, talk, "ur3", "UR3")
        _cable(b, talk, "fr5", "FR5")
    if failed := [r["name"] for r in talk.results if r["status"] == "fail"]:
        return Verdict("fail", f"Not right: {', '.join(failed)}. Do not let the FR5 move.")
    if open_ := [r["name"] for r in talk.results if r["status"] != "ok"]:
        # A stop that nobody tried must never count as one that works.
        return Verdict("skip", f"Not complete. Still to test: {', '.join(open_)}.")
    if b.params.get("what") == "daily":  # it never replaces the whole test
        text = "Pedal and emergency stops work today."
        return Verdict("ok", text)
    return talk.verdict()


def _pedal(b: Bench, talk: Talk) -> None:
    if b.panel is None and drivers.is_mock(b.config.inputs.hold.driver):
        return talk.result("Pedal", "skip", "only a stand-in in your settings")
    pedal: Button = drivers.make_hold_button(b.config)
    limit = b.config.safety.hold_max_age_s
    slowest = 0.0

    def look() -> ButtonSample:
        """As the control loop reads it, with the time that it takes."""
        nonlocal slowest
        began = time.monotonic()
        sample = read_pedal(pedal)
        slowest = max(slowest, time.monotonic() - min(began, sample.t))
        return sample

    try:
        pedal.connect()
        down, count = look().pressed, 0
        if down:
            talk.result("Pedal", "fail", "it is pressed already. Does something lie on it?")
            return None
        talk.pressed()

        def ask() -> None:
            talk.now(
                f"Press and release the pedal {PRESSES} times",
                f"{count} of {PRESSES} seen. The FR5 can only move while it is pressed.",
                SKIP,
            )

        def pressed() -> bool | None:
            nonlocal down, count
            now = look().pressed
            if down and not now:
                count += 1
                ask()
            down = now
            talk.live(hold=now)
            return True if count >= PRESSES else None

        ask()
        if talk.wait(pressed) == "skip":
            return talk.result("Pedal", "skip", "not tested")
        if slowest > limit:
            return talk.result(
                "Pedal", "fail",
                f"its last sign of life was up to {slowest * 1000:.0f} ms old. After "
                f"{limit * 1000:.0f} ms it counts as released. See `Button` in interfaces.py",
            )  # fmt: skip
        if b.params.get("what") != "daily" and _by_radio(talk):
            return talk.result("Pedal", "fail", RADIO)
        talk.result(
            "Pedal", "ok",
            f"{PRESSES} presses and releases seen, never older than {slowest * 1000:.0f} ms",
        )  # fmt: skip
        match _pull_out(b, talk, pedal, limit):
            case "skip":
                return talk.result("Pedal unplugged", "skip", "not tested")
            case "nothing":
                return talk.result("Pedal unplugged", "fail", IGNORED)
            case "just before":
                # Some pedals seem released for a moment while their plug comes out. That is right,
                # but it looks the same as a foot that had left the pedal, and that proves nothing.
                foot = talk.choose(
                    "Was your foot still on the pedal when the plug came out?",
                    "The pedal seemed released just before it was gone.",
                    {"yes": "Yes, I held it down the whole time", "no": "No, or I am not sure"},
                )
                if foot == "no":
                    return talk.result("Pedal unplugged", "skip", NOT_HELD)
            case "released":
                return talk.result("Pedal unplugged", "skip", NOT_HELD)
        talk.live(hold=False)
        # The program cannot know when the plug came out. A driver that needs seconds to notice it
        # is as dangerous as one that never does.
        when = talk.choose(
            "The pedal is gone. Did the page notice it in the moment when you pulled?",
            "",
            {"once": "Yes, at once", "late": "No, only later"},
        )
        if when == "late":
            return talk.result("Pedal unplugged", "fail", "it was noticed too late")
        talk.result("Pedal unplugged", "ok", "noticed at once. The FR5 would stop")
    finally:
        pedal.close()
    _until(talk, "Plug the pedal in again", "", lambda: _connects(lambda: _pedal_again(b)))
    return None


def _by_radio(talk: Talk) -> bool:
    """The receiver of such a pedal stays plugged in when the pedal itself dies. The computer then
    keeps the last state for ever, and no test here would show it."""
    answer = talk.choose(
        "Does a cable go from the pedal all the way to this computer?",
        "A pedal without a cable can count as pressed for ever when its battery is empty.",
        {"cable": "Yes, a cable", "radio": "No, it works by radio"},
    )
    return answer == "radio"


def _pull_out(b: Bench, talk: Talk, pedal: Button, limit: float) -> str:
    """The button that was pressed, "gone", or "just before" and "released" if it was not held."""
    held, pressed_at = read_pedal(pedal).pressed, float("-inf")

    def ask() -> None:
        talk.now(
            "Hold the pedal down and pull out its plug",
            ("" if held else "THE PEDAL IS NOT PRESSED NOW. Press it first. ")
            + b.how("", 'In practice, press "Keep it held", then "Unplug it" at the bottom. ')
            + "A pedal that is gone must never count as pressed. Otherwise the FR5 could go on "
            "moving. Watch the light of the pedal on this page while you pull.",
            {"nothing": "The plug is out, and the pedal still counts as pressed", **SKIP},
        )

    def gone() -> str | None:
        nonlocal held, pressed_at
        try:
            sample = read_pedal(pedal)
        except DriverError:
            sample = None
        if sample is None or time.monotonic() - sample.t > limit:
            if held:
                return "gone"
            now = time.monotonic()
            return "just before" if now - pressed_at < limit + JUST_NOW_S else "released"
        if sample.pressed:
            pressed_at = time.monotonic()
        talk.live(hold=sample.pressed)
        if sample.pressed != held:
            held = sample.pressed
            ask()
        return None

    ask()
    return str(talk.wait(gone))


def _pedal_again(b: Bench) -> None:
    pedal = drivers.make_hold_button(b.config)
    try:
        pedal.connect()
        read_pedal(pedal)
    finally:
        pedal.close()


def _connects(connect: Callable[[], Any]) -> bool | None:
    try:
        connect()
    except Exception:  # whatever its driver calls it: it is not there yet
        time.sleep(0.5)
        return None
    return True


def _until(
    talk: Talk, title: str, text: str, seen: Callable[[], bool | str | None], buttons: Any = SKIP
) -> str:
    """The button that was pressed, what `seen` found, or an empty text if it was simply seen."""
    talk.pressed()
    talk.now(title, text, buttons)
    answer = talk.wait(seen)
    return answer if isinstance(answer, str) else ""


def _not_seen(talk: Talk, label: str, answer: str) -> None:
    if answer == "nothing":
        return talk.result(label, "fail", IGNORED)
    return talk.result(label, "skip", "not tested")


def _emergency_stop(b: Bench, talk: Talk, arm: str, press: str, clear: str) -> None:
    label = f"{arm.upper()} emergency stop"
    with Arms(b.config, (arm,)) as arms:
        other, since = "", 0.0

        def stopped() -> bool | str | None:
            nonlocal other, since
            now = arms.read()
            talk.live(**arms.live(now))
            values = now[arm]
            if values["stale"]:
                raise DriverError(f"the {arm.upper()} {values['problem']}")
            if values["stop"]:
                return True
            # Brakes that close, a protective stop or a door look much the same. Give it a moment:
            # the robot may tell first that it no longer runs, and only then why.
            if values["problem"] != other:
                other, since = values["problem"], time.monotonic()
            return "other" if other and time.monotonic() - since > OTHER_STOP_S else None

        if stopped() or other:
            return talk.result(label, "fail", f"it is stopped already. {clear}, and start again")
        text = "Nothing is moving, so this is a test of the signal."
        text += b.how("", f" In practice, its button is at the bottom, beside {arm.upper()}.")
        answer = _until(talk, press, text, stopped, {**NOTHING, **SKIP})
        if answer == "other":
            return talk.result(
                label, "fail",
                f"something else was noticed: the {arm.upper()} {other}. Clear that, start again, "
                "and press only the emergency stop",
            )  # fmt: skip
        if answer:
            return _not_seen(talk, label, answer)

        def running() -> bool | None:
            now = arms.read()
            talk.live(**arms.live(now))
            return True if not now[arm]["problem"] else None

        if _until(talk, clear, "The program waits until it sees that.", running):
            return talk.result(label, "warn", "seen, but it was not seen that the stop is cleared")
    return talk.result(label, "ok", "seen, and seen that it was cleared")


def _cable(b: Bench, talk: Talk, arm: str, robot: str) -> None:
    label = f"{robot} network cable"
    limits = {"ur3": b.config.safety.leader_max_age_s, "fr5": b.config.safety.follower_max_age_s}
    with Arms(b.config, (arm,)) as arms:
        since, was = time.monotonic(), True

        def unchanged(silent: bool, for_s: float) -> bool | None:
            """The data has been silent, or steady, all the time for so long."""
            nonlocal since, was
            now = arms.read()
            talk.live(**arms.live(now))
            stale, t = bool(now[arm]["stale"]), time.monotonic()
            if stale is not was:
                since, was = t, stale
            return True if stale is silent and t - since > for_s else None

        # The connection itself may need a moment for its first data.
        if not talk.wait(lambda: unchanged(False, STEADY_S), timeout_s=5):
            text = f"the {robot} sends no steady data. Do the test Connections first"
            return talk.result(label, "fail", text)
        if answer := _until(
            talk, f"Pull out the network cable of the {robot}",
            b.how("At the robot or at this computer.", 'Press "Pull cable" at the bottom.')
            + " The program must notice that its data is old.",
            lambda: unchanged(True, SILENT_S), {**NOTHING, **SKIP},
        ):  # fmt: skip
            return _not_seen(talk, label, answer)
    talk.result(
        label, "ok",
        f"noticed after {limits[arm] * 1000:.0f} ms without new data. The FR5 would stop",
    )  # fmt: skip

    def again() -> None:
        with Arms(b.config, (arm,)):
            pass

    hint = b.how("", ' In practice, press "Pull cable" again.')
    if _until(talk, "Plug the cable in again", f"This can take some seconds.{hint}",
              lambda: _connects(again)):  # fmt: skip
        talk.result(label, "warn", "noticed, but the connection did not come back")
    return None


# --- the whole program without motion ------------------------------------------------------------


def weight_on_ur3(config: Config) -> str:
    """The program sends these numbers to the UR3 as soon as it becomes loose."""
    kg, centre = config.leader.payload_kg, config.leader.payload_cog_m
    where = ", ".join(f"{1000 * x:g}" for x in centre or ())
    if not kg:
        return "Nothing at all is mounted on the UR3. The program sets its weight to 0 kg"
    return (
        f"What is mounted on the UR3 weighs {kg:g} kg, with its centre at {where} mm from the "
        "flange. The program sets this in the UR3, instead of what its pendant says"
    )


def rehearsal(b: Bench, talk: Talk) -> Verdict:
    """The real control loop with the real arms. Only its last step is missing: the FR5 gets no
    command. The page draws where it would be."""
    config = b.config
    stand_in = drivers.is_mock(config.inputs.hold.driver)
    if stand_in and b.panel is None and (screen := b.params.get("screen_pedal")):
        config = with_screen_pedal(config, screen)
    on_ur3 = () if b.panel else (
        weight_on_ur3(config),
        "No program that I need is running on the UR3",
    )  # fmt: skip
    answer = talk.choose(
        "Hold the UR3 before you go on",
        "The UR3 becomes loose and can be moved by hand. The FR5 stands still the whole time.",
        {"go": "I hold it. Go on"},
        checks=(*on_ur3, HOLD_NOW),
    )
    assert answer == "go"
    tasks = {
        "Follows": f"Hold the pedal and move the UR3 by more than {FOLLOWED_DEG:g} degrees",
        "Every joint": f"Turn every joint of the UR3 by more than {FOLLOWED_DEG:g} degrees, while "
        "you hold the pedal",
        "Stops": "Release the pedal while the UR3 is moving",
        "Refuses": f"Move the arms more than {APART_DEG:g} degrees apart, then press the pedal",
    }
    done: dict[str, bool] = {}
    began: float | None = None
    moved, released, lateness = 0.0, None, 0
    turned = np.zeros(6)
    """How far each joint would have turned. A joint that never moved could still be reversed."""
    origin = np.zeros(6)
    recent: list[tuple[float, Any]] = []
    """Where the UR3 was in the last moment before the pedal was released."""
    stood_still = False
    with TeleopSession(config, enable_motion=False) as session:

        def tell() -> None:
            open_ = [text for name, text in tasks.items() if name not in done]
            text = "The faint arm shows where the FR5 would be."
            if stood_still and "Stops" not in done:
                text = "The UR3 stood still when you released the pedal. Keep it moving, and "
                text += "release the pedal while it moves."
            if "Every joint" not in done and "Follows" in done:
                still = [f"J{i + 1}" for i in np.flatnonzero(turned <= FOLLOWED_DEG)]
                text += f" Still to turn: {', '.join(still)}."
            talk.now(
                open_[0] if open_ else "Everything was seen",
                text if open_ else "Move on a little if you like, and look at the faint arm.",
                {"end": "Finish"},
            )

        def note(name: str, text: str) -> None:
            if name not in done:
                done[name] = True
                talk.result(name, "ok", text)
                tell()

        def look() -> bool | None:
            nonlocal began, moved, released, lateness, origin, stood_still
            if problem := session.problem():
                raise DriverError(problem)
            s = session.control.snapshot()
            if s is None:
                return None
            talk.live(**session_live(config, s, session.gripper.state))
            now, state, reason = float(s["t"]), State(int(s["state"])), Reason(int(s["reason"]))
            lateness = int(s["missed"])
            if state is State.FAULT and s["hold"] == 0:
                talk.result("Fault", "warn", session_live(config, s, 0.0)["why"])
                session.control.reset_fault()
            if state is State.FOLLOWING:
                b.steered = True
                recent[:] = [x for x in recent if x[0] > now - MOVING_S]
                recent.append((now, np.degrees(s["leader_rad"])))
                if began is None:
                    began, origin, moved = now, s["follower_deg"].copy(), 0.0
                away = np.abs(s["follower_deg"] - origin)
                moved = max(moved, float(away.max()))
                open_before = (turned <= FOLLOWED_DEG).sum()
                np.maximum(turned, away, out=turned)
                if not (turned <= FOLLOWED_DEG).any():
                    note("Every joint", f"each one by {turned.min():.0f} deg or more")
                elif (turned <= FOLLOWED_DEG).sum() != open_before:
                    tell()
                if now - began > FOLLOWED_S and moved > FOLLOWED_DEG:
                    note("Follows", f"it would have followed, by {moved:.0f} deg")
                released = None
            elif began is not None:
                released = released or now
                if not s["servo_on"]:
                    if reason in (Reason.RELEASED, Reason.NONE) and moved > FOLLOWED_DEG:
                        took = (now - released) * 1000
                        (t0, a), (t1, z) = recent[0], recent[-1]
                        if np.abs(z - a).max() > MOVING_DEG_S * max(t1 - t0, MOVING_S / 2):
                            note("Stops", f"it would have come to rest within {took:.0f} ms")
                        elif not stood_still:
                            stood_still = True
                            tell()
                    began = released = None
            if reason is Reason.MISALIGNED:
                note("Refuses", "it did not start while the arms were apart")
            return None

        tell()
        talk.wait(look, every_s=0.004)
    for name in tasks:
        if name not in done:
            talk.result(name, "skip", "not seen")
    unseen = [name for name in tasks if name not in done]
    talk.result(
        "Late cycles", "ok" if lateness <= FEW else "warn",
        f"{lateness}" + ("" if lateness <= FEW else ". This computer is sometimes too slow"),
    )  # fmt: skip
    if stand_in and b.panel is None:
        talk.result("Pedal", "skip", "it was the button on this page, which is only for dry runs")
    same = talk.choose(
        "Did the faint arm turn the same way as the UR3, in every joint?",
        "",
        {"yes": "Yes, the same way", "no": "No, at least one joint was different"},
    )
    if same == "yes":
        talk.result("Direction", "ok", "every joint would turn the same way")
    else:
        talk.result("Direction", "fail", "a joint would turn the wrong way. Calibrate again")
    if unseen and same == "yes":
        return Verdict("skip", f"Not complete. Still to see: {', '.join(unseen)}.")
    return talk.verdict()
