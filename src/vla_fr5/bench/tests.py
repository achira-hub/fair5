"""The list of all tests, in the order in which a new setup needs them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from .. import drivers
from ..config import Config, ConfigError
from . import calibration, data, model, motion, safety, setup
from .setup import ALL, Bench, joints_of
from .talk import Talk, Verdict

Field = dict[str, Any]


@dataclass(frozen=True)
class Test:
    name: str
    group: str
    title: str
    text: str
    """What it is good for, in one or two sentences."""
    run: Callable[[Bench, Talk], Verdict]
    moves: Literal["", "gripper", "FR5"] = ""
    fields: tuple[Field, ...] = ()
    uses: tuple[str, ...] = ()
    """The settings that it depends on. When they change, it should be done again. "tool" is the
    length of the tool, from the section "workspace"."""
    needs: tuple[str, ...] = ()
    """Tests that must be passed first."""
    button: str = "Start"
    first: bool = field(default=True)
    """Whether it belongs to the first setup, and so to "what comes next"."""
    model: bool = False
    """It tests one trained model, and says nothing about another one."""
    must: tuple[str, ...] = ()
    """Results that must be there and be good. If one is missing, the test was not completed, and
    counts as nothing."""
    covers: tuple[int, ...] = ()
    """The joints that must have passed it before the setup is complete, one after the other."""
    at_full_speed: bool = False
    """They must have passed it at the speed limit of the settings."""
    loose: bool = False
    """The UR3 becomes loose, although the FR5 does not move."""

    __test__ = False  # it is no pytest class


DAILY = ("Pedal", "Pedal unplugged", "FR5 emergency stop", "UR3 emergency stop")
"""Results of the test "stops" that must be from today before the real FR5 may move."""
FIRST_SPEED = 5.0
"""A joint that never moved in a test may not be faster than this in deg/s, whatever is set."""
STEP_UP = 2.0
"""Then at most so many times faster than what it has passed."""


def _number(name: str, label: str, default: float, low: float, high: float, unit="", step=1):
    return {
        "name": name, "label": label, "kind": "number", "default": default, "min": low,
        "max": high, "unit": unit, "step": step,
    }  # fmt: skip


def _choice(name: str, label: str, default: Any, options: dict[Any, str]) -> Field:
    listed = [{"value": value, "label": text} for value, text in options.items()]
    return {"name": name, "label": label, "kind": "choice", "default": default, "options": listed}


JOINT = _choice("joint", "Joint", 6, {j: f"J{j}" for j in (6, 5, 4, 3, 2, 1)})
SPEED = _number("speed", "Speed limit", 5, 1, 60, "deg/s")
RECORDING: Field = {"name": "folder", "label": "Recording", "kind": "recording"}
SLOWER = {4: "4 times slower", 2: "2 times slower", 1: "As recorded"}
ARMS = ("leader", "follower")

TESTS = (
    # --- setting up
    Test(
        "connections", "Set up", "Connections",
        "Connects to both robots, the pedal, the gripper and the cameras, and measures how "
        "steadily their data arrives.",
        setup.connections, uses=(*ARMS, "inputs", "gripper", "cameras"),
        fields=(_number("seconds", "Measure for", 5, 2, 60, "s"),),
    ),
    Test(
        "computer", "Set up", "This computer",
        "Runs the control loop with made-up arms. It shows whether this computer is punctual "
        "enough to steer the FR5, before a real arm depends on it.",
        setup.computer, uses=("motion", "safety"), must=("Control loop", "Rate", "Largest delay"),
        fields=(_number("seconds", "Run for", 20, 5, 600, "s"),),
    ),
    Test(
        "state", "Set up", "Robot state",
        "Shows live what the program reads from both arms, next to a drawing of them. Compare it "
        "with the pendants.",
        setup.state, uses=ARMS, needs=("connections",), must=("Joint angles",),
    ),
    Test(
        "joints", "Set up", "Joint by joint",
        "You turn each joint by hand, and the program must see the same one turning.",
        setup.joints, uses=ARMS, needs=("connections",),
        must=tuple(f"{arm} J{j}" for arm in ("UR3", "FR5") for j in ALL),
        fields=(_choice("arms", "Arms", "", {"": "Both", "ur3": "UR3", "fr5": "FR5"}),),
    ),
    Test(
        "calibration", "Set up", "Calibration",
        "Finds out how the joints of the UR3 belong to those of the FR5. You bring both arms into "
        "the same pose, three times. A picture shows each step.",
        calibration.calibration, uses=("mapping",), needs=("state", "joints"),
        must=tuple(f"J{j}" for j in ALL),
        fields=(
            {"name": "exact", "kind": "check", "default": False,
             "label": "The two bases look in different directions (changes only joint 1, and needs "
             "a fourth pose)"},
        ),
    ),
    Test(
        "cameras", "Set up", "Cameras",
        "Shows every picture, finds swapped cameras, and notices when a camera was moved since "
        "the last time. Do it before every session.",
        setup.cameras, uses=("cameras",),
        fields=({**RECORDING, "label": "Compare with", "empty": "the saved pictures",
                 "optional": True},),
    ),
    # --- safety without motion
    Test(
        "stops", "Safety", "Stops and cables",
        "You press each emergency stop and pull out each cable. The program must notice every "
        "one. Nothing moves. Do the short version on every day on which the FR5 moves.",
        safety.stops, uses=(*ARMS, "inputs", "safety"), needs=("connections",),
        fields=(_choice("what", "Test", "all",
                        {"all": "Everything", "daily": "For today: pedal and emergency stops"}),),
    ),
    Test(
        "rehearsal", "Safety", "Rehearsal without motion",
        "You steer with the UR3 as you will later. The UR3 becomes loose, but the FR5 gets no "
        "command. A faint arm shows where it would be.",
        safety.rehearsal, loose=True,
        must=("Follows", "Every joint", "Stops", "Refuses", "Direction"),
        uses=(*ARMS, "inputs", "mapping", "limits", "motion", "safety", "workspace"),
        needs=("computer", "calibration"),
    ),
    # --- motion
    Test(
        "one_joint", "Movement", "One joint by itself",
        "One joint turns a little and back. It shows how exactly and how quickly the FR5 does "
        "what it is told.",
        motion.one_joint, "FR5", uses=("follower", "limits", "motion", "tool"),
        needs=("stops", "rehearsal"), covers=ALL,
        must=("Movement", "Speed", "Other joints", "Delay", "Precision", "Joint and direction"),
        fields=(JOINT, _number("angle", "Turn by", 10, -30, 30, "deg"), SPEED,
                _number("times", "Times", 2, 1, 10)),
    ),
    Test(
        "every_stop", "Movement", "Every way to stop, while it moves",
        "The FR5 copies joint 6 of the UR3, and you stop it in every way: with the pedal, with its "
        "emergency stop, and by pulling out each cable. Do it before the big joints move.",
        motion.every_stop, "FR5",
        uses=(*ARMS, "inputs", "mapping", "limits", "motion", "safety", "tool"),
        needs=("one_joint",), covers=(6,), at_full_speed=True,
        must=("Pedal", "End of the program", "Emergency stop", "UR3 cable", "FR5 cable"),
        fields=(SPEED,),
    ),
    Test(
        "follow", "Movement", "Follow the UR3",
        "The FR5 copies the UR3: one joint at first, all of them later. Ends with a report on "
        "speed, delay and precision.",
        motion.follow, "FR5",
        uses=(*ARMS, "inputs", "mapping", "limits", "motion", "safety", "tool"),
        needs=("one_joint", "every_stop"), covers=ALL, at_full_speed=True,
        must=("Motion", "Speed", "Delay", "Precision", "What you saw"),
        fields=(_choice("joint", "Joints", 6, {6: "Only J6", 5: "Only J5", 4: "Only J4",
                                              3: "Only J3", 2: "Only J2", 1: "Only J1",
                                              0: "All joints"}), SPEED),
    ),
    Test(
        "stopping", "Movement", "Stopping distance",
        "You release the pedal while a joint swings. It shows how long the FR5 still moves, and "
        "how far. Begin with J6. Then measure J1, which swings the whole arm.",
        motion.stopping, "FR5", uses=("follower", "inputs", "motion", "safety", "tool"),
        needs=("one_joint", "every_stop"), covers=(1, 6), at_full_speed=True,
        fields=(JOINT, _number("angle", "Swing by", 20, -60, 60, "deg"), SPEED,
                _number("times", "Stops", 3, 1, 10)),
    ),
    Test(
        "repeatability", "Movement", "Repeatability",
        "The FR5 goes to the same two poses many times. It shows how far apart the places are "
        "where it stops, after ISO 9283.",
        motion.repeatability, "FR5", uses=("follower", "motion", "tool"),
        needs=("follow", "stopping"),  # all joints move at once, as while it follows
        fields=(_number("times", "Rounds", 30, 3, 100),
                _number("angle", "Turn each joint by", 10, 2, 30, "deg"),
                SPEED,
                _choice("joint", "Joints", 0,
                        {0: "All", **{j: f"Only J{j}" for j in range(1, 7)}})),
    ),
    Test(
        "gripper", "Movement", "Gripper",
        "Closes and opens the gripper a few times and measures how long that takes and where it "
        "ends.",
        motion.gripper, "gripper", uses=("gripper",), needs=("stops",), must=("What you saw",),
        fields=(_number("times", "Times", 5, 1, 50),),
    ),
    # --- data
    Test(
        "test_recording", "Data", "Test recording",
        "Records one short episode and measures it: missing steps, dropped pictures, the delay of "
        "the FR5, and whether pictures and arm belong together.",
        data.test_recording, "FR5", uses=(*ARMS, "inputs", "gripper", "cameras", "dataset"),
        needs=("follow", "stopping", "gripper", "cameras"),
        must=("Steps", "FR5 against its command", "Gripper"),
    ),
    Test(
        "record", "Data", "Record",
        "Records demonstrations for training, episode by episode.",
        data.record, "FR5", needs=("test_recording",), first=False,
        fields=({"name": "folder", "label": "Name of the recording", "kind": "new_recording"},
                {"name": "keep_failures", "label": "Keep failed attempts, in a folder of their own",
                 "kind": "check", "default": False}),
    ),
    Test(
        "replay", "Data", "Repeat a recording",
        "The FR5 repeats a recorded episode several times, next to the recorded pictures. If it "
        "does the task again, the recording is right.",
        data.replay, "FR5", uses=("follower", "limits", "motion", "tool"),
        needs=("follow", "stopping"),
        fields=(RECORDING, {"name": "episode", "label": "Episode", "kind": "episode"},
                _choice("speed", "Speed", 0.5, {0.25: "A quarter", 0.5: "Half", 1: "As recorded"}),
                _number("times", "Repetitions", 3, 1, 20),
                {"name": "dry", "label": "Dry run: the FR5 stands still", "kind": "check",
                 "default": False}),
    ),
    # --- the model
    Test(
        "answers", "Model", "Answers of the model",
        "Shows recorded moments to the served model and compares its answers with what was done. "
        "It also measures how long an answer takes.",
        model.answers, uses=("model", "cameras"), first=False, model=True,
        must=("Answers", "Delay"),
        fields=(RECORDING, {"name": "episodes", "label": "Only these episodes", "kind": "text",
                            "placeholder": "all, or for example 3 17 21", "optional": True},
                _choice("slower", "Speed of the trials later", 1, SLOWER)),
    ),
    Test(
        "dry_run", "Model", "Dry run of the model",
        "The model sees the real cameras and the real FR5, and says where it wants to go. The FR5 "
        "stands still.",
        lambda b, talk: model.run(_with(b, dry=True), talk), uses=("model", "cameras"),
        needs=("answers",), first=False, model=True, fields=(RECORDING,), must=("Dry run",),
    ),
    Test(
        "trials", "Model", "Trials",
        "The model moves the FR5, trial by trial, and you judge each one.",
        lambda b, talk: model.run(_with(b, dry=False), talk), "FR5",
        needs=("follow", "stopping", "gripper", "cameras", "answers", "dry_run"), first=False,
        model=True,
        fields=({"name": "results", "label": "Name for the results", "kind": "new_results"},
                RECORDING,
                _choice("slower", "Speed", 4, SLOWER)),
    ),
)  # fmt: skip
BY_NAME = {test.name: test for test in TESTS}


def _with(b: Bench, **params: Any) -> Bench:
    b.params = {**b.params, **params}
    return b


def read_params(test: Test, given: dict[str, Any]) -> dict[str, Any]:
    """The values from the page, checked. Nothing else gets through."""
    out: dict[str, Any] = {}
    for f in test.fields:
        name, label, value = f["name"], f["label"], given.get(f["name"], f.get("default"))
        match f["kind"]:
            case "number":
                try:
                    value = float(str(value))
                except (TypeError, ValueError):
                    raise ConfigError(f"{label}: give a number") from None
                if not f["min"] <= value <= f["max"]:
                    raise ConfigError(f"{label}: from {f['min']:g} to {f['max']:g}{f['unit']}")
            case "choice":
                allowed = {str(o["value"]): o["value"] for o in f["options"]}
                if str(value) not in allowed:
                    raise ConfigError(f"{label}: choose one of the values")
                value = allowed[str(value)]
            case "check":
                value = bool(value)
            case "episode":
                value = int(value or 0)
            case _:
                value = str(value or "").strip()
                if not value and not f.get("optional"):
                    raise ConfigError(f"{label}: this is still empty")
        out[name] = value
    if "arms" in out:
        out["arms"] = [out["arms"]] if out["arms"] else []
    return out


def asked(test: Test, config: Config, params: dict[str, Any]) -> tuple[tuple[int, ...], float]:
    """Which joints this test would move, and how fast at most, in deg/s."""
    limit = config.motion.max_speed_deg_s
    speed = min(limit, float(params.get("speed", limit))) if test.group == "Movement" else limit
    if test.name == "every_stop":
        return (6,), speed
    if "joint" not in params:
        return config.motion.joints, speed
    return joints_of(int(params["joint"] or 0)), speed


def check_allowed(test: Test, b: Bench) -> None:
    """Whether this test may start at all. Called on both sides: in the server and in the job.
    A trained model is only known once it is connected, so `trials` checks that by itself."""
    if b.panel is not None:
        return
    if test.loose:
        from ..gate import check_loose

        check_loose(b.config, b.history)
    if not test.moves or b.params.get("dry"):
        return
    if not b.motion:
        raise ConfigError(
            "this test moves the robot. Close the page and start it again with: "
            "uv run vla-fr5 web --enable-motion"
        )
    drivers.check_motion_lock(b.config, True)
    from ..gate import check

    if not test.model:
        check(test.name, b.config, b.history, None, *asked(test, b.config, b.params))


def run(name: str, b: Bench, talk: Talk) -> Verdict:
    test = BY_NAME[name]
    check_allowed(test, b)
    b.still_allowed = lambda: check_allowed(test, b)
    return completed(test, b, talk, test.run(b, talk))


def completed(test: Test, b: Bench, talk: Talk, verdict: Verdict) -> Verdict:
    """A part that was skipped must never count as one that is right."""
    must = test.must
    if test.name == "cameras":
        must = tuple(x for n in b.config.cameras for x in (n, f"{n} picture"))
    good = {r["name"] for r in talk.results if r["status"] in ("ok", "warn")}
    open_ = [name for name in must if name not in good]
    if verdict.status not in ("ok", "warn") or not open_:
        return verdict
    return Verdict("skip", f"Not complete. Still to do: {', '.join(open_)}.", verdict.data)
