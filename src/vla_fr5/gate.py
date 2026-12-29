"""The door that every real motion of the FR5 has to pass, from a command or from the page.

    1. Phase 4 is approved.                                     drivers.check_motion_lock
    2. The settings are safe: real UR3 and pedal, a             drivers.check_motion_setup
       calibration, and a lowest height for the tool.
    3. The hardware tests before this one were passed, with     check_tests
       these settings, these joints and this speed, and the
       stops were tested today.
    4. A person has read the checklist and confirmed it.        confirm, or the page
    5. The robots that answer now are the ones that were        tested_robots, asked by the
       tested: the same model and the same firmware.            control process once it is connected

Only then may the control loop start, with its own limits and its hold-to-run pedal. Nothing in
here applies to stand-ins.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime

from . import drivers
from .bench.history import HISTORY, PASSED, History
from .bench.tests import ALL, BY_NAME, DAILY, FIRST_SPEED, STEP_UP
from .config import Config, ConfigError

BEFORE = (
    "A second person has the emergency stop of the FR5 in their hand, watches only the FR5, and "
    "has tested it today",
    "Nobody is within reach of the FR5, and nobody can walk in",
    "The table is clear, and the FR5 can move without touching anything, its cables or itself",
    "Speed limit, joint limits and collision detection are on in the FR5's own controller",
    "You hold the UR3. It becomes loose as soon as the program starts",
)
PAGE = "Do it on the page: uv run vla-fr5 web"


class NotTested(ConfigError):
    """A test has to be done before. `test` is its name."""

    def __init__(self, test: str, text: str) -> None:
        super().__init__(f"{text} {PAGE}")
        self.test = test


def needed(name: str) -> list[str]:
    """Every test that must be passed before this one, in order."""
    found: list[str] = []
    for before in BY_NAME[name].needs:
        found += [x for x in (*needed(before), before) if x not in found]
    return found


def _enough(before: str, name: str, joints: Sequence[int], speed: float) -> tuple:
    """Which joints must have passed the test `before`, and at which speed."""
    if before == "every_stop":
        # A stop from 5 deg/s says little about one from 60.
        return (6,), _gentle(speed) if name == "one_joint" else speed
    if before == "one_joint":  # it is the first test of a speed, so it comes in steps itself
        gentle = _gentle(speed)
        if name == "every_stop":
            return (6,), gentle
        return joints if BY_NAME[name].group == "Movement" else ALL, gentle
    return BY_NAME[before].covers, speed


def _gentle(speed: float) -> float:
    """How fast something must have been before it may be as fast as `speed`."""
    return 0.0 if speed <= FIRST_SPEED else speed / STEP_UP


STEERED = ("rehearsal", "every_stop", "follow", "test_recording", "record")
"""In these, a person steers with the UR3, and it is loose."""


def check_loose(config: Config, history: History) -> None:
    """Raises NotTested unless the UR3 may become loose, also if the FR5 will get no command. With a
    wrong weight it sinks, and nobody has looked yet whether the program reads the right arm."""
    last = history.last(config)
    for before in needed("rehearsal"):
        title, line = BY_NAME[before].title, last.get(before)
        if line is None:
            raise NotTested(before, f'first pass the test "{title}".')
        if line["status"] not in PASSED:
            raise NotTested(before, f'the test "{title}" was not passed: {line["summary"]}')
        if line["old"]:
            raise NotTested(
                before,
                f'the settings have changed since the test "{title}", so it must be done again.',
            )
        if line["missing"]:
            raise NotTested(before, f'the test "{title}" is not complete: {line["missing"]}.')


def check_tests(
    name: str,
    config: Config,
    history: History,
    model: str | None = None,
    joints: Sequence[int] | None = None,
    speed: float | None = None,
    slower: int = 1,
) -> None:
    """`model`: the trained model that will run. Its own tests must have been passed. `joints` and
    `speed`: what will move and how fast, if it is less than the settings allow. `slower`: how many
    times slower than in the recordings the model will run."""
    joints = config.motion.joints if joints is None else joints
    speed = config.motion.max_speed_deg_s if speed is None else speed
    last = history.last(config, model)
    # The hand and its cables are safe to try with J6. The joints that swing the whole arm come
    # only after every way to stop has worked.
    first = name == "one_joint" and tuple(joints) != (6,)
    for before in [*needed(name), *(("one_joint", "every_stop") if first else ())]:
        title, line = BY_NAME[before].title, last.get(before)
        if BY_NAME[before].covers:
            who, fast = _enough(before, name, joints, speed)
            if first:
                who, fast = (6,), _gentle(speed)
            if short := history.shortfall(before, config, who, fast):
                failed = f" Its last result: {line['summary']}" if line else ""
                raise NotTested(
                    before,
                    f'the test "{title}" does not cover this yet: {short}, with the settings in '
                    f"use now.{failed}",
                )
            continue
        if line is None:
            which = " with this model" if BY_NAME[before].model else ""
            raise NotTested(before, f'first pass the test "{title}"{which}.')
        if line["status"] not in PASSED:
            raise NotTested(before, f'the test "{title}" was not passed: {line["summary"]}')
        if line["old"]:
            raise NotTested(
                before,
                f'the settings have changed since the test "{title}", so it must be done again.',
            )
        if before == "answers" and not line.get("slower"):
            raise NotTested(
                before,
                f'nobody knows for which speed the test "{title}" was passed. Do it again.',
            )
        if before == "answers" and line["slower"] > slower:
            raise NotTested(
                before,
                f'the test "{title}" was passed only for trials that are {line["slower"]} times '
                "slower. The model may answer too late for this speed.",
            )
    if BY_NAME[name].covers:
        done = history.tested(name, config)
        for j in joints:
            allowed = max(FIRST_SPEED, STEP_UP * done.get(j, 0.0))
            if name == "follow" and len(joints) > 1 and j not in done:
                # A joint that was calibrated the wrong way round shows itself here, and only when
                # it is the only one that moves.
                raise NotTested(name, f"first let J{j} follow the UR3 by itself.")
            if speed > allowed * 1.001:
                raise ConfigError(
                    f"J{j} may move at {allowed:g} deg/s at most in this test, and not yet at "
                    f"{speed:g}. A speed is raised in steps: at most {STEP_UP:g} times what was "
                    "passed before"
                )
    today = datetime.now().astimezone().date().isoformat()
    passed = history.passed_on(today, config)
    if "cameras" in needed(name) and "cameras" not in passed:
        raise NotTested(
            "cameras",
            f'the test "{BY_NAME["cameras"].title}" was not passed today. A camera that was moved '
            "since then makes a recording or a trial useless.",
        )
    if missing := [text for text in DAILY if text not in passed]:
        raise NotTested(
            "stops",
            f'not tested today: {", ".join(missing)}. Do the test "{BY_NAME["stops"].title}" for '
            "today.",
        )


def check(
    name: str,
    config: Config,
    history: History,
    model: str | None = None,
    joints: Sequence[int] | None = None,
    speed: float | None = None,
    slower: int = 1,
) -> None:
    """Raises ConfigError unless this motion test may start with these settings."""
    if drivers.is_mock(config.follower.driver):
        # Nothing that moves by itself. But the UR3 beside it may be a real one.
        if name in STEERED and not drivers.is_mock(config.leader.freedrive_driver):
            check_loose(config, history)
        return
    drivers.check_motion_lock(config, True)
    drivers.check_motion_setup(config)
    if BY_NAME[name].model:
        drivers.check_model_address(config)
    check_tests(name, config, history, model, joints, speed, slower)


def tested_robots() -> dict[str, str]:
    """Model and firmware of the robots that were tested on this computer."""
    return History(HISTORY).robots()


def confirm(word: str, ask: Callable[[str], str] = input) -> None:
    """The checklist in a terminal."""
    print("\nTHE FR5 WILL MOVE. Check each point first:")
    for i, text in enumerate(BEFORE, 1):
        print(f"  {i}. {text}.")
    print("The FR5 moves only while you hold the pedal. Release it to stop.")
    try:
        answer = ask(f'Type "{word}" to go on: ')
    except (EOFError, OSError):
        answer = ""
    if answer.strip() != word:
        raise ConfigError("not confirmed. Nothing moved.")


def mind_the_gripper(config: Config, ask: Callable[[str], str] = input) -> None:
    """For settings with a real gripper and no real FR5. It moves without the pedal."""
    if drivers.is_mock(config.gripper.driver):
        return
    try:
        ask("\nThe gripper will move, also while the pedal is up. Take your fingers out. Then "
            "press Enter. ")  # fmt: skip
    except (EOFError, OSError):
        raise ConfigError("nobody confirmed that the gripper may move. Nothing started.") from None


def hold_the_ur3(config: Config, ask: Callable[[str], str] = input) -> None:
    """Hand-guiding starts at once and on all joints. Nobody must be surprised by it."""
    if drivers.is_mock(config.leader.freedrive_driver):
        return
    try:
        ask("\nHold the UR3 now: it becomes loose and could sink. Then press Enter. ")
    except (EOFError, OSError):
        raise ConfigError("nobody confirmed that the UR3 is held. Nothing started.") from None
