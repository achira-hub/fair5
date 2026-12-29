"""Real processes and real time, still with no hardware."""

import contextlib
import multiprocessing as mp
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from vla_fr5.config import load_config
from vla_fr5.controller import Reason, State
from vla_fr5.drivers import with_mocks
from vla_fr5.interfaces import ButtonSample, DriverError
from vla_fr5.mocks import MockButton, MockGripper
from vla_fr5.pedal import read_pedal
from vla_fr5.process import ControlProcess, HoldInput
from vla_fr5.session import GripperControl, TeleopSession
from vla_fr5.shared import SharedRecord


def wait_for(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def spy_settings(log: Path, **follower) -> dict:
    return {
        "leader": {
            "driver": "spy:SpyLeader",
            "freedrive_driver": "spy:SpyFreedrive",
            "ip": str(log),
            "payload_kg": 0,
            "options": {"wave_deg": 4.0},
        },
        "follower": {"driver": "spy:SpyFollower", "options": {"log": str(log), **follower}},
        "mapping": {"calibrated": "for this test"},
        "workspace": {
            "enabled": True,
            "no_tool": True,
            "min_tool_height_mm": -900.0,
            "min_mm": [-1500.0, -1500.0, -900.0],
            "max_mm": [1500.0, 1500.0, 1500.0],
        },
        "gripper": {"driver": "spy:SpyGripper", "options": {"log": str(log)}},
        "inputs": {"hold": {"driver": "spy:SpyButton", "options": {"held_s": [[0.05, 1e9]]}}},
    }


@pytest.fixture
def spy(tmp_path):
    def make(**follower):
        log, file = tmp_path / "log.txt", tmp_path / "config.yaml"
        log.touch()
        file.write_text(yaml.safe_dump(spy_settings(log, **follower)))
        return file, lambda: log.read_text().split("\n")[:-1]

    return make


# --- shared memory ------------------------------------------------------------------------------


def test_shared_record_is_never_read_half_written():
    dtype = np.dtype([("a", "i8"), ("b", "f8", 40)])
    record = SharedRecord(mp.get_context("spawn"), dtype)
    assert record.read() is None
    done = threading.Event()

    def write():
        n = 0
        while not done.is_set():
            n += 1
            record.write(a=n, b=np.full(40, n))

    thread = threading.Thread(target=write)
    thread.start()
    seen = set()
    for _ in range(3000):
        value = record.read()
        if value is not None:
            assert (value["b"] == value["a"]).all()
            seen.add(int(value["a"]))
        time.sleep(1e-6)  # let the writer in
    done.set()
    thread.join()
    assert len(seen) > 1


def test_a_writer_stopped_halfway_leaves_the_last_record_readable():
    """Otherwise a short pause in the main process would look like a released pedal."""
    record = SharedRecord(mp.get_context("spawn"), np.dtype([("a", "i8")]))
    for n in (1, 2, 3):
        record.write(a=n)
        words = np.frombuffer(record._raw, np.int64)
        record._slot(words, n + 1)[1:] = 99  # the start of the next write
        assert record.read()["a"] == n


# --- the control process ------------------------------------------------------------------------


def test_busy_main_process_does_not_slow_the_control_loop(config):
    with ControlProcess(with_mocks(config), enable_motion=False) as control:
        before = control.snapshot()
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            sum(range(10000))
        after = control.snapshot()
    rate = (after["cycle"] - before["cycle"]) / (after["t"] - before["t"])
    assert rate == pytest.approx(125, abs=3)


def test_busy_main_process_does_not_look_like_a_released_pedal(config):
    """Found by a load test: many busy threads here once delayed the pedal signal."""
    busy = threading.Event()

    def burn():
        while not busy.is_set():
            sum(range(3000))

    with ControlProcess(with_mocks(config), enable_motion=False) as control:
        assert wait_for(lambda: control.snapshot()["state"] == State.FOLLOWING)
        threads = [threading.Thread(target=burn) for _ in range(6)]
        for thread in threads:
            thread.start()
        states = set()
        end = time.monotonic() + 3
        while time.monotonic() < end:
            states.add(int(control.snapshot()["state"]))
            time.sleep(0.005)
        busy.set()
        for thread in threads:
            thread.join()
    assert states == {State.FOLLOWING}


def test_driver_failure_in_the_control_process_is_reported():
    config = load_config(overrides=["leader.driver=spy:Missing", "follower.driver=mock"])
    with pytest.raises(RuntimeError, match="cannot load"):
        ControlProcess(config, enable_motion=False).__enter__()


# --- whole sessions, with drivers that write down every call ------------------------------------


def order(events, *names):
    positions = [events.index(n) for n in names]
    assert positions == sorted(positions), events


@pytest.mark.parametrize("robot", ["UR3", "FR5", None])
def test_another_robot_than_the_tested_one_never_moves(spy, monkeypatch, robot):
    """It was exchanged after the tests of today, or nothing is known about the tested ones."""
    from vla_fr5 import gate

    tested = {name: v + (".1" if name == robot else "") for name, v in gate.tested_robots().items()}
    monkeypatch.setattr(gate, "tested_robots", lambda: tested if robot else {})
    file, events = spy()
    with pytest.raises(DriverError, match=f"this {robot or 'UR3'} is not the one that was tested"):
        TeleopSession(load_config(file), enable_motion=True).__enter__()
    assert "freedrive_start" not in events() and "servo_start" not in events()
    with TeleopSession(load_config(file), enable_motion=False):
        pass  # nothing real can move


def test_a_movement_of_the_program_needs_no_ur3(spy, monkeypatch):
    """Most tests of the page and `replay` move the FR5 without one. The FR5 is still compared."""
    from vla_fr5 import gate

    file, events = spy()
    config = load_config(file)
    played = {"q_deg": [[0.0, -90, 90, -90, -90, 0]] * 60, "fps": 30, "speed": 1.0}
    leader = replace(
        config.leader, driver="vla_fr5.replay:ReplayLeader", freedrive_driver="mock", options=played
    )
    config = replace(config, leader=leader)
    tested = gate.tested_robots()
    monkeypatch.setattr(gate, "tested_robots", lambda: {"FR5": tested["FR5"]})
    with TeleopSession(config, enable_motion=True):
        assert wait_for(lambda: "servo_send" in events())
    monkeypatch.setattr(gate, "tested_robots", lambda: {"FR5": "another one"})
    with pytest.raises(DriverError, match="this FR5 is not the one that was tested"):
        TeleopSession(config, enable_motion=True).__enter__()


def test_clean_end_order(spy):
    file, events = spy()
    with TeleopSession(load_config(file), enable_motion=True) as session:
        assert wait_for(lambda: "servo_send" in events())
        assert session.problem() is None
    # The UR3 connects first: that freezes every thread, and the FR5 drops a silent client.
    order(events(), "freedrive_connect", "follower_connect", "freedrive_start", "servo_start")
    order(events(), "servo_start", "servo_end", "freedrive_end", "close")
    assert "stop" not in events()


def test_exception_in_the_session_still_ends_everything(spy):
    file, events = spy()
    with pytest.raises(ZeroDivisionError), TeleopSession(load_config(file), enable_motion=True):
        assert wait_for(lambda: "servo_send" in events())
        1 / 0  # noqa: B018
    order(events(), "servo_start", "servo_end", "freedrive_end")


def test_freedrive_ends_when_start_up_fails(spy):
    file, events = spy(read_fails=True)
    with pytest.raises(RuntimeError, match="no status"):
        TeleopSession(load_config(file), enable_motion=True).__enter__()
    order(events(), "freedrive_start", "freedrive_end", "close")
    assert "servo_start" not in events()


def test_dry_run_session_sends_nothing(spy):
    file, events = spy()
    with TeleopSession(load_config(file), enable_motion=False) as session:
        assert wait_for(lambda: session.control.snapshot()["state"] == State.FOLLOWING)
        time.sleep(0.3)
    assert not {"servo_start", "servo_send", "servo_end", "stop"} & set(events())


WITHOUT_THE_GATE = """
import sys
from spy import VERSION
from vla_fr5 import cli, gate
cli.open_gate = cli.ask_first = cli.drivers.check_motion_lock = lambda *_: None  # see test_gate
gate.tested_robots = lambda: {"UR3": VERSION, "FR5": VERSION}
sys.exit(cli.main(sys.argv[1:]))"""


def start_program(file: Path, stderr=None, stdout=subprocess.DEVNULL) -> subprocess.Popen:
    path = f"{Path(__file__).parent}:{os.environ.get('PYTHONPATH', '')}"
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            WITHOUT_THE_GATE,
            "teleop",
            "--enable-motion",
            "--config",
            str(file),
        ],
        env={**os.environ, "PYTHONPATH": path},
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
    )


def nothing_left_running(program: subprocess.Popen) -> bool:
    """True once the program and every process it started have ended."""
    try:
        os.killpg(program.pid, 0)
    except (ProcessLookupError, PermissionError):  # macOS gives the second for ended processes
        return True
    return False


# The signal comes the moment the first command is sent, which is also when start-up is finishing.
# Repeated, because a clean-up that was skipped once in many runs has been seen here.
@pytest.mark.parametrize("attempt", range(3))
@pytest.mark.parametrize(
    "how", ["SIGINT", "SIGTERM", "SIGHUP", "SIGKILL", "window", "SIGQUIT", "SIGTSTP"]
)
def test_servo_mode_ends_however_the_program_is_stopped(spy, how, attempt):
    file, events = spy()
    program = start_program(file)
    try:
        assert wait_for(lambda: "servo_send" in events(), 15)
        # Ctrl+C, Ctrl+\, Ctrl+Z and closing the window of the terminal reach every process in it.
        everybody = {"SIGINT": signal.SIGINT, "window": signal.SIGHUP, "SIGQUIT": signal.SIGQUIT,
                     "SIGTSTP": signal.SIGTSTP}  # fmt: skip
        if how in everybody:
            os.killpg(program.pid, everybody[how])
        else:
            program.send_signal(getattr(signal, how))
        program.wait(timeout=10)
        assert wait_for(lambda: nothing_left_running(program))
    finally:
        if program.poll() is None:
            program.kill()
    order(events(), "servo_start", "servo_end", "freedrive_end", "close")
    assert "stop" not in events()  # it slowed down first, instead of stopping dead


def test_a_paused_terminal_does_not_hold_up_the_stop(spy):
    """Ctrl+S pauses a terminal. Every program that writes to it then waits."""
    file, events = spy(fail_after_s=1.0)
    out, into = os.pipe()  # nobody reads from it
    os.set_blocking(into, False)
    try:
        while True:
            os.write(into, b"x" * 1024)
    except BlockingIOError:
        os.set_blocking(into, True)
    program = start_program(file, stderr=into)
    try:
        assert wait_for(lambda: "servo_send" in events(), 15)
        assert wait_for(lambda: "servo_end" in events(), 3), events()
        order(events(), "servo_send", "stop", "servo_end")
    finally:
        os.killpg(program.pid, signal.SIGKILL)
        program.wait(timeout=5)
        os.close(out)
        os.close(into)


@pytest.mark.parametrize("how", ["SIGTERM", "SIGINT", "SIGTSTP", "nothing"])
def test_a_terminal_that_hangs_keeps_no_fr5_moving(spy, tmp_path, how):
    """The program waits at the line that writes its status, and never gets to the one that looks
    whether it should end. A signal still reaches the FR5 at once. Without one, it stops because
    nobody looks at it any more."""
    file, events = spy()
    os.mkfifo(tmp_path / "terminal")
    reader = os.open(tmp_path / "terminal", os.O_RDONLY | os.O_NONBLOCK)
    its = os.open(tmp_path / "terminal", os.O_WRONLY)
    ours = os.open(tmp_path / "terminal", os.O_WRONLY | os.O_NONBLOCK)
    program = start_program(file, stdout=its)
    try:
        assert wait_for(lambda: "servo_send" in events(), 15)
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(ours, b"x")
        time.sleep(0.15)  # it writes ten times a second
        assert "servo_end" not in events()
        if how != "nothing":
            program.send_signal(getattr(signal, how))
        assert wait_for(lambda: "servo_end" in events(), 0.7 if how != "nothing" else 2.5)
        order(events(), "servo_send", "servo_end")
        assert "stop" not in events()  # it slowed down first
        assert program.poll() is None  # it still hangs. So this was not its own clean-up
        if how != "nothing":
            assert wait_for(lambda: "freedrive_end" in events(), 2)
    finally:
        os.killpg(program.pid, signal.SIGKILL)
        program.wait(timeout=5)
        for end in (reader, its, ours):
            os.close(end)


def test_a_thread_that_looks_does_not_count(config):
    """The thread of the gripper goes on when the rest of the program hangs."""
    with ControlProcess(with_mocks(config), enable_motion=False) as control:
        assert wait_for(lambda: control.snapshot()["state"] == State.FOLLOWING)
        assert wait_for(lambda: control.peek()["state"] == State.IDLE, 3)
        assert control.peek()["reason"] == Reason.NOT_WATCHED


def test_a_control_process_that_hangs_is_reported(spy, monkeypatch):
    monkeypatch.setattr("vla_fr5.session.SILENT_S", 0.5)
    file, _ = spy()
    with TeleopSession(load_config(file), enable_motion=True) as session:
        pid = session.control._process.pid
        assert session.problem() is None
        os.kill(pid, signal.SIGSTOP)
        try:
            assert wait_for(lambda: session.problem() is not None, 2)
            assert "has not answered" in session.problem()
        finally:
            os.kill(pid, signal.SIGCONT)
        assert wait_for(lambda: session.problem() is None, 2)


@pytest.mark.parametrize("delay_s", [0.0, 0.05, 0.1, 0.2])
def test_nothing_keeps_running_if_the_program_is_killed_while_starting(spy, delay_s):
    file, events = spy()
    program = start_program(file)
    assert wait_for(lambda: "freedrive_start" in events(), 15)
    time.sleep(delay_s)
    program.kill()
    program.wait(timeout=5)
    assert wait_for(lambda: nothing_left_running(program), 5)
    assert events().count("servo_start") == events().count("servo_end")


def with_pedal(file: Path, **options):
    settings = yaml.safe_load(file.read_text())
    settings["inputs"]["hold"]["options"].update(options)
    file.write_text(yaml.safe_dump(settings))
    return load_config(file)


def test_a_press_counts_only_after_the_pedal_was_seen_released():
    button = MockButton()
    hold = HoldInput(button, max_age_s=0.1)

    def after(seconds: float, down: bool) -> bool:
        time.sleep(seconds)
        button.down = down
        hold._read()
        return hold.held(time.monotonic())

    assert not hold.held(time.monotonic())  # nothing read yet
    assert not after(0, True) and not after(0.02, True)  # down from the start: stuck?
    assert hold.too_early(time.monotonic())
    assert not after(0, False) and not hold.too_early(time.monotonic())
    assert after(0, True) and after(0.05, True) and not hold.too_early(time.monotonic())
    time.sleep(0.15)
    assert not hold.held(time.monotonic())  # the signal is interrupted
    assert not after(0, True) and not after(0.02, True)  # back again, but never released
    assert not after(0, False)
    assert after(0, True)


def test_a_pedal_that_is_stuck_at_the_start_moves_nothing(spy):
    file, log = spy()
    with TeleopSession(with_pedal(file, held_s=[[0.0, 1e9]]), enable_motion=True) as session:
        end = time.monotonic() + 1
        while time.monotonic() < end:
            snapshot = session.control.snapshot()
            assert snapshot is not None and snapshot["state"] == State.IDLE
            time.sleep(0.02)
        assert snapshot["reason"] == Reason.HELD_TOO_EARLY and not snapshot["hold"]
    assert "servo_start" not in log()


def test_pedal_that_stops_answering_counts_as_released(spy):
    file, events = spy()
    with TeleopSession(with_pedal(file, hang_after_s=0.5), enable_motion=True) as session:
        assert wait_for(lambda: "servo_send" in events())
        assert wait_for(lambda: "servo_end" in events(), 2)
        assert session.control.snapshot()["reason"] == Reason.RELEASED


def test_a_pedal_that_keeps_its_last_value_counts_as_released(spy):
    """Its own reader hangs, but `read` still answers at once with "pressed"."""
    file, events = spy()
    config = with_pedal(file, freeze_after_s=0.5)
    with TeleopSession(config, enable_motion=True) as session:
        assert wait_for(lambda: "servo_send" in events())
        assert wait_for(lambda: "servo_end" in events(), 2)
        assert session.control.snapshot()["reason"] == Reason.RELEASED


def test_an_old_answer_of_the_pedal_never_counts():
    button = MockButton()
    button.clock = lambda: time.monotonic() - 0.2
    hold = HoldInput(button, max_age_s=0.1)
    for button.down in (False, True, True):
        hold._read()
        assert not hold.held(time.monotonic())


def test_an_answer_that_is_older_than_the_last_one_presses_nothing():
    """A driver with a buffer gives "pressed" from before the release, but after it."""
    button, base = MockButton(), time.monotonic() - 0.05
    hold = HoldInput(button, max_age_s=0.1)

    def reads(at: float, down: bool) -> bool:
        button.clock, button.down = lambda: base + at, down
        hold._read()
        hold.held(base + at)  # a release is told once, so the next look says what is left of it
        return hold.held(base + at)

    assert not reads(0.00, False) and reads(0.01, True)
    assert not reads(0.03, False) and not reads(0.02, True)
    assert reads(0.04, True)


def test_the_thread_of_the_gripper_does_not_pretend_that_somebody_looks(monkeypatch):
    """It would go on while the rest of the program hangs, and the FR5 would never stop."""
    looked = []
    control = SimpleNamespace(peek=lambda: looked.append("peek"), snapshot=lambda: 1 / 0)
    session = object.__new__(TeleopSession)
    session.control, session._gripper_input = control, object()
    session._replay_gripper()
    assert looked == ["peek"]


def test_a_pedal_that_is_seen_released_at_this_very_moment_does_not_count_as_held():
    """Its last sign of life is too old. Between two lines of `held`, the thread sees a release."""
    button = MockButton()
    hold = HoldInput(button, max_age_s=0.1)
    for button.down in (False, True):
        hold._read()
        hold.held(time.monotonic())
    assert hold.held(time.monotonic())

    class Interrupted(HoldInput):
        def __setattr__(self, name, value):
            super().__setattr__(name, True if name == "_was_released" else value)

    hold.__class__ = Interrupted
    assert not hold.held(time.monotonic() + 1)


@pytest.mark.parametrize("clock", [time.time, lambda: float("nan"), lambda: float("inf")])
def test_a_pedal_with_the_wrong_clock_never_counts(clock):
    """With such a time, a silent pedal would count as pressed for ever."""
    button = MockButton()
    button.clock = clock
    hold = HoldInput(button, max_age_s=0.1)
    for button.down in (False, True, True):
        with pytest.raises(DriverError, match="monotonic"):
            hold._read()
        assert not hold.held(time.monotonic())


def test_a_pedal_that_uses_the_wrong_clock_later_stops_the_arm(spy):
    """The whole program. The pedal falls silent while it is pressed, and its times are wrong."""
    file, events = spy()
    with TeleopSession(with_pedal(file, wrong_clock_after_s=0.6), enable_motion=True) as session:
        assert wait_for(lambda: "servo_send" in events())
        assert wait_for(lambda: session.problem() is not None)
        assert "monotonic" in session.problem()
        order(events(), "servo_send", "servo_end", "close")


def test_unplugged_pedal_stops_the_arm_and_ends_the_session(spy):
    file, events = spy()
    with TeleopSession(with_pedal(file, fail_after_s=0.5), enable_motion=True) as session:
        assert wait_for(lambda: session.problem() is not None)
        assert "pedal unplugged" in session.problem()
        order(events(), "servo_send", "servo_end", "close")
        assert "stop" not in events()  # it slowed down normally


# --- gripper ------------------------------------------------------------------------------------


def test_gripper_toggle_acts_once_per_press():
    control = GripperControl(MockGripper(travel_s=1e-6), "toggle")
    for pressed in (False, True, True, True, False):
        control.update(pressed)
    assert control.command == 0.0
    for pressed in (True, False):
        control.update(pressed)
    assert control.command == 1.0


def test_gripper_momentary():
    gripper = MockGripper()
    control = GripperControl(gripper, "momentary")
    for pressed in (False, True, True, False):
        control.update(pressed)
    assert gripper.commands == [0.0, 1.0]


def test_continuous_gripper_follows_an_analogue_input():
    gripper = MockGripper()
    control = GripperControl(gripper, "proportional", continuous=True)
    for value in (1.0, 0.7, 0.696, 0.3, 0.004, 0.0, 1.0):
        control.update(value)
        # What is recorded is what the gripper was told, not what the hand asked for.
        assert control.command == (gripper.commands or [1.0])[-1]
    assert gripper.commands == [0.7, 0.3, 0.004, 0.0, 1.0]


@pytest.mark.parametrize(
    ("behaviour", "at_rest", "use"),
    [("toggle", 0.0, 1.0), ("momentary", 0.0, 1.0), ("proportional", 1.0, 0.2)],
)
@pytest.mark.parametrize("has_sensor", [True, False])
@pytest.mark.parametrize("continuous", [True, False])
def test_the_gripper_keeps_still_until_its_input_is_used(
    behaviour, at_rest, use, has_sensor, continuous
):
    """It may hold something when the program starts."""
    gripper = MockGripper(has_sensor=has_sensor)
    gripper._from = gripper._goal = 0.0  # closed
    control = GripperControl(gripper, behaviour, continuous)
    assert control.known is has_sensor
    for _ in range(50):
        control.update(at_rest)
    assert gripper.commands == []
    assert not has_sensor or control.command == 0.0
    control.update(use)
    assert len(gripper.commands) == (0 if has_sensor and behaviour != "toggle" else 1) + (
        1 if has_sensor and continuous and behaviour == "proportional" else 0
    )
    control.update(at_rest)
    control.update(use)
    assert gripper.commands and control.known


@pytest.mark.parametrize(
    ("behaviour", "values", "commands"),
    [
        ("toggle", (1.0, 1.0, 0.0, 0.0), []),  # held since before the start, then released
        ("toggle", (1.0, 0.0, 1.0), [0.0]),
        ("proportional", (0.5, 0.56, 0.44, 0.59), []),  # between "close" and "open"
        ("proportional", (0.5, 0.56, 0.61), [1.0]),
    ],
)
def test_a_gripper_without_a_sensor_never_drops_what_it_holds(behaviour, values, commands):
    """The program does not know that it is closed. Its guess must not become a command."""
    gripper = MockGripper(has_sensor=False)
    control = GripperControl(gripper, behaviour)
    for value in values:
        control.update(value)
    assert gripper.commands == commands and control.known is bool(commands)


@pytest.mark.parametrize("value", [None, "text", float("nan")])
def test_a_pedal_with_a_time_that_is_no_number_is_a_driver_error(value):
    button = MockButton()
    button.read = lambda: ButtonSample(True, value)  # type: ignore[method-assign, arg-type]
    with pytest.raises(DriverError, match="the pedal"):
        read_pedal(button)
    button.read = lambda: None  # type: ignore[method-assign, assignment, return-value]
    with pytest.raises(DriverError, match="the pedal does not answer"):
        read_pedal(button)


@pytest.mark.parametrize("value", ["0", "False", -1, 1, 0, None, float("nan"), [False]])
def test_only_true_and_false_say_whether_the_pedal_is_pressed(value):
    """Python takes the text "0" for true, and so it would do with most mistakes in a driver."""
    button = MockButton()
    button.read = lambda: ButtonSample(value, time.monotonic())  # type: ignore[method-assign]
    with pytest.raises(DriverError, match="not True or False"):
        read_pedal(button)
    for right in (True, False, np.True_, np.False_):
        button.read = lambda now=right: ButtonSample(now, time.monotonic())  # type: ignore[method-assign, misc]
        assert read_pedal(button).pressed is bool(right)


@pytest.mark.parametrize(
    ("fault", "text"),
    [("freeze_after_s", "no sign of life"), ("wrong_clock_after_s", r"time\.monotonic")],
)
def test_a_gripper_button_is_trusted_no_more_than_the_pedal(spy, fault, text):
    """It goes silent while it is pressed. The gripper keeps what it has, and the session ends."""
    file, events = spy()
    options = {"held_s": [[0.3, 1e9]], fault: 0.6}
    config = load_config(file)
    button = replace(config.inputs.gripper, driver="spy:SpyButton", options=options)
    config = replace(config, inputs=replace(config.inputs, gripper=button))
    with TeleopSession(config, enable_motion=True) as session:
        assert wait_for(lambda: session.problem() is not None, 5)
        assert re.search(f"gripper button.*{text}", session.problem())
    assert [e for e in events() if e.startswith("gripper")] == ["gripper 0"]


def test_a_gripper_button_that_hiccups_changes_nothing(monkeypatch):
    """Its last sign of life is old, but not old enough for a broken one."""
    config = with_mocks(load_config())
    gripper, button = MockGripper(), MockButton()
    monkeypatch.setattr("vla_fr5.drivers.make_gripper", lambda *_: gripper)
    monkeypatch.setattr("vla_fr5.drivers.make_gripper_input", lambda *_: button)
    with TeleopSession(config, enable_motion=False) as session:
        time.sleep(0.1)
        button.clock = lambda: time.monotonic() - 0.4
        button.down = True
        time.sleep(0.2)
        assert gripper.commands == [] and session.problem() is None
        button.clock = time.monotonic
        assert wait_for(lambda: gripper.commands, 1)


def test_a_model_or_a_recording_moves_the_gripper_at_once():
    gripper = MockGripper(has_sensor=False)
    control = GripperControl(gripper, "proportional", at_once=True)
    control.update(1.0)
    assert gripper.commands == [1.0]


class SlowGripper(MockGripper):
    """Answers a command only when it has finished moving, as some makers' software does."""

    def command(self, opening):
        super().command(opening)
        time.sleep(self.travel_s)


class OpenSlowGripper(SlowGripper):
    can_read_while_moving = True


def test_a_slow_gripper_is_recorded_when_it_gets_its_command_and_not_when_it_is_done():
    gripper = SlowGripper(travel_s=0.4)
    control = GripperControl(gripper, "toggle")
    control.update(0)
    began = time.monotonic()
    thread = threading.Thread(target=control.update, args=(1,))
    thread.start()
    time.sleep(0.1)
    now = time.monotonic()
    assert control.command == 0.0 and now - began < 0.3
    assert control.age_s(now) > 0.05  # nobody measures it meanwhile, and that can be seen
    thread.join()


@pytest.mark.parametrize("kind", ["SlowGripper", "OpenSlowGripper"])
def test_a_gripper_that_can_be_read_while_moving_is_measured_all_the_time(kind, monkeypatch):
    gripper = globals()[kind](travel_s=0.4)
    monkeypatch.setattr("vla_fr5.drivers.make_gripper", lambda *_: gripper)
    with TeleopSession(with_mocks(load_config()), enable_motion=True) as session:
        assert wait_for(lambda: gripper.commands, 5)
        ages, states = [], []
        end = time.monotonic() + 0.4
        while time.monotonic() < end:
            ages.append(session.gripper.age_s(time.monotonic()))
            states.append(session.gripper.state)
            time.sleep(0.01)
    assert (max(ages) < 0.1) is (kind == "OpenSlowGripper")
    assert (len(set(states)) > 10) is (kind == "OpenSlowGripper")


def test_open_close_gripper_on_an_analogue_input_does_not_flicker():
    gripper = MockGripper()
    control = GripperControl(gripper, "proportional")
    for value in (0.9, 0.55, 0.45, 0.39, 0.45, 0.55, 0.41, 0.59, 0.61, 0.5):
        control.update(value)
    assert gripper.commands == [0.0, 1.0]


@pytest.mark.parametrize("behaviour", ["toggle", "momentary"])
def test_a_button_can_drive_a_continuous_gripper(behaviour):
    gripper = MockGripper()
    control = GripperControl(gripper, behaviour, continuous=True)
    for pressed in (False, True, True, False):
        control.update(pressed)
    assert gripper.commands[0] == 0.0 and set(gripper.commands) <= {0.0, 1.0}


@pytest.mark.parametrize("value", [float("nan"), -0.01, 1.01])
def test_impossible_gripper_input_never_reaches_the_gripper(value):
    gripper = MockGripper()
    control = GripperControl(gripper, "proportional", continuous=True)
    with pytest.raises(DriverError, match="between 0 and 1"):
        control.update(value)
    assert gripper.commands == []


def test_session_with_a_continuous_gripper():
    config = with_mocks(
        load_config(overrides=["gripper.type=continuous", "inputs.gripper.behaviour=proportional"])
    )
    seen = set()
    with TeleopSession(config, enable_motion=True) as session:
        end = time.monotonic() + 2.5
        while time.monotonic() < end:
            seen.add(round(session.gripper.command, 2))
            time.sleep(0.01)
        assert session.problem() is None
    assert len(seen) > 30 and min(seen) < 0.05 and max(seen) > 0.95


def test_gripper_without_a_sensor_reports_its_last_command():
    gripper = MockGripper(has_sensor=False)
    control = GripperControl(gripper, "toggle")
    assert not control.has_sensor
    assert not control.known  # nobody can say whether it is open
    control.update(False)
    assert gripper.commands == []
    control.update(True)
    assert gripper.commands == [0.0] and control.state == 0.0 and control.known


class HangingGripper(MockGripper):
    """Its connection hangs during a command."""

    def __init__(self, can_read=False) -> None:
        super().__init__()
        self.can_read_while_moving = can_read
        self.free, self.closed_by, self.inside = threading.Event(), None, False

    def command(self, opening):
        self.inside = True
        self.free.wait(20)
        self.inside = False

    def close(self):
        assert not self.inside, "closed in the middle of a call"
        self.closed_by = threading.current_thread().name


@pytest.mark.parametrize("can_read", [False, True])
def test_a_gripper_that_hangs_is_reported_and_never_closed_meanwhile(monkeypatch, can_read):
    gripper = HangingGripper(can_read)
    monkeypatch.setattr("vla_fr5.drivers.make_gripper", lambda *_: gripper)
    monkeypatch.setattr("vla_fr5.session.SILENT_GRIPPER_S", 0.5)
    with TeleopSession(with_mocks(load_config()), False, lambda _: 0.0) as session:
        assert wait_for(lambda: gripper.inside)
        assert session.problem() is None
        assert wait_for(lambda: session.problem() is not None, 3)
        assert "gripper has not answered" in session.problem()
    assert gripper.closed_by is None
    gripper.free.set()
    assert wait_for(lambda: gripper.closed_by is not None)
    assert "gripper" in gripper.closed_by  # by its own thread, after the call


def test_a_gripper_that_works_is_closed_with_the_session(monkeypatch):
    gripper = HangingGripper(True)
    gripper.free.set()
    monkeypatch.setattr("vla_fr5.drivers.make_gripper", lambda *_: gripper)
    with TeleopSession(with_mocks(load_config()), False, lambda _: 0.0):
        assert gripper.closed_by is None
    assert gripper.closed_by is not None
