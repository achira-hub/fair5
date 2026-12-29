"""The real SDKs against the makers' own controller software: URSim (UR3) and SimMachine (FR5).

Runs only inside the sealed container network that `sim/controllers.sh` sets up. The simulated FR5
has the same factory address as a real one, so these tests must never run anywhere else.
"""

from __future__ import annotations

import fcntl
import io
import os
import pickle
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import xmlrpc.client
from collections import Counter
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

if os.environ.get("VLA_FR5_SEALED_NETWORK") != "1" or not Path("/.dockerenv").exists():
    pytest.skip("needs sim/controllers.sh", allow_module_level=True)

from operator_keys import Operator
from pedal import Student
from relay import Relay

from vla_fr5 import record, run_model, store
from vla_fr5.calibrate import run_calibrate
from vla_fr5.cli import main
from vla_fr5.config import load_config
from vla_fr5.controller import Reason, State
from vla_fr5.episodes import Episode, Recording
from vla_fr5.fr5 import Fr5Follower
from vla_fr5.interfaces import DriverError
from vla_fr5.kinematics import flange_pose, identify
from vla_fr5.loop import wait_until
from vla_fr5.process import ControlProcess
from vla_fr5.replay import run_replay
from vla_fr5.ur3 import Ur3Freedrive, Ur3Leader

UR3, FR5 = "192.168.58.10", "192.168.58.2"
FIRMWARE = os.environ.get("FR5_FIRMWARE", "3.8.3")
OTHER = "3.7.8" if FIRMWARE == "3.8.3" else "3.8.3"
SDK, WRONG_SDK = (f"third_party/fairino_sdk_{v}/linux" for v in (FIRMWARE, OTHER))
READY = np.array([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
FREEDRIVE_BIT = 4
NORMAL, PROTECTIVE_STOP = 1, 3


def wait_for(condition, timeout_s=5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def pendant(*commands: str) -> None:
    """Press buttons on the simulated UR3 pendant, through its dashboard server."""
    with socket.create_connection((UR3, 29999), 3) as s:
        s.settimeout(5)
        s.recv(999)
        for command in commands:
            s.sendall(f"{command}\n".encode())
            s.recv(999)


@pytest.fixture
def relay_to():
    """Makes relays, and removes them after the test."""
    relays = []

    def make(robot: str, *ports: int) -> tuple[str, Relay]:
        here = {UR3: "127.0.0.2", FR5: "127.0.0.3"}[robot]
        relays.append(Relay(here, robot, ports))
        return here, relays[-1]

    yield make
    for relay in relays:
        relay.cut()


@pytest.fixture(scope="module")
def ur():
    """A second, read-only look at the UR3, independent of the driver being tested."""
    from rtde_receive import RTDEReceiveInterface

    rx = RTDEReceiveInterface(UR3)
    yield rx
    rx.disconnect()


@pytest.fixture(scope="module")
def robots() -> dict[str, str]:
    """What both robots say they are, as the hardware tests write it down."""
    follower = Fr5Follower(FR5, SDK)
    follower.connect()
    try:
        return {"UR3": Ur3Leader(UR3).version(), "FR5": follower.version()}
    finally:
        follower.close()


@pytest.fixture(autouse=True)
def _no_lock_for_simulated_robots(monkeypatch, robots):
    """Only here, inside the sealed network. The real FR5 stays locked."""
    monkeypatch.setattr("vla_fr5.drivers.check_motion_lock", lambda *_: None)
    monkeypatch.setattr("vla_fr5.gate.tested_robots", lambda: robots)


@pytest.fixture(autouse=True)
def _unlock_ur3(ur):
    yield
    if not ur.isConnected():  # a test has pulled the cable. Old values would hide what follows.
        assert ur.reconnect()
    before = ur.getTimestamp()
    assert wait_for(lambda: ur.getTimestamp() > before), "the second look at the UR3 is frozen"
    if ur.getSafetyMode() == PROTECTIVE_STOP:
        time.sleep(5.2)  # the UR3 refuses to unlock earlier
        pendant("close safety popup", "unlock protective stop", "close popup")
        assert wait_for(lambda: ur.getSafetyMode() == NORMAL)


class Fr5Bench:
    """Looks after the simulated FR5 through its command port.

    The status port serves one program at a time, and that has to be the driver being tested.
    """

    def __init__(self) -> None:
        self._robot: Any = xmlrpc.client.ServerProxy(f"http://{FR5}:20003")

    def q_deg(self) -> np.ndarray:
        error, *q = self._robot.GetActualJointPosDegree(1)
        assert error == 0
        return np.array(q)

    def enable(self, on: bool) -> None:
        assert self._robot.RobotEnable(int(on)) == 0

    def go_to(self, goal: np.ndarray, speed=30.0) -> None:
        self._robot.ResetAllError()
        q = self.q_deg()
        steps = int(np.max(np.abs(goal - q)) / speed / 0.008) + 1
        assert self._robot.ServoMoveStart() == 0
        due = time.monotonic()
        for k in range(1, steps + 1):
            step = (q + (goal - q) * k / steps).tolist()
            values = [0.0, 0.0, 0.008, 0.0, 0.0] + [0] * (FIRMWARE >= "3.8")
            assert self._robot.ServoJ(step, [0.0] * 4, *values) == 0
            due += 0.008
            wait_until(due)
        assert wait_for(lambda: np.max(np.abs(self.q_deg() - goal)) < 0.01)
        assert self._robot.ServoMoveEnd() == 0

    def rests(self, after_s=0.3) -> bool:
        time.sleep(after_s)
        before = self.q_deg()
        time.sleep(0.3)
        return np.max(np.abs(self.q_deg() - before)) < 0.001


@pytest.fixture
def bench():
    """The simulated FR5, brought back to a clean state in the start pose."""
    bench = Fr5Bench()
    bench.enable(True)
    time.sleep(0.5)
    bench.go_to(READY)
    return bench


@pytest.fixture
def fr5(bench):
    robot = Fr5Follower(FR5, SDK)
    robot.connect()
    yield robot
    robot.close()


# --- UR3 driver ---------------------------------------------------------------------------------


def test_ur3_readings_are_fresh():
    leader = Ur3Leader(UR3)
    leader.connect()
    ages, times = [], set()
    for _ in range(400):
        time.sleep(0.005)
        sample = leader.read()
        assert sample.ok and np.isfinite(sample.q_rad).all()
        ages.append(time.monotonic() - sample.t)
        times.add(sample.t)
    leader.close()
    assert len(times) > 150  # real speed is 125 a second; the emulated controller is slower
    assert np.percentile(ages, 99) < 0.03


def test_ur3_silence_is_seen_as_age_and_a_closed_line_as_an_error(relay_to):
    address, relay = relay_to(UR3, 30004)
    leader = Ur3Leader(address)
    leader.connect()
    time.sleep(0.2)
    assert time.monotonic() - leader.read().t < 0.05
    relay.stall()
    time.sleep(0.2)
    assert time.monotonic() - leader.read().t > 0.15
    relay.cut()

    def lost():
        try:
            leader.read()
        except DriverError:
            return True
        return False

    assert wait_for(lost)
    leader.close()


def test_freedrive_starts_and_ends_cleanly(ur):
    freedrive = Ur3Freedrive(UR3, payload_kg=0.5)
    freedrive.connect()
    freedrive.start()
    for _ in range(50):
        freedrive.keep_alive()
        time.sleep(0.04)
    assert ur.getRobotStatus() & FREEDRIVE_BIT
    freedrive.end()
    freedrive.end()  # safe to repeat
    freedrive.close()
    time.sleep(0.6)  # longer than the watchdog
    assert not ur.getRobotStatus() & FREEDRIVE_BIT
    assert ur.getSafetyMode() == NORMAL


def test_ur3_that_is_no_longer_loose_is_reported_although_its_program_runs(ur):
    """As after a reconnection of the library: the program is there, but not hand-guiding."""
    freedrive = Ur3Freedrive(UR3)
    freedrive.connect()
    freedrive.start()
    freedrive.keep_alive()
    freedrive._rc.endTeachMode()
    freedrive._rc.kickWatchdog()
    assert wait_for(lambda: not ur.getRobotStatus() & FREEDRIVE_BIT, 0.15)
    with pytest.raises(DriverError, match="left freedrive"):
        for _ in range(5):
            freedrive.keep_alive()
            time.sleep(0.04)
    assert freedrive._rc.isProgramRunning()
    freedrive.end()
    freedrive.close()


def test_ur3_tells_which_weight_it_expects(ur):
    leader = Ur3Leader(UR3)
    leader.connect()
    assert "weight of" in leader.details()
    leader.close()


def test_ur3_locks_itself_when_the_program_goes_silent(ur):
    freedrive = Ur3Freedrive(UR3)
    freedrive.connect()
    freedrive.start()  # returns only when the UR3 says that it is loose
    # This second connection may show it a little later. Looking too early once failed this test.
    assert wait_for(lambda: ur.getRobotStatus() & FREEDRIVE_BIT, 0.15)
    silent_since = time.monotonic()
    assert wait_for(lambda: not ur.getRobotStatus() & FREEDRIVE_BIT, 2)
    assert time.monotonic() - silent_since < 0.6
    assert ur.getSafetyMode() == PROTECTIVE_STOP
    with pytest.raises(DriverError, match="protective stop"):
        freedrive.keep_alive()
    freedrive.end()
    freedrive.close()


# --- FR5 driver ---------------------------------------------------------------------------------


def test_fr5_limits_and_kinematics_agree_with_the_controller(fr5):
    generation = identify(fr5.flange_mm)
    assert generation == {"3.7.8": "V5.0", "3.8.3": "V6.0"}[FIRMWARE]
    low, high = fr5.joint_limits_deg()
    np.testing.assert_array_equal(low, [-175, -265, -160, -265, -175, -175])
    np.testing.assert_array_equal(high, [175, 85, 160, 85, 175, 175])
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.uniform(low, high)
        wanted = fr5.flange_mm(q)
        np.testing.assert_allclose(flange_pose(q, generation)[:3, 3], wanted, atol=0.01)


def test_fr5_readings_are_fresh(fr5):
    ages = []
    for _ in range(400):
        time.sleep(0.005)
        ages.append(time.monotonic() - fr5.read().t)
    assert np.percentile(ages, 99) < 0.03


def test_fr5_connection_survives_a_program_that_is_busy_elsewhere(fr5):
    """The FR5 drops a client that reads nothing for about 2 s."""
    time.sleep(6)
    assert time.monotonic() - fr5.read().t < 0.03


def test_fr5_with_an_sdk_for_other_firmware_is_refused():
    code = f"from vla_fr5.fr5 import Fr5Follower; Fr5Follower({FR5!r}, {WRONG_SDK!r}).connect()"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert f"the SDK is for Robot:V{OTHER}" in out.stderr


def test_fr5_absent_is_reported_quickly():
    began = time.monotonic()
    with pytest.raises(DriverError, match=r"nothing answers|port 20003 is closed"):
        Fr5Follower("127.0.0.9", SDK).connect()
    assert time.monotonic() - began < 6


def test_fr5_busy_with_another_program_is_explained(fr5):
    with pytest.raises(DriverError, match="one program at a time"):
        Fr5Follower(FR5, SDK).connect()


def test_fr5_damaged_packets_never_become_joint_angles(bench, relay_to):
    """The SDK itself answers a damaged packet by setting J1 to J3 to zero."""
    address, relay = relay_to(FR5, 20003, 20004)
    robot = Fr5Follower(address, SDK)
    robot.connect()
    relay.damage()
    bench.go_to(READY + 5)  # J1 is then not zero either
    arrived = time.monotonic()
    while (now := time.monotonic()) < arrived + 2:
        sample = robot.read()
        moved = sample.q_deg - READY
        # All joints turn by the same angle, so any other pattern is a wrong reading. The arm may
        # still be on its last degree at first, because damaged packets make the reading older.
        assert np.ptp(moved) < 0.1 and -0.1 < moved[0] < 5.1, moved
        if sample.t > arrived + 0.1:
            np.testing.assert_allclose(moved, 5, atol=0.1)
        assert now - sample.t < 0.1
        time.sleep(0.001)
    assert sample.t > arrived + 1.5
    assert relay.damaged.value > 50
    robot.close()


def test_fr5_send_gives_up_quickly_when_the_line_is_silent(bench, relay_to):
    address, relay = relay_to(FR5, 20003, 20004)
    robot = Fr5Follower(address, SDK)
    robot.connect()
    robot.servo_start(0.008)
    robot.servo_send(READY)
    relay.stall()
    began = time.monotonic()
    with pytest.raises(DriverError, match="no answer"):
        robot.servo_send(READY)
    assert time.monotonic() - began < 0.06
    robot.close()


def test_after_one_late_command_the_fr5_brakes_by_itself(fr5):
    """So the jerk does not come from this program, which then begins again from a standstill."""
    dt, speed, accel = 0.008, 15.0, 50.0

    def swing(way: int, begin_again: bool) -> tuple[float, float]:
        """J1 turns, and one command comes 9 ms late. Returns the slowest speed after that, and the
        largest change of speed between two packets."""
        start = fr5.read().q_deg.copy()
        packets: dict[int, tuple[float, float]] = {}
        v = pos = 0.0
        fr5.servo_start(dt)
        due = began = time.monotonic()
        for i in range(125):
            if i == 55:
                due += 0.009
                v = 0.0 if begin_again else v
                began = due
            v += np.clip((speed if i < 80 else 0.0) - v, -accel * dt, accel * dt)
            pos += v * dt
            while time.monotonic() < due:
                if newest := fr5._status.newest():
                    packets[newest[0].frame_cnt] = (newest[1], way * newest[0].actual_qd[0])
                time.sleep(0.0003)
            fr5.servo_send(start + [way * pos, 0, 0, 0, 0, 0])
            due += dt
        time.sleep(0.1)
        fr5.servo_end()
        rows = np.array(list(packets.values()))
        near = rows[(rows[:, 0] > began - 0.02) & (rows[:, 0] < began + 0.12), 1]
        return near.min(), np.abs(np.diff(near)).max()

    tries = [(swing(1, True), swing(-1, False)) for _ in range(3)]
    again, kept = np.median(np.array(tries), axis=0)
    assert again[0] < 2 and kept[0] < 10, tries  # of 15 deg/s
    assert again[1] < 1.1 * speed and kept[1] > 0.4 * speed, tries


def test_fr5_that_moves_for_another_program_is_seen_as_busy(bench, fr5):
    time.sleep(0.3)
    assert not fr5.read().busy
    other = threading.Thread(target=Fr5Bench().go_to, args=(READY + [8, 0, 0, 0, 0, 0], 10))
    other.start()
    time.sleep(0.4)
    assert fr5.read().busy
    other.join()
    assert wait_for(lambda: not fr5.read().busy, 2)
    bench.go_to(READY)


def pull_the_cable(out: bool) -> None:
    """Of this container: its network interface goes down, or up again."""
    ask, tell, up = 0x8913, 0x8914, 1  # SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        answer = fcntl.ioctl(s, ask, struct.pack("16sH14x", b"eth0", 0))
        flags = struct.unpack("16sH", answer[:18])[1]
        flags = flags & ~up if out else flags | up
        fcntl.ioctl(s, tell, struct.pack("16sH14x", b"eth0", flags))


def test_a_command_from_before_a_pulled_cable_never_arrives_later(bench):
    """Linux keeps it, and used to deliver it when the cable was back. The FR5 then jumped by 3
    degrees, outside servo mode and with nobody holding the pedal."""
    robot = Fr5Follower(FR5, SDK)
    robot.connect()
    robot.servo_start(0.008)
    for _ in range(20):
        robot.servo_send(READY)
        time.sleep(0.008)
    pull_the_cable(out=True)
    try:
        with pytest.raises(DriverError, match="no answer"):
            robot.servo_send(READY + [3, 0, 0, 0, 0, 0])
        robot.close()
        time.sleep(1)
    finally:
        pull_the_cable(out=False)
    for _ in range(6):
        time.sleep(1)
        assert np.max(np.abs(Fr5Bench().q_deg() - READY)) < 0.01


# --- the commands that only read ----------------------------------------------------------------

NO_TABLE = {  # The real FR5 needs one. These poses are far below it.
    "workspace.enabled": True,
    "workspace.min_mm": [-2000.0, -2000.0, -2000.0],
    "workspace.max_mm": [2000.0, 2000.0, 2000.0],
    "workspace.min_tool_height_mm": -1000.0,
    "workspace.no_tool": True,
}
ARMS = [f"leader.ip={UR3}", f"follower.ip={FR5}", f"follower.options.sdk_path={SDK}"]
ARMS += ["leader.payload_kg=0"]
ARMS += [f"{name}={value}" for name, value in NO_TABLE.items()]


def move_ur3(q_deg: np.ndarray) -> None:
    """In a process of its own: connecting freezes every thread of the process that does it."""
    code = (
        "import sys, numpy as np; from rtde_control import RTDEControlInterface as R; "
        "r = R(sys.argv[1]); r.moveJ(np.radians([float(x) for x in sys.argv[2:]]).tolist(), 1, 1); "
        "r.stopScript()"
    )
    subprocess.run([sys.executable, "-c", code, UR3, *map(str, q_deg)], check=True)


def test_check_command(bench, capsys):
    before = bench.q_deg()
    settings = [x for setting in ARMS for x in ("--set", setting)]
    code = main(["check", "--seconds", "4", *settings])
    text = capsys.readouterr().out
    print(text)
    assert code == 0 and "FAIL" not in text
    assert "UR3, PolyScope" in text and f"firmware V{FIRMWARE}".lower() in text.lower()
    np.testing.assert_array_equal(bench.q_deg(), before)


def test_calibrate_command(bench, tmp_path):
    """The simulated operator turns J1 and J5 of the FR5 the other way, and aims by eye."""
    sign = np.array([-1, 1, 1, 1, -1, 1])
    turn = np.array([30, -25, -30, 35, 30, -28])
    poses = {"Pose 1": READY + [10, 0, 0, 0, 0, 10], "Pose 2": READY + [10, 0, 0, 0, 0, 10] + turn}
    asked, questions = [], []
    offset = np.array([0, 0, 0, 0, -180, 0])

    def ask(text: str) -> str:
        if "Save" in text:
            return "y"
        if "checked" in text:  # two joints are unusual, and the program asks about them
            questions.append(text)
            return "checked"
        asked.append(text)  # the same pose again, if an arm was not still yet
        assert len(asked) < 6, asked
        pose = next(poses[name] for name in poses if name in text)
        move_ur3(pose)
        bench.go_to(sign * pose + offset + [2, -3, 1, 4, -2, 3])
        return ""

    file = tmp_path / "calibration.yaml"
    assert run_calibrate(load_config(None, ARMS), file, ask=ask)
    assert len(questions) == 1
    mapping = load_config(None, ARMS, file).mapping
    assert mapping.sign == tuple(sign)
    assert mapping.offset_deg == tuple(offset)


def test_dry_run_teleop_command(bench, ur):
    """The last step of Phase 3, ended with Ctrl+C: freedrive is on, and the FR5 stays still."""
    move_ur3(READY)
    before = bench.q_deg()
    pedal = ["inputs.hold.driver=pedal:TimedPedal", "inputs.hold.options.held_s=[[0.5, 1000]]"]
    settings = [x for setting in ARMS + pedal for x in ("--set", setting)]
    # Nobody has done the tests on the page here, which have to come before the UR3 becomes loose.
    code = "import sys; from vla_fr5 import cli, gate; gate.check_loose = lambda *_: None; "
    code += "sys.exit(cli.main(sys.argv[1:]))"
    program = subprocess.Popen(
        [sys.executable, "-c", code, "teleop", *settings],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        time.sleep(3)
        assert not ur.getRobotStatus() & FREEDRIVE_BIT  # nobody has said yet that they hold it
        assert program.stdin
        program.stdin.write("\n")
        program.stdin.flush()
        assert wait_for(lambda: ur.getRobotStatus() & FREEDRIVE_BIT, 20)
        time.sleep(4)
        assert ur.getRobotStatus() & FREEDRIVE_BIT
    finally:
        program.send_signal(signal.SIGINT)
        text, _ = program.communicate(timeout=15)
        print(text)
    assert program.returncode == 0, text
    assert "Dry run: the FR5 will not move." in text and "FOLLOWING" in text
    np.testing.assert_array_equal(bench.q_deg(), before)
    assert wait_for(lambda: not ur.getRobotStatus() & FREEDRIVE_BIT)
    time.sleep(0.5)
    assert ur.getSafetyMode() == NORMAL


# --- the whole control process, moving the simulated FR5 ----------------------------------------


def ready_hand(size_deg: float) -> subprocess.Popen[str]:
    script = Path(__file__).with_name("hand.py")
    command = [sys.executable, str(script), UR3, "60", str(size_deg)]
    hand = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    if hand.stdout and hand.stdout.readline() == "ready\n":
        return hand
    stop_hand(hand)
    raise AssertionError("the UR3 did not get ready")


def start_moving(hand: subprocess.Popen[str]) -> None:
    assert hand.stdin
    hand.stdin.write("\n")
    hand.stdin.flush()


def stop_hand(hand: subprocess.Popen[str]) -> None:
    hand.send_signal(signal.SIGTERM)
    hand.wait()
    pendant("stop")


class Teleop:
    def __init__(self, hold_s=((0.5, 1e9),), size_deg=8.0, **settings) -> None:
        base = {
            "leader.ip": UR3,
            "leader.freedrive_driver": "mock",  # the UR3 runs one program, and `hand.py` is it
            "follower.ip": FR5,
            "follower.options.sdk_path": SDK,
            "inputs.hold.driver": "pedal:TimedPedal",
            "inputs.hold.options.held_s": [list(x) for x in hold_s],
            "motion.max_speed_deg_s": 20.0,
            "mapping.calibrated": "for this test",
            **NO_TABLE,
        }
        base.update({k.replace("__", "."): v for k, v in settings.items()})
        self.config = load_config(None, [f"{k}={v}" for k, v in base.items()])
        self.size_deg = size_deg
        self.rows: list[np.void] = []

    def __enter__(self):
        self.control = ControlProcess(self.config, enable_motion=True)
        self.hand = ready_hand(self.size_deg)
        try:
            self.control.__enter__()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.control.close()
        stop_hand(self.hand)

    def move_hand(self) -> None:
        start_moving(self.hand)

    def watch(self, until, timeout_s=15.0) -> np.void:
        """Collect every snapshot until `until(row)`."""
        deadline = time.monotonic() + timeout_s
        last = -1
        while time.monotonic() < deadline:
            row = self.control.snapshot()
            if row is not None and row["cycle"] != last:
                last = row["cycle"]
                self.rows.append(row.copy())
                if until(row):
                    return row
            time.sleep(0.001)
        raise AssertionError(
            f"timed out: {State(int(row['state'])).name}, {Reason(int(row['reason'])).name}"
        )

    def follow_for(self, seconds: float) -> None:
        self.watch(lambda r: r["state"] == State.FOLLOWING)
        end = time.monotonic() + seconds
        self.watch(lambda r: time.monotonic() > end)
        assert self.rows[-1]["state"] == State.FOLLOWING, Reason(int(self.rows[-1]["reason"])).name

    def column(self, name: str) -> np.ndarray:
        return np.array([r[name] for r in self.rows])


def test_follows_a_moving_ur3(bench):
    with Teleop() as teleop:
        teleop.move_hand()
        teleop.follow_for(12)
        state = teleop.column("state") == State.FOLLOWING
        t, sent = teleop.column("t")[state], teleop.column("command_deg")[state]
        measured, target = teleop.column("follower_deg")[state], teleop.column("target_deg")[state]
        lag = min(np.arange(0, 0.2, 0.002), key=lambda d: tracking(t, sent, measured, d))
        hand_lag = min(np.arange(0, 0.4, 0.002), key=lambda d: tracking(t, target, measured, d))
        span = teleop.rows[-1]["cycle"] - teleop.rows[0]["cycle"]
        rate = span / (teleop.rows[-1]["t"] - teleop.rows[0]["t"])
        print(
            f"\nmoved {np.ptp(measured, axis=0).round(1)} deg, rate {rate:.2f} Hz, late cycles "
            f"{teleop.rows[-1]['missed']}, queue max {teleop.column('queue_len').max()}, "
            f"work p99 {np.percentile(teleop.column('work_s'), 99) * 1e3:.2f} ms, command to robot "
            f"{lag * 1e3:.0f} ms, hand to robot {hand_lag * 1e3:.0f} ms, "
            f"error after lag {tracking(t, sent, measured, lag):.3f} deg"
        )
    assert np.ptp(measured, axis=0).min() > 5
    assert abs(rate - 125) < 1
    assert tracking(t, sent, measured, lag) < 0.1
    assert teleop.control.error() is None


def tracking(t, commanded, measured, delay) -> float:
    """RMS difference when the command is moved `delay` seconds later."""
    use = t > t[0] + 1
    shifted = [np.interp(t[use] - delay, t, commanded[:, j]) for j in range(6)]
    return float(np.sqrt(np.mean((np.array(shifted).T - measured[use]) ** 2)))


class KeptStore:
    """Keeps episodes in memory, because this test computer has no LeRobot."""

    episodes: ClassVar[list[tuple[dict, list[dict]]]] = []

    def __init__(self, root, config, robot_type) -> None:
        self.root, self.saved, self.frames = root, Counter(), []

    steps = property(lambda self: len(self.frames))

    def open(self) -> None: ...

    def close(self) -> None: ...

    def begin_session(self, details, gripper_has_sensor) -> None:
        self.details = details

    def add(self, frame) -> None:
        self.frames.append(frame)

    def discard(self) -> None:
        self.frames = []

    def save(self, note) -> None:
        nice = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
        self.episodes.append(({**note, "robots": self.details, "nice": nice}, self.frames))
        self.frames = []


class After:
    """Becomes true after some seconds, as if somebody pressed Ctrl+C then."""

    def __init__(self, seconds: float) -> None:
        self.end = time.monotonic() + seconds

    def __bool__(self) -> bool:
        return time.monotonic() > self.end


def test_record_and_replay_commands(bench, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(record, "Store", KeptStore)
    settings = {
        "inputs.gripper.driver": "pedal:TimedPedal",
        # Its clock starts some seconds before that of the pedal, so it is pressed again and again.
        "inputs.gripper.options.held_s": [[3.0 * k, 3.0 * k + 0.2] for k in range(1, 12)],
        "gripper.driver": "pedal:SomeGripper",
        "tasks": ["pick it up"],
    }
    for name in ("overhead", "wrist"):
        settings[f"cameras.{name}.driver"] = "pedal:SomeCamera"
        settings[f"cameras.{name}.width"], settings[f"cameras.{name}.height"] = 320, 240
    config = Teleop(hold_s=((2.5, 11.0),), **settings).config
    keys = [("Space: start", "start/stop"), ("starts when", None),
            ("Recording", "hand"), ("Did it succeed", "y"),
            ("Saving in the background", None), ("Space: start", "q")]  # fmt: skip
    text = ""

    def show(new: str) -> None:
        nonlocal text
        text += new

    def key() -> str | None:
        nonlocal text
        if not keys or keys[0][0] not in text:
            return None
        wanted, pressed = keys.pop(0)
        text = text.partition(wanted)[2]
        if pressed == "hand":
            start_moving(hand)
            return None
        return pressed

    hand = ready_hand(size_deg=8.0)
    try:
        code = record.run_record(config, tmp_path, keys=key, show=show)
    finally:
        stop_hand(hand)
    assert code == 0 and not keys, text
    ((note, frames),) = KeptStore.episodes
    if keep := os.environ.get("KEEP_EPISODE"):
        Path(keep).write_bytes(pickle.dumps((note, frames)))
    state = np.degrees([f["observation.state"][:6] for f in frames])
    action = np.degrees([f["action"][:6] for f in frames])
    t = np.arange(len(frames)) / 30
    lag = min(np.arange(0, 0.2, 0.002), key=lambda d: tracking(t, action, state, d))
    ages = {k: np.array([f[k][0] for f in frames]) * 1e3 for k in frames[0] if k.endswith("age_s")}
    print(f"\n{len(frames)} steps, {note}\nstate follows action by {lag * 1e3:.0f} ms, error "
          f"{tracking(t, action, state, lag):.3f} deg")  # fmt: skip
    for name, age in ages.items():
        print(f"{name}: median {np.median(age):.1f} ms, largest {age.max():.1f} ms")
    assert note["ended"] == "Hold-to-run was released." and note["nice"] == 10
    assert "UR3" in note["robots"]["leader"] and note["robots"]["follower"]
    assert 240 < len(frames) < 262  # 8.5 s
    assert np.ptp(state, axis=0).min() > 5
    assert 0 < lag < 0.1 and tracking(t, action, state, lag) < 0.1
    assert {float(f["action"][6]) for f in frames} == {0.0, 1.0}

    # The recorded episode again, at half speed. The pedal is released once on the way.
    def degrees(name):
        rows = np.array([f[name] for f in frames], float)
        rows[:, :6] = np.degrees(rows[:, :6])
        return rows

    times = np.array([f["debug.time_s"][0] for f in frames])
    episode = Episode(0, "pick", 30, degrees("observation.state"), degrees("action"), times)
    recording = Recording(tmp_path, "fr5", [episode])
    held = Teleop(hold_s=((1.0, 7.0), (9.0, 99.0)), **settings).config

    def replay(limit_s: float) -> tuple[int, str]:
        capsys.readouterr()
        code = run_replay(
            held, recording, 0, 0.5, True, lambda: After(limit_s), lambda _: "replay 0"
        )
        text = capsys.readouterr().out
        with capsys.disabled():
            lines = [line.rpartition("\r")[2] for line in text.splitlines()]
            print("\n".join(line for line in lines[-8:] if "late cycles" not in line))
        return code, text

    stood = bench.q_deg()
    code, text = replay(5)  # the FR5 still stands at the end of the episode
    assert code == 1 and "The FR5 is not where the recording goes on" in text
    np.testing.assert_allclose(bench.q_deg(), stood, atol=0.01)

    bench.go_to(episode.action[0, :6])
    began = time.monotonic()
    code, text = replay(40)
    assert code == 0 and "Hold-to-run was released." in text
    assert 2 * episode.duration_s + 2 < time.monotonic() - began < 2 * episode.duration_s + 12
    assert float(text.split("Largest difference from the recording: ")[1].split()[0]) < 1.0
    np.testing.assert_allclose(bench.q_deg(), episode.action[-1, :6], atol=0.5)


# --- a model instead of the UR3 -----------------------------------------------------------------


def run_a_model(folder, monkeypatch, motion: bool, seconds=2.0, slower=1, hold_s=((1.5, 99.0),)):
    """`vla-fr5 run` for one trial. Returns the exit code, the text, and what happened."""
    settings = {
        "gripper.driver": "pedal:SomeGripper",
        "model.driver": "pedal:Student",
        "tasks": ["pick it up"],
    }
    for name in ("overhead", "wrist"):
        settings[f"cameras.{name}.driver"] = "pedal:SomeCamera"
        settings[f"cameras.{name}.width"], settings[f"cameras.{name}.height"] = 320, 240
    config = Teleop(hold_s=hold_s, **settings).config
    keys = Operator(
        ("Space: start", 0, "start/stop"), ("The model runs", seconds, "start/stop"),
        ("Space: start", 0, "q"),
    )  # fmt: skip
    if not motion:
        pass  # a dry run asks for no verdict
    elif hold_s[0][1] < 99:
        keys.script[1] = ("Did it succeed", 1, "y")
    else:
        keys.script.insert(2, ("Did it succeed", 0.5, "y"))
    text, steps = [], []

    def show(new: str) -> None:
        text.append(new)
        keys.show(new)

    step = run_model.Guide.step

    def noted(self, allowed, following, task, s, pictures, gripper):
        target = step(self, allowed, following, task, s, pictures, gripper)
        steps.append((allowed, s["t"], s["follower_deg"].copy(), np.degrees(target), self.opening))
        return target

    monkeypatch.setattr(run_model.Guide, "step", noted)
    code = run_model.run_model(
        config, folder, motion, slower, keys=keys.key, show=show, ask=lambda _: "run"
    )
    return code, "".join(text), [s for s in steps if s[0]]


@pytest.mark.parametrize("slower", [1, 3])
def test_run_command(bench, ur, tmp_path, monkeypatch, capsys, slower):
    """A model that looks at the real FR5 pose repeats the recorded movement in the same time."""
    code, text, steps = run_a_model(tmp_path / "results", monkeypatch, True, 4.5 * slower, slower)
    assert code == 0, text
    t = np.array([s[1] for s in steps])
    measured, targets = (np.array([s[i] for s in steps]) for i in (2, 3))
    j1 = measured[:, 0]
    took = np.ptp(t[(j1 > 1) & (j1 < 19)])
    fine = np.arange(0, 10, 0.001)
    path = Student.recorded(fine)
    expected = np.ptp(fine[(path > 1) & (path < 19)]) * slower
    back = -np.diff(targets[:, 0]).min()
    lag = min(np.arange(0, 0.6, 0.005), key=lambda d: tracking(t, targets, measured, d))
    with capsys.disabled():
        print(f"\n{slower} times slower: {took:.2f} s, expected {expected:.2f} s. Targets step "
              f"back by {back:.2f} deg, the FR5 trails them by {lag * 1e3:.0f} ms")  # fmt: skip
    assert took == pytest.approx(expected, rel=0.1)
    assert back < 0.25
    np.testing.assert_allclose(bench.q_deg(), Student.START + 20 * Student.WAY, atol=0.3)
    assert {s[4] for s in steps} == {None, 0.0, 1.0}
    (trial,) = store.read_lines(tmp_path / "results" / "trials.jsonl")
    assert trial["success"] and trial["waits"] == 0
    assert ur.getRobotMode() == 7 and ur.getSafetyMode() == NORMAL  # the UR3 is not used
    assert bench.rests()


def test_run_command_when_the_pedal_is_released(bench, tmp_path, monkeypatch):
    code, text, steps = run_a_model(
        tmp_path / "results", monkeypatch, True, hold_s=((1.5, 3.5), (3.7, 99.0))
    )
    assert code == 0, text
    (trial,) = store.read_lines(tmp_path / "results" / "trials.jsonl")
    assert trial["ended"] == "Hold-to-run was released."
    stood = bench.q_deg()
    assert 5 < stood[0] < 19  # pressing again did not go on without a new start
    assert abs(stood[0] - steps[-1][2][0]) < 2


def test_run_command_as_a_dry_run(bench, tmp_path, monkeypatch):
    stood = bench.q_deg()
    code, text, steps = run_a_model(tmp_path / "results", monkeypatch, False)
    assert code == 0 and "Dry run" in text
    assert np.ptp([s[2][0] for s in steps]) > 3  # the pretended FR5 moves
    np.testing.assert_allclose(bench.q_deg(), stood, atol=0.001)
    assert not (tmp_path / "results").exists()


# --- the steps of docs/FIRST_MOTION.md ----------------------------------------------------------


@pytest.fixture
def first_motion(monkeypatch, capsys):
    """Runs the guide's `teleop` command. The lock on real motion is lifted here only: this file
    refuses to run outside the sealed network, where the FR5 is a simulated one."""
    # Both looks at the gate: before the checklist and after it. No tests were done here.
    monkeypatch.setattr("vla_fr5.gate.check", lambda *_, **__: None)

    def run(joints: list[int], speed: float, seconds: float, *more: str) -> str:
        pedal = ["inputs.hold.driver=pedal:TimedPedal", "inputs.hold.options.held_s=[[0.5, 1000]]"]
        settings = [*ARMS, *pedal, "mapping.calibrated=for this test", *more]
        command = ["teleop", "--enable-motion", "--duration", str(seconds)]
        if len(joints) < 6:
            command += ["--joints", *map(str, joints)]
        settings.append(f"motion.max_speed_deg_s={speed}")
        monkeypatch.setattr("sys.stdin", io.StringIO("follow\n"))
        code = main([*command, *(x for s in settings for x in ("--set", s))])
        text = capsys.readouterr()
        with capsys.disabled():
            print(text.out.partition("Motion report")[2])
        assert code == 0, text.out + text.err
        return text.out

    return run


def test_first_motion_with_a_ur3_that_stands_still(bench, ur, first_motion):
    """With real hand-guiding. The FR5 closes the difference between the arms, and rests."""
    move_ur3(READY)
    bench.go_to(READY + [2, -2, 2, -2, 2, -2])
    text = first_motion([6], 5, 5)
    np.testing.assert_allclose(bench.q_deg(), READY + [2, -2, 2, -2, 2, 0], atol=0.05)
    assert "ONLY J6 CAN FOLLOW" in text and "moved by at most 0.0" in text
    assert wait_for(lambda: not ur.getRobotStatus() & FREEDRIVE_BIT)
    time.sleep(0.5)
    assert ur.getSafetyMode() == NORMAL


@pytest.mark.parametrize(
    ("joints", "speed"),
    [*(([j], 5) for j in (6, 5, 4, 3, 2, 1)), ([1, 2, 3, 4, 5, 6], 5), ([1, 2, 3, 4, 5, 6], 10)],
    ids=str,
)
def test_first_motion(bench, first_motion, joints, speed):
    """All six joints of the UR3 move. Only the chosen ones may move on the FR5."""
    before = bench.q_deg()
    hand = ready_hand(size_deg=3.0)
    try:
        start_moving(hand)
        text = first_motion(joints, speed, 7, "leader.freedrive_driver=mock")
    finally:
        stop_hand(hand)
    report = text.partition("Motion report")[2]
    table = re.findall(r"J(\d) +([\d.]+) deg +([\d.]+) deg/s +([\d.]+) deg", report)
    assert [int(row[0]) for row in table] == joints
    assert all(
        float(moved) > 2 and float(fastest) <= speed + 0.05 for _, moved, fastest, _ in table
    )
    others = [i for i in range(6) if i + 1 not in joints]
    np.testing.assert_allclose(bench.q_deg()[others], before[others], atol=0.01)
    if others:
        assert float(report.split("moved by at most ")[1].split()[0]) <= 0.01


# --- stops and failures -------------------------------------------------------------------------


def test_release_slows_down_and_a_new_press_follows_again(bench):
    with Teleop(hold_s=((0.5, 4.0), (6.0, 9.0))) as teleop:
        teleop.move_hand()
        teleop.watch(lambda r: r["state"] == State.FOLLOWING)
        row = teleop.watch(lambda r: r["state"] == State.IDLE)
        assert row["reason"] == Reason.RELEASED and not row["servo_on"]
        # The hand moved on meanwhile, so the second press may be refused. It must then say so.
        row = teleop.watch(lambda r: r["hold"] and r["state"] in (State.FOLLOWING, State.IDLE))
        assert row["state"] == State.FOLLOWING or row["reason"] == Reason.MISALIGNED


def test_ur3_silence_stops_the_fr5_smoothly(bench, relay_to):
    address, relay = relay_to(UR3, 30004, 29999)
    with Teleop(leader__ip=address) as teleop:
        teleop.move_hand()
        teleop.follow_for(2)
        relay.stall()
        teleop.watch(lambda r: r["state"] == State.FAULT)
        assert teleop.rows[-1]["reason"] == Reason.LEADER_STALE
        assert (
            np.abs(np.diff(teleop.column("command_deg")[-10:], axis=0)).max() < 1e-6
        )  # it came to rest before leaving servo mode
        assert bench.rests()


@pytest.mark.parametrize(
    ("ports", "reasons"),
    [
        ((20004,), {Reason.FOLLOWER_STALE, Reason.FOLLOWER_ERROR}),
        ((20003,), {Reason.FOLLOWER_ERROR}),
        ((20003, 20004), {Reason.FOLLOWER_STALE, Reason.FOLLOWER_ERROR}),
    ],
    ids=["status line", "command line", "both"],
)
def test_fr5_silence_stops_it(bench, relay_to, ports, reasons):
    address, relay = relay_to(FR5, 20003, 20004)
    with Teleop(follower__ip=address) as teleop:
        teleop.move_hand()
        teleop.follow_for(2)
        relay.stall(*ports)
        teleop.watch(lambda r: r["state"] == State.FAULT)
        assert teleop.rows[-1]["reason"] in reasons
        assert bench.rests()
        relay.stall(on=False)


def test_fr5_disabled_on_its_pendant_stops_everything(bench):
    with Teleop() as teleop:
        teleop.move_hand()
        teleop.follow_for(1)
        bench.enable(False)
        teleop.watch(lambda r: r["state"] == State.FAULT)
        reason = teleop.rows[-1]["reason"]
        assert reason in (Reason.FOLLOWER_NOT_READY, Reason.FOLLOWER_ERROR)


def test_killed_control_process_stops_a_moving_fr5(bench):
    with Teleop() as teleop:
        teleop.move_hand()
        teleop.follow_for(2)
        teleop.control._process.kill()
        assert bench.rests()


def with_real_freedrive() -> ControlProcess:
    """The UR3 stands still here, but freedrive, its watchdog and the FR5 stream all run at once."""
    hand = [sys.executable, Path(__file__).with_name("hand.py"), UR3, "0", "0"]
    subprocess.run(hand, input="\n", text=True, check=True)  # only moves to the start pose
    config = load_config(
        None,
        [
            f"leader.ip={UR3}",
            "leader.payload_kg=0",
            f"follower.ip={FR5}",
            f"follower.options.sdk_path={SDK}",
            "inputs.hold.driver=pedal:TimedPedal",
            "inputs.hold.options.held_s=[[0.5, 1000]]",
            "mapping.calibrated=for this test",
            *(f"{name}={value}" for name, value in NO_TABLE.items()),
        ],
    )
    return ControlProcess(config, enable_motion=True)


def test_killed_control_process_leaves_both_arms_still(bench, ur):
    with with_real_freedrive() as control:
        assert wait_for(lambda: control.snapshot()["state"] == State.FOLLOWING)
        assert ur.getRobotStatus() & FREEDRIVE_BIT
        control._process.kill()
        assert wait_for(lambda: not ur.getRobotStatus() & FREEDRIVE_BIT, 2)
        assert ur.getSafetyMode() == PROTECTIVE_STOP
        assert bench.rests()


def test_session_with_real_freedrive_keeps_time_and_ends_cleanly(bench, ur):
    with with_real_freedrive() as control:
        assert wait_for(lambda: control.snapshot()["state"] == State.FOLLOWING)
        assert ur.getRobotStatus() & FREEDRIVE_BIT
        first = last = control.snapshot()
        while last["t"] - first["t"] < 8:
            time.sleep(0.05)
            last = control.snapshot()
            assert last["state"] == State.FOLLOWING, Reason(int(last["reason"])).name
        rate = (last["cycle"] - first["cycle"]) / (last["t"] - first["t"])
        print(f"\nrate {rate:.2f} Hz, late cycles {last['missed'] - first['missed']}")
        assert abs(rate - 125) < 1
        time.sleep(1.3)  # nobody looks, as if the rest of the program hung
        assert wait_for(lambda: control.snapshot()["state"] == State.IDLE)
        assert control.snapshot()["reason"] == Reason.NOT_WATCHED and bench.rests()
    assert control.error() is None
    assert wait_for(lambda: not ur.getRobotStatus() & FREEDRIVE_BIT)
    time.sleep(0.5)
    assert ur.getSafetyMode() == NORMAL


# --- the motion tests of the page ---------------------------------------------------------------


def test_the_first_ways_to_stop_on_the_page(bench, tmp_path):
    """Nobody can press the emergency stop of a simulator, so only the first two of the five."""
    from made_up_person import Person

    from vla_fr5.bench import motion
    from vla_fr5.bench.setup import Bench

    config = load_config(
        None,
        [*ARMS, "leader.freedrive_driver=mock", "mapping.calibrated=for this test",
         "inputs.hold.driver=pedal:TimedPedal", "inputs.hold.options.held_s=[[0.5, 4.0]]"],
    )  # fmt: skip
    b = Bench(config, {"speed": 2}, True)  # the hand turns joint 6 at 2.2 at most
    person = Person(
        None,
        [("five ways", "go"), ("^Next: (pedal|end)", "go"), ("^Next", "go"),
         ("emergency stop|network cable", "skip"), ("stand still now", "yes"),
         ("^Hold|^Release", lambda _: None)],
        longest_s=120,
    )  # fmt: skip
    person.real = True  # the texts are those for real robots
    hand = ready_hand(size_deg=1.4)  # so the arms are always close enough for the next press
    try:
        start_moving(hand)
        verdict = motion.every_stop(b, person)
    finally:
        stop_hand(hand)
    assert person.status("Pedal") == "ok" and "released" in person.text("Pedal")
    assert person.status("End of the program") == "ok" and verdict.data["tested"] == {}
    assert bench.rests()


@pytest.mark.parametrize(
    ("name", "params", "held_s", "rules"),
    [
        ("one_joint", {"joint": 4, "angle": 6, "times": 1}, [[0.5, 1000]], ("which way", "yes")),
        ("repeatability", {"angle": 3, "times": 3, "speed": 10, "joint": 0}, [[0.5, 1000]], None),
        ("stopping", {"joint": 6, "angle": 20, "speed": 10, "times": 3},
         [[0.5 + 2.5 * k, 2.0 + 2.5 * k] for k in range(12)], None),
    ],
)  # fmt: skip
def test_the_motion_tests_of_the_page(bench, tmp_path, name, params, held_s, rules):
    """The same tests as with the practice arm, now against FAIRINO's own controller."""
    from made_up_person import Person

    from vla_fr5.bench import motion
    from vla_fr5.bench.history import History
    from vla_fr5.bench.setup import Bench

    pedal = ["inputs.hold.driver=pedal:TimedPedal", f"inputs.hold.options.held_s={held_s}"]
    config = load_config(None, [*ARMS, *pedal, "mapping.calibrated=for this test"])
    b = Bench(
        config, params, True, tmp_path / "c", tmp_path / "r", tmp_path / "d", tmp_path / "o",
        History(tmp_path / "h"), None,
    )  # fmt: skip
    asked = [rules] if rules else []
    person = Person(None, [*asked, ("^Hold", lambda _: None), ("", "go")], longest_s=120)
    person.real = True  # the texts are those for real robots
    before = bench.q_deg()
    verdict = getattr(motion, name)(b, person)
    print(name, verdict.status, person.results)
    assert verdict.status in ("ok", "warn"), (person.results, person.said)
    if name == "one_joint":
        moved = np.ptp(np.array(verdict.data["curve"]["measured"]))
        assert moved == pytest.approx(6, abs=0.1)
        np.testing.assert_allclose(bench.q_deg(), before, atol=0.05)  # and back again
    elif name == "stopping":
        assert sum(r["name"].startswith("Stop ") for r in person.results) == 3
    assert bench.rests()
