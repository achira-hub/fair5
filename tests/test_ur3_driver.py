"""How the UR3 driver dates its readings, with a made-up connection and clock."""

import socket
import threading
import time

import pytest

from vla_fr5 import ur3
from vla_fr5.interfaces import DriverError
from vla_fr5.ur3 import Ur3Freedrive, Ur3Leader


class Line:
    """What `ur_rtde` keeps of the last packet. `sent` is the clock of the robot."""

    sent, now, speed = 500.0, 100.0, 1.0

    def sleep(self, seconds):
        self.now += seconds
        self.sent += seconds * self.speed  # 0: it is silent

    def isConnected(self):
        return True

    def getTimestamp(self):
        return self.sent

    def getActualQ(self):
        return [0.0] * 6

    def getRobotMode(self):
        return ur3.ROBOT_MODE_RUNNING

    def getSafetyMode(self):
        return ur3.SAFETY_NORMAL


@pytest.fixture
def line(monkeypatch):
    line = Line()
    monkeypatch.setattr("vla_fr5.ur3.time.monotonic", lambda: line.now)
    monkeypatch.setattr("vla_fr5.ur3.time.sleep", line.sleep)
    return line


def age(leader, line) -> float:
    return line.now - leader.read().t


def looking(line, speed=1.0) -> Ur3Leader:
    leader = Ur3Leader("192.0.2.10")
    leader._rx = line
    for _ in range(100):
        line.now += 0.008
        line.sent += 0.008 * speed
        assert age(leader, line) < 0.0081
    return leader


@pytest.mark.parametrize("speed", [1.0, 0.8, 1.01])
def test_a_reading_is_fresh_while_the_ur3_sends(line, speed):
    """The simulated UR3 has a slow clock, and two clocks never agree exactly."""
    looking(line, speed)


def test_an_old_reading_is_not_fresh_only_because_nobody_looked(line):
    """One more packet came, then silence, and the program looks again after 0.2 s."""
    leader = looking(line)
    line.now += 0.2
    line.sent += 0.008
    assert age(leader, line) == pytest.approx(0.192, abs=0.002)
    line.now += 0.1
    assert age(leader, line) == pytest.approx(0.292, abs=0.002)


@pytest.mark.parametrize("speed", [1.0, 0.8, 0.9999])
def test_after_minutes_without_a_look_the_two_clocks_no_longer_agree(line, speed):
    """As in `calibrate`, while somebody brings the arms into the next pose."""
    leader = looking(line, speed)
    line.now += 600
    line.sent += 600 * speed
    assert age(leader, line) < 0.0081
    line.now += 600
    line.sent += 300  # it fell silent on the way
    line.speed = 0.0
    assert age(leader, line) > 600


def test_the_first_reading_is_only_fresh_if_another_one_follows(line):
    leader = Ur3Leader("192.0.2.10")
    leader._rx = line
    line.speed = 0.0
    assert age(leader, line) == float("inf")


def test_after_a_break_a_new_reading_is_fresh_again(line):
    leader = looking(line)
    line.now += 0.2
    line.sent += 0.2
    assert age(leader, line) < 0.002
    line.now += 0.008
    line.sent = 3.0  # the UR3 was restarted
    with pytest.raises(DriverError, match="went back"):
        leader.read()
    line.now += 0.008
    line.sent += 0.008
    assert age(leader, line) <= 0.0081


def test_after_a_restart_a_silent_ur3_is_not_fresh(line):
    leader = looking(line)
    line.sent = 3.0
    with pytest.raises(DriverError, match="went back"):
        leader.read()
    line.now += 0.2
    assert age(leader, line) >= 0.2


@pytest.mark.parametrize("wait", [0.008, 600])
def test_a_reading_without_a_valid_time_is_never_fresh(line, wait):
    """It would differ from the one before for ever, so also a frozen UR3 would look alive."""
    leader = looking(line)
    line.now += wait
    line.sent = float("nan")
    for _ in range(3):
        with pytest.raises(DriverError, match="no valid time"):
            leader.read()


@pytest.mark.parametrize("closes", [False, True])
def test_a_ur3_that_says_nothing_is_reported_soon(monkeypatch, closes):
    """The library itself would wait for ever."""
    monkeypatch.setattr("vla_fr5.ur3.TIMEOUT_S", 0.2)
    with socket.create_server(("127.0.0.1", 0)) as server:
        monkeypatch.setattr("vla_fr5.ur3.DATA_PORT", server.getsockname()[1])
        taken = []

        def take():
            for _ in range(2):  # the first one is only a look whether the port is open
                taken.append(server.accept()[0])
            if closes:
                taken[-1].close()

        threading.Thread(target=take, daemon=True).start()
        began = time.monotonic()
        with pytest.raises(DriverError, match="does not answer"):
            Ur3Leader("127.0.0.1").connect()
        assert time.monotonic() - began < 1


@pytest.mark.parametrize("mode", [1, 3, 5, 6, 7])
def test_only_the_emergency_stop_counts_as_one(line, monkeypatch, mode):
    """A protective stop and closed brakes look the same at first: the UR3 no longer runs."""
    leader = looking(line)
    monkeypatch.setattr(line, "getSafetyMode", lambda: mode)
    sample = leader.read()
    assert (sample.ok, sample.emergency_stop) == (mode == 1, mode in (6, 7))


class Loose:
    """Both connections to a UR3 that is loose. `stiff_after_s`: when it says that it is not."""

    def __init__(self, stiff_after_s=float("inf"), silent=False):
        self.began, self.stiff_after_s, self.silent = time.monotonic(), stiff_after_s, silent
        self.stopped = False

    def isConnected(self):
        return not self.silent

    def disconnect(self):
        pass

    def getTimestamp(self):
        return 5.0 if self.silent else time.monotonic()

    def getRobotStatus(self):
        return 0 if time.monotonic() - self.began > self.stiff_after_s else ur3.HAND_GUIDING_BIT

    def isProgramRunning(self):
        return True

    def endTeachMode(self):
        return False  # it refuses

    def stopScript(self):
        self.stopped = True


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(ur3, "CONFIRM_S", 0.3)
    monkeypatch.setattr(ur3, "SILENT_S", 0.1)


@pytest.mark.parametrize(
    ("line", "why"), [(Loose, "did not confirm"), (lambda: Loose(silent=True), "no longer answers")]
)
def test_an_arm_that_may_still_be_loose_is_never_called_locked(quick, line, why):
    """Both calls came back, and the program said nothing, or even that it had locked itself."""
    freedrive = Ur3Freedrive("192.0.2.10")
    freedrive._rc = freedrive._rx = line()
    with pytest.raises(DriverError, match=f"{why}(?s:.*)KEEP HOLDING IT"):
        freedrive.end()


class Lost(Loose):
    """The line breaks while the hand-guiding ends. Nobody hears any more whether it did."""

    def stopScript(self):
        self.silent = True


class LostAfterOnePacket(Loose):
    """It is there while somebody asks for the time, and gone at the next question."""

    def getRobotStatus(self):
        self.silent = True
        return 0


class Timeless(Loose):
    """The status says that it is stiff, but no time belongs to it, so it may be an old one."""

    def getTimestamp(self):
        return float("nan") if self.stopped else time.monotonic()

    def getRobotStatus(self):
        return 0 if self.stopped else ur3.HAND_GUIDING_BIT


class Backwards(Timeless):
    def getTimestamp(self):
        return -time.monotonic() if self.stopped else time.monotonic()


class Raises(Loose):
    def stopScript(self):
        self.stopped = True
        raise RuntimeError("end_teach_mode: the script is not running")


@pytest.mark.parametrize("line", [Lost, LostAfterOnePacket, Timeless, Backwards, Raises])
def test_only_a_new_word_of_the_ur3_proves_that_it_is_stiff(quick, line):
    freedrive = Ur3Freedrive("192.0.2.10")
    freedrive._rc = freedrive._rx = line()
    with pytest.raises(DriverError, match=r"did not confirm(?s:.*)KEEP HOLDING IT"):
        freedrive.end()


def test_a_failed_call_does_not_matter_once_the_ur3_says_that_it_is_stiff(quick):
    """The person would hold on for nothing, and learn to ignore the warning."""
    freedrive = Ur3Freedrive("192.0.2.10")
    freedrive._rc = freedrive._rx = Raises(stiff_after_s=0.15)
    freedrive.end()
    assert freedrive._rc.stopped


def test_the_ur3_may_need_a_moment_to_become_stiff(quick):
    freedrive = Ur3Freedrive("192.0.2.10")
    freedrive._rc = freedrive._rx = Loose(stiff_after_s=0.15)
    freedrive.end()
    assert freedrive._rc.stopped
