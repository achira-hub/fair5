"""How the UR3 driver dates its readings, with a made-up connection and clock."""

import socket
import threading
import time

import pytest

from vla_fr5 import ur3
from vla_fr5.interfaces import DriverError
from vla_fr5.ur3 import Ur3Leader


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
