"""The real `ur_rtde` library against a made-up UR3. What happens when it is not ready, or is lost.

All of them use the same ports, so they stay in one file and run one after the other."""

import os
import signal
import time

import pytest
from fake_ur import Remote

from vla_fr5.config import load_config
from vla_fr5.controller import Reason, State
from vla_fr5.interfaces import DriverError
from vla_fr5.process import ControlProcess

POSE = "ur.state.update(actual_q=[0.0, -1.5707963, 1.5707963, -1.5707963, -1.5707963, 0.0])"
SETTINGS = (
    "leader.ip=127.0.0.1", "leader.payload_kg=0", "follower.driver=mock",
    "inputs.hold.driver=mock", "inputs.hold.options.held_s=[[0.5,1000]]",
    "mapping.sign=[1,1,1,1,1,1]", "mapping.offset_deg=[0,0,0,0,0,0]",
)  # fmt: skip


@pytest.fixture
def ur():
    made = Remote()
    made.do(POSE)
    yield made
    os.kill(made.proc.pid, signal.SIGCONT)
    made.proc.kill()
    made.proc.join(5)


def until(look, longest_s):
    began = time.monotonic()
    while not look():
        assert time.monotonic() - began < longest_s
        time.sleep(0.01)
    return time.monotonic() - began


@pytest.mark.parametrize("how", ["the cable", "the emergency stop"])
def test_a_lost_ur3_ends_the_program_soon_and_gets_the_blame(ur, how):
    """The library waits for ever for a UR3 that is gone. The control process had to be killed after
    13 seconds, and all that was known was that the FR5 should be looked at."""
    control = ControlProcess(load_config(None, SETTINGS), False)
    with control:
        until(lambda: State(int(control.snapshot()["state"])) is State.FOLLOWING, 5)
        if how == "the cable":
            os.kill(ur.proc.pid, signal.SIGSTOP)
        else:
            ur.do("ur.state.update(safety_mode=7, robot_mode=3, robot_status_bits=0)")
        until(lambda: State(int(control.snapshot()["state"])) is not State.FOLLOWING, 0.5)
        assert int(control.snapshot()["reason"]) in (Reason.LEADER_STALE, Reason.LEADER_FAULT)
        until(lambda: control.error(), 8)
        assert "UR3 left freedrive" in control.error()
        until(lambda: not control.alive, 8)
    assert control._process.exitcode == 1  # it was not killed


def test_a_ur3_with_closed_brakes_is_named_before_anything_starts_on_it(ur):
    ur.do("ur.state.update(robot_mode=5)")
    with pytest.raises(DriverError, match="release the brakes"):
        ControlProcess(load_config(None, SETTINGS), False).__enter__()
    assert ur.do("ur.scripts") == 0


def test_no_program_stays_on_the_ur3_if_the_fr5_is_not_there(ur):
    """Connecting starts one. The clean-up was only prepared after everything had connected."""
    config = load_config(None, (*SETTINGS, "follower.driver=fake_ur:NoFollower"))
    with pytest.raises(DriverError, match="nobody at home"):
        ControlProcess(config, False).__enter__()
    assert ur.do("ur.scripts") == 1
    assert ur.do("ur.state['robot_status_bits']") & 2 == 0  # no program runs


def test_a_ur3_that_cannot_be_asked_for_its_weight_does_not_become_loose(ur, monkeypatch):
    """A break in the line looked like an old PolyScope version that does not know the weight."""
    from vla_fr5 import ur3

    leader = ur3.Ur3Leader("127.0.0.1")
    assert leader.payload_kg() == 0
    monkeypatch.setattr(ur3, "TIMEOUT_S", 0.3)
    os.kill(ur.proc.pid, signal.SIGSTOP)
    with pytest.raises(DriverError, match="could not be asked which weight"):
        leader.payload_kg()


@pytest.fixture
def old():
    made = Remote(version=(3, 5, 1, 10661), missing=("payload",))
    yield made
    made.proc.kill()
    made.proc.join(5)


def test_an_old_ur3_without_this_value_says_so(old):
    from vla_fr5.ur3 import Ur3Leader

    leader = Ur3Leader("127.0.0.1")
    assert leader.payload_kg() is None
    assert "weight" not in leader.details()


@pytest.mark.parametrize("kg", [0.7, float("nan")])
def test_the_ur3_does_not_become_loose_with_another_weight(ur, kg):
    """Whatever was tested before: this is the last moment at which the arm can still be saved."""
    ur.do(f"ur.state.update(payload=float('{kg}'))")
    with pytest.raises(DriverError, match="would sink or rise"):
        ControlProcess(load_config(None, SETTINGS), False).__enter__()
    assert ur.do("ur.scripts") == 0
