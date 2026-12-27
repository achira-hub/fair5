"""The FR5 driver with FAIRINO's own SDK, against a made-up FR5 on this computer."""

import socket
import struct
import time

import numpy as np
import pytest
from fake_fr5 import SDK, FakeFr5

from vla_fr5 import fr5
from vla_fr5.fr5 import Fr5Follower, _Transport
from vla_fr5.interfaces import DriverError

pytestmark = pytest.mark.skipif(not SDK.exists(), reason="needs sim/fetch.sh")


@pytest.fixture
def robot(monkeypatch):
    fake = FakeFr5()
    monkeypatch.setattr(fr5, "COMMAND_PORT", fake.command_port)
    monkeypatch.setattr(fr5, "STATUS_PORT", fake.status_port)
    monkeypatch.setattr(fr5, "FIRST_STATUS_TIMEOUT_S", 0.5)
    yield fake
    fake.close()


@pytest.fixture
def follower(robot):
    driver = Fr5Follower("127.0.0.1", str(SDK))
    driver.connect()
    yield driver
    driver.close()


def sample(robot, follower, **fields):
    robot.fields = fields
    time.sleep(0.05)
    return follower.read()


def test_a_standing_fr5_is_ready(robot, follower):
    s = sample(robot, follower)
    assert s.ready and not s.busy and not s.has_fault
    np.testing.assert_allclose(s.q_deg, [0, -90, 90, -90, -90, 0])


@pytest.mark.parametrize(
    "fields",
    [
        {"robot_state": 2},
        {"robot_state": 3},
        {"program_state": 2},
        {"program_state": 3},
        {"actual_qd": [0, 0, 0, 0, 0, 30.0]},
        {"actual_qd": [0, -2.0, 0, 0, 0, 0]},
        {"actual_qd": [float("nan"), 0, 0, 0, 0, 0]},
        {"softwareUpgradeState": 1},
        {"softwareUpgradeState": 99},
    ],
)
def test_an_fr5_that_moves_or_works_for_somebody_else_is_busy(robot, follower, fields):
    assert sample(robot, follower, **fields).busy


@pytest.mark.parametrize(
    ("field", "emergency", "input_"),
    [("EmergencyStop", True, False), ("safety_stop0_state", False, True),
     ("safety_stop1_state", False, True)],
)  # fmt: skip
def test_a_door_is_no_emergency_stop(robot, follower, field, emergency, input_):
    """Both stop the program. But only one of them shows that the emergency stop works."""
    now = sample(robot, follower, **{field: 1})
    assert (now.emergency_stop, now.safety_stop, now.has_fault) == (emergency, input_, True)


@pytest.mark.parametrize("state", [100, -1])
def test_an_upgrade_that_has_ended_does_not_refuse_every_start(robot, follower, state):
    """The SDK itself waits while the state is above 0 and below 100."""
    assert not sample(robot, follower, softwareUpgradeState=state).busy


def test_the_noise_of_a_standing_arm_is_not_a_movement(robot, follower):
    assert not sample(robot, follower, actual_qd=[0.3, -0.4, 0.1, 0, 0, 0.5]).busy


def test_a_packet_that_is_repeated_grows_old(robot, follower):
    before = follower.read().t
    time.sleep(0.05)
    assert follower.read().t > before
    robot.repeat = True
    time.sleep(0.05)
    frozen = follower.read().t
    time.sleep(0.1)
    assert follower.read().t == frozen


def test_packets_without_a_running_number_are_refused(robot):
    robot.repeat = True
    with pytest.raises(DriverError, match="same number"):
        Fr5Follower("127.0.0.1", str(SDK)).connect()


def test_a_new_packet_counts_also_if_it_has_the_time_of_the_last_one(robot, follower):
    """An emergency stop could be in it."""
    before = follower.read()
    packet, _ = follower._status.newest()
    stopped = type(packet).from_buffer_copy(bytes(packet))
    stopped.EmergencyStop = 1
    follower._status.newest = lambda: (stopped, before.t)
    after = follower.read()
    assert after.t == before.t and after.emergency_stop


@pytest.mark.parametrize("joint", range(6))
def test_a_speed_that_is_no_number_is_not_standing_still(robot, follower, joint):
    speeds = [0.0] * 6
    speeds[joint] = float("nan")
    assert sample(robot, follower, actual_qd=speeds).busy


@pytest.mark.parametrize("firmware", ["V3.6.5", "V3.7.5", "V3.9.5", "V3.9.5-rc1", "V4.0.2"])
def test_nobody_is_told_to_fetch_an_sdk_that_would_not_work_either(robot, firmware):
    follower = (
        robot.follower() if hasattr(robot, "follower") else fr5.Fr5Follower("127.1", str(SDK))
    )
    robot.firmware = firmware
    with pytest.raises(DriverError, match=r"knows only 3\.7\.6 to 3\.9\.4") as e:
        follower.connect()
    follower.close()
    assert "fetch" not in str(e.value) and "Do not update" in str(e.value)


@pytest.mark.parametrize(
    "firmware", ["V3.8.1", "V3.7.8", "V3.8.4", "V3.9.4", "V3.8.4-1", "V3.9.4-rc1"]
)
def test_the_firmware_must_be_exactly_that_of_the_sdk(robot, firmware):
    """Between 3.8.1 and 3.8.3, ServoJ got one more value."""
    robot.firmware = firmware
    with pytest.raises(DriverError, match="fetch"):
        Fr5Follower("127.0.0.1", str(SDK)).connect()


def test_the_details_tell_what_is_set_on_the_pendant(robot, follower):
    sample(robot, follower, robot_mode=1, tool=3, user=2)
    text = follower.details()
    assert "manual mode, tool 3, workpiece 2, load 0.5 kg" in text


def test_an_error_inside_the_fr5_is_a_driver_error(robot, follower):
    robot.answers["ServoMoveStart"] = RuntimeError("something broke")
    with pytest.raises(DriverError, match="something broke"):
        follower.servo_start(0.008)
    robot.answers["ServoMoveEnd"] = 14
    with pytest.raises(DriverError, match="14"):
        follower.servo_end()


# --- a network cable that drops -----------------------------------------------------------------


def lingering(transport: _Transport) -> tuple[int, int]:
    sock = transport._connection[1].sock
    return struct.unpack("ii", sock.getsockopt(socket.SOL_SOCKET, socket.SO_LINGER, 8))


def test_unsent_commands_never_outlive_their_connection(robot, follower):
    """The setting is there from the start, so it also works when this program is killed."""
    follower.servo_start(0.008)
    on, seconds = lingering(follower._transport)
    assert on and seconds == 0
    follower.servo_send(np.array([0, -90, 90, -90, -90, 0.0]))
    assert robot.calls[-1] == "ServoJ"


def test_a_command_that_got_no_answer_is_thrown_away():
    """The FR5 must see a broken connection, not a clean end with a last command before it."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        proxy = fr5.xmlrpc.client.ServerProxy(
            f"http://127.0.0.1:{server.getsockname()[1]}", transport=(t := _Transport())
        )
        t.timeout_s = 0.03
        began = time.monotonic()
        with pytest.raises(DriverError, match="no answer"):
            proxy.ServoJ([1.0] * 6)
        assert time.monotonic() - began < 0.2
        robot, _ = server.accept()
        robot.settimeout(1)
        with pytest.raises(ConnectionResetError):
            while robot.recv(4096):
                pass
        robot.close()
        server.settimeout(0.1)
        with pytest.raises(TimeoutError):  # and it was not sent a second time
            server.accept()


def test_a_position_is_never_sent_twice_because_its_answer_was_lost(robot, follower):
    """Python's own transport asks again. The FR5 had carried out the first one already."""
    follower.servo_start(0.008)
    robot.lose_the_answer_to = ["ServoJ"]
    with pytest.raises(DriverError, match="no answer"):
        follower.servo_send(np.array([0, -90, 90, -90, -90, 0.0]))
    assert robot.calls.count("ServoJ") == 1


@pytest.mark.parametrize("name", ["StopMotion", "ServoMoveEnd"])
def test_a_stop_is_sent_again_if_its_answer_was_lost(robot, follower, name):
    follower.servo_start(0.008)
    robot.lose_the_answer_to = [name]
    follower.stop() if name == "StopMotion" else follower.servo_end()
    assert robot.calls.count(name) == 2
