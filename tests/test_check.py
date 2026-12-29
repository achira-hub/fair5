"""`check` and `calibrate`, with arms that a test controls."""

import dataclasses
import sys
import time
import types

import numpy as np
import pytest
import yaml

from vla_fr5 import drivers
from vla_fr5.calibrate import CalibrationError, compare, run_calibrate
from vla_fr5.check import Report, _leader_weight, run_check
from vla_fr5.config import ConfigError, GripperInputConfig, load_config
from vla_fr5.drivers import with_mocks
from vla_fr5.interfaces import DriverError
from vla_fr5.mocks import MockCamera, MockFollower, MockLeader
from vla_fr5.ur3 import Ur3Leader

A = np.array([10.0, -80.0, 80.0, -90.0, -80.0, 5.0])
B = A + [30, -25, 28, -35, 30, 25]


@pytest.fixture
def arms(monkeypatch):
    leader, follower = MockLeader(pose_deg=A), MockFollower(pose_deg=A)
    monkeypatch.setattr(drivers, "make_leader", lambda c: leader)
    monkeypatch.setattr(drivers, "make_follower", lambda c, enable_motion: follower)
    return leader, follower


# --- check --------------------------------------------------------------------------------------


def check(seconds=0.3, **changes) -> tuple[bool, str]:
    lines: list[str] = []
    config = dataclasses.replace(with_mocks(load_config()), cameras={}, **changes)
    return run_check(config, seconds, lines.append), "\n".join(lines)


def test_check_passes_and_shows_both_arms(arms):
    passed, text = check()
    assert passed and "FAIL" not in text
    assert "J2     -80.00    -80.00    -80.00       +0.00    -260 to 80\n" in text


@pytest.mark.parametrize(
    ("own", "ours", "right", "text"),
    [(1.2, 0.0, False, "says 1.2 kg, but leader.payload_kg is 0 kg"), (0.55, 0.5, True, "0.55 kg"),
     (None, 0.5, True, "Compare that with its pendant"), (0.0, None, True, "is not set"),
     (float("nan"), 0.5, False, "would sink or rise")],
)  # fmt: skip
def test_the_weight_on_the_ur3_must_be_the_same_in_both_places(
    arms, monkeypatch, own, ours, right, text
):
    """With a wrong one, it sinks or rises as soon as it is loose."""
    leader, _ = arms
    leader.payload_kg = lambda: own
    lines = []
    config = dataclasses.replace(with_mocks(load_config()), cameras={})
    config = dataclasses.replace(
        config, leader=dataclasses.replace(config.leader, driver="ur3_rtde", payload_kg=ours)
    )
    assert run_check(config, 0.3, lines.append) is right
    assert text in next(line for line in lines if "UR3 weight" in line)


def test_a_camera_that_repeats_one_picture_fails(arms, monkeypatch):
    camera = MockCamera()
    monkeypatch.setattr(drivers, "make_cameras", lambda c: {"overhead": camera})
    config = with_mocks(load_config())
    config = dataclasses.replace(config, cameras={"overhead": config.cameras["overhead"]})
    for camera.frozen in (False, True):
        lines = []
        assert run_check(config, 0.1, lines.append) is not camera.frozen
    assert "repeats the same picture" in "\n".join(lines)


def test_check_never_asks_for_motion(arms):
    _, follower = arms
    check()
    assert follower.calls == ["connect", "close"]


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (lambda ur3, fr5: setattr(ur3, "frozen", True), "UR3 data: it is connected but sends"),
        (lambda ur3, fr5: setattr(fr5, "frozen", True), "FR5 data: it is connected but sends"),
        (lambda ur3, fr5: setattr(ur3, "ok", False), "UR3 state: not running"),
        (lambda ur3, fr5: fr5.status.update(fault_main=1, fault_sub=23), "fault 1/23"),
        (lambda ur3, fr5: fr5.status.update(queue_len=50), "50 old motion commands"),
        (lambda ur3, fr5: setattr(fr5, "read_error", DriverError("cable")), "FR5 data: cable"),
        (lambda ur3, fr5: setattr(ur3, "error", DriverError("cable")), "UR3 data: cable"),
    ],
)
def test_check_fails_when_something_is_wrong(arms, break_it, message):
    break_it(*arms)
    passed, text = check()
    assert not passed
    assert any("[FAIL]" in line and message in line for line in text.split("\n")), text


def test_check_notices_data_that_stops_halfway(arms, monkeypatch):
    leader, _ = arms
    read, count = leader.read, iter(range(10**9))

    def dies():
        leader.frozen = next(count) > 50
        return read()

    monkeypatch.setattr(leader, "read", dies)
    passed, text = check(seconds=0.5)
    assert not passed and "[FAIL] UR3 data" in text


@pytest.mark.parametrize(
    ("readings_per_s", "passes", "wanted"),
    [(20, False, "would repeat old positions"), (50, True, "[warn] FR5 data"), (125, True, "")],
)
def test_check_notices_an_fr5_that_sends_too_slowly(
    arms, monkeypatch, readings_per_s, passes, wanted
):
    """Its status period can be changed inside the controller. Every gap here is within limits."""
    _, follower = arms
    read = follower.read

    def slow():
        period = 1 / readings_per_s
        return dataclasses.replace(read(), t=time.monotonic() // period * period)

    monkeypatch.setattr(follower, "read", slow)
    passed, text = check(seconds=0.5)
    assert passed == passes and wanted in text
    assert wanted or "[ ok ] FR5 data" in text


def test_a_disabled_fr5_is_only_a_warning(arms):
    arms[1].status.update(ready=False)
    passed, text = check()
    assert passed and "[warn] FR5 state" in text


def test_one_missing_arm_does_not_hide_the_other(arms, monkeypatch):
    def absent():
        raise DriverError("no answer")

    monkeypatch.setattr(arms[0], "connect", absent)
    passed, text = check()
    assert not passed
    assert "[FAIL] UR3 (mock): no answer" in text and "[ ok ] FR5 data" in text


def test_an_arm_that_hides_its_version_is_only_a_warning(arms, monkeypatch):
    def unknown():
        raise DriverError("it does not tell its version")

    monkeypatch.setattr(arms[0], "details", unknown)
    passed, text = check()
    assert passed
    assert "[warn] UR3 (mock): connected, but it does not tell" in text
    assert "[ ok ] UR3 data" in text


def test_older_polyscope_does_not_know_its_model(monkeypatch):
    class Dashboard:
        def __init__(self, ip): ...
        def connect(self): ...
        def disconnect(self): ...
        def polyscopeVersion(self):
            return "3.5.1"

        def getRobotModel(self):
            raise RuntimeError("not supported")

    module = types.SimpleNamespace(DashboardClient=Dashboard)
    monkeypatch.setitem(sys.modules, "dashboard_client", module)

    monkeypatch.setattr("vla_fr5.ur3._payload_kg", lambda ip: None)
    assert Ur3Leader("127.0.0.1").details() == "CB3, PolyScope 3.5.1"


def test_a_weight_that_could_not_be_asked_for_is_a_failure():
    class Deaf(MockLeader):
        def payload_kg(self):
            raise DriverError("the UR3 could not be asked which weight it expects: no answer")

    report = Report(lambda text: None)
    config = load_config(None, ["leader.payload_kg=1"])
    _leader_weight(report, Deaf(), config)
    assert report.failed


@pytest.mark.parametrize(
    ("options", "wanted"),
    [
        ({"wave_period_s": 0.5}, "[ ok ] gripper input: moved from 0.00 to 1.00"),
        ({"value": 0.5}, "[warn] gripper input: moved from 0.50 to 0.50"),
        ({"value": 1.5}, "[FAIL] gripper input: moved from 1.50"),
    ],
)
def test_analogue_gripper_input_is_checked_over_its_range(arms, options, wanted):
    own = GripperInputConfig("mock", "proportional", options)
    inputs = dataclasses.replace(with_mocks(load_config()).inputs, gripper=own)
    _, text = check(seconds=0.6, inputs=inputs)
    assert wanted in text


def test_difference_and_range_are_named_per_joint(arms):
    arms[0].pose_deg = A + [0, 0, 0, 0, 8, 360]
    _, text = check()
    j5, j6 = (next(x for x in text.split("\n") if x.startswith(j)) for j in ("J5", "J6"))
    assert "differs by more than 3" in j5
    assert "UR3 is outside the FR5's range" in j6


def test_camera_with_another_size_fails():
    config = with_mocks(load_config())
    small = dataclasses.replace(config.cameras["wrist"], options={})
    camera = drivers.make_cameras(config)["wrist"]
    camera.connect()
    assert camera.read().image.shape == (small.height, small.width, 3)
    lines: list[str] = []
    from vla_fr5.check import Report, _camera

    wrong = dataclasses.replace(config, cameras={"wrist": dataclasses.replace(small, width=1280)})
    report = Report(lines.append)
    _camera(report, "wrist", camera, wrong)
    assert report.failed and "ask for 1280x480" in lines[0]


# --- calibrate ----------------------------------------------------------------------------------


def test_equal_arms_give_plus_one_and_zero_although_the_eye_is_a_few_degrees_off():
    eye = np.array([[3, -4, 2, 5, -3, 1], [-2, 1, -4, 3, 2, -5.0]])
    result = compare(np.array([A, B]), np.array([A, B]) + eye)
    assert result.sign == (1,) * 6
    assert result.offset_deg == (0.0,) * 6
    np.testing.assert_allclose(result.leftover_deg, [3, 4, 4, 5, 3, 5])


def test_signs_and_offsets_are_found():
    sign, offset = np.array([-1, 1, 1, -1, 1, -1]), np.array([90, 0, 0, -180, 0, 0])
    ur3 = np.array([A, B])
    result = compare(ur3, sign * ur3 + offset + 1.5)
    assert result.sign == tuple(sign)
    assert result.offset_deg == tuple(offset)


def test_exact_keeps_an_odd_offset_that_is_otherwise_refused():
    ur3 = np.array([A, B])
    fr5 = ur3 + [37.25, 0, 0, 0, 0, 0]
    with pytest.raises(CalibrationError, match=r"J1 has an offset of 37\.2.*--exact"):
        compare(ur3, fr5)
    assert compare(ur3, fr5, exact=True).offset_deg == (37.25, 0, 0, 0, 0, 0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ([-20, 0, 0, 0, 0, 0], "J1 moved too little"),
        ([0, 0, 0, -15, 0, 0], "J4 did not move equally far"),
    ],
)
def test_unclear_poses_are_refused(change, message):
    with pytest.raises(CalibrationError, match=message):
        compare(np.array([A, B]), np.array([A, B + change]))


def test_a_joint_one_turn_away_is_not_calibrated_away():
    ur3 = np.array([A, B]) + [0, 0, 0, 0, 0, 360]
    with pytest.raises(CalibrationError, match="J6 of the UR3 is a full turn away"):
        compare(ur3, np.array([A, B]))


def answers(arms, *moves, save="y", checked="checked"):
    """Stands in for the operator: before each Enter, both arms are put somewhere."""
    leader, follower = arms
    steps = iter(moves)

    def ask(text: str) -> str:
        if "Save" in text:
            return save
        if 'Type "checked"' in text:
            return checked
        ur3, fr5 = next(steps)
        leader.pose_deg = np.array(ur3, float)
        follower.q_deg = follower._goal = np.array(fr5, float)
        return ""

    return ask


def test_calibration_is_saved_and_used(arms, tmp_path):
    file = tmp_path / "calibration.yaml"
    flip = np.array([-1, 1, 1, 1, 1, 1])
    config = with_mocks(load_config())
    assert run_calibrate(config, file, False, answers(arms, (A, flip * A), (B, flip * B)), print)
    assert arms[1].calls == ["connect", "close"]
    used = load_config(calibration=file).mapping
    assert used.sign == (-1, 1, 1, 1, 1, 1)
    assert used.calibrated


def test_an_unusual_joint_is_asked_about_twice(arms, tmp_path):
    """A wrong sign makes this joint of the FR5 run away from the hand."""
    file, said = tmp_path / "calibration.yaml", []
    flip, away = np.array([1, 1, -1, 1, 1, 1]), np.array([0, 90, 0, 0, 0, 0])
    moves = ((A, flip * A + away), (B, flip * B + away))
    ask = answers(arms, *moves, checked="y")
    assert not run_calibrate(with_mocks(load_config()), file, False, ask, said.append)
    assert not file.exists()
    text = "\n".join(said)
    assert "J3 of the FR5 turns the OTHER WAY round" in text
    assert "J2 of the FR5 is +90 degrees away" in text


def test_nothing_is_saved_without_a_yes(arms, tmp_path):
    file = tmp_path / "calibration.yaml"
    ask = answers(arms, (A, A), (B, B), save="")
    assert not run_calibrate(with_mocks(load_config()), file, False, ask, lambda _: None)
    assert not file.exists()


def test_a_moving_arm_is_asked_for_again(arms, tmp_path):
    leader, _ = arms
    said: list[str] = []
    hold_still = answers(arms, (A, A), (A, A), (B, B))
    asked = []

    def ask(text):
        asked.append(text)
        leader.wave_deg, leader.wave_period_s = (5.0, 1.0) if len(asked) == 1 else (0.0, 1.0)
        return hold_still(text)

    assert run_calibrate(with_mocks(load_config()), tmp_path / "c.yaml", False, ask, said.append)
    assert "The UR3 was still moving. Hold it still and try again." in said


def test_silent_arm_ends_the_calibration(arms, tmp_path):
    arms[1].frozen = True
    ask = answers(arms, (A, A), (B, B))
    with pytest.raises(DriverError, match="FR5 sends no new data"):
        run_calibrate(with_mocks(load_config()), tmp_path / "c.yaml", False, ask, lambda _: None)


def test_a_mapping_beside_the_calibration_is_refused(tmp_path):
    calibration, own = tmp_path / "calibration.yaml", tmp_path / "own.yaml"
    mapping = {"mapping": {"sign": [1] * 6}}
    calibration.write_text(yaml.safe_dump(mapping))
    own.write_text(yaml.safe_dump(mapping))
    with pytest.raises(ConfigError, match="also set in"):
        load_config(own, calibration=calibration)
    with pytest.raises(ConfigError, match="also set in"):
        load_config(None, ["mapping.sign=[1,1,1,1,1,1]"], calibration)


def test_real_arm_does_not_move_without_a_calibration():
    settings = [
        "leader.ip=10.0.0.1",
        "follower.ip=10.0.0.2",
        "inputs.hold.driver=my_pedal:Pedal",
    ]
    with pytest.raises(ConfigError, match="not calibrated"):
        drivers.check_motion_setup(load_config(None, settings))
    settings.append("mapping.calibrated=today")
    with pytest.raises(ConfigError, match="lowest allowed height"):
        drivers.check_motion_setup(load_config(None, settings))
    settings += ["workspace.enabled=true", "workspace.min_tool_height_mm=50.0"]
    with pytest.raises(ConfigError, match="tool_offset_mm is still zero"):
        drivers.check_motion_setup(load_config(None, settings))
    settings.append("workspace.tool_offset_mm=[0,0,120]")
    drivers.check_motion_setup(load_config(None, settings))


def test_different_angles_of_the_bases_change_only_joint_1():
    """What the eye was wrong by in the other joints must not be saved as if it were real."""
    ur3 = np.array([[0.0, -90, 90, -90, -90, 0], [30.0, -120, 60, -60, -60, 30]])
    found = compare(ur3, ur3 + [37, 7, -7, 8, 6, 0], exact=True)
    assert found.offset_deg == (37, 0, 0, 0, 0, 0)
    with pytest.raises(CalibrationError, match="J2 has an offset of 20"):
        compare(ur3, ur3 + [37, 20, 0, 0, 0, 0], exact=True)
