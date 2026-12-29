"""Nothing may move the real FR5 before every condition is met, whichever way it is started."""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from vla_fr5 import cli, drivers, gate
from vla_fr5.bench import history as history_module
from vla_fr5.bench import tests
from vla_fr5.bench.history import History
from vla_fr5.bench.setup import Bench
from vla_fr5.bench.talk import Verdict
from vla_fr5.config import ConfigError, load_config
from vla_fr5.interfaces import DriverError

REAL = (
    "leader.ip=192.0.2.10", "follower.ip=192.0.2.11", "inputs.hold.driver=my_pedal:Pedal",
    "mapping.calibrated=today", "workspace.enabled=true", "workspace.min_tool_height_mm=50.0",
    "workspace.tool_offset_mm=[0,0,150]", "motion.max_speed_deg_s=10.0",
)  # fmt: skip
DAILY = [{"name": name, "status": "ok", "text": ""} for name in tests.DAILY]
FULL = {j: 10.0 for j in range(1, 7)}
FAST = (
    "motion.max_speed_deg_s=60.0", "motion.max_accel_deg_s2=150.0", "motion.fault_decel_deg_s2=300",
)  # fmt: skip


def real(*more):
    return load_config(None, (*REAL, *more))


@pytest.fixture
def history(tmp_path):
    return History(tmp_path / "history.jsonl")


@pytest.fixture
def phase_4(monkeypatch):
    """As if phase 4 were approved. Everything else must still hold."""
    monkeypatch.setattr(drivers, "check_motion_lock", lambda *_: None)


def passed(history, name, config=None, status="ok", model=None, tested=None):
    """A result as the page writes it. A test with motion was done with every joint at the limit."""
    test = tests.BY_NAME[name]
    results = DAILY if name == "stops" else []
    if tested is None:
        tested = FULL if test.covers else {}
    data = {"model": model, "tested": tested if status != "fail" else {}}
    if name == "answers":
        data["slower"] = 1
    verdict = Verdict(status, "", data)
    history.add(name, config or real(), verdict, results, [int(j) for j in tested])


def everything_before(history, name, config=None, model=None, without=()):
    for before in gate.needed(name):
        if before not in without:
            passed(history, before, config, model=model)


def follow(config, history):
    """For the first time, and so slowly."""
    gate.check("follow", config, history, None, (6,), tests.FIRST_SPEED)


def edit(history, change):
    """Change every line of the file, as time or another computer would."""
    lines = [json.loads(line) | change for line in history.path.read_text().splitlines()]
    history.path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_the_lock_comes_first(history):
    everything_before(history, "trials", model="m")
    with pytest.raises(ConfigError, match="locked until Phase 4"):
        follow(real(), history)


@pytest.mark.parametrize("name", [t.name for t in tests.TESTS if t.moves])
def test_every_test_before_must_be_passed(history, phase_4, name):
    needed = gate.needed(name)
    assert {"connections", "joints", "calibration", "stops"} <= {*needed} or name == "gripper"
    if name not in ("one_joint", "gripper"):
        assert {"rehearsal", "computer", "one_joint"} <= {*needed}
    if name not in ("one_joint", "every_stop", "gripper"):
        assert "every_stop" in needed
    joints, speed = None, None
    if name in ("one_joint", "every_stop", "follow"):
        joints = (6,)
    if tests.BY_NAME[name].covers:  # its first time
        speed = tests.FIRST_SPEED
    for before in needed:
        title = tests.BY_NAME[before].title
        with pytest.raises(gate.NotTested, match=f'"{title}"') as e:
            gate.check(name, real(), history, "m", joints, speed)
        assert e.value.test == before
        passed(history, before, status="fail", model="m")
        with pytest.raises(gate.NotTested, match=f'"{title}"'):
            gate.check(name, real(), history, "m", joints, speed)
        passed(history, before, model="m")
    gate.check(name, real(), history, "m", joints, speed)


def test_changed_settings_need_new_tests(history, phase_4):
    everything_before(history, "follow")
    follow(real(), history)
    gate.check("follow", real("motion.joints=[6]", "motion.max_speed_deg_s=5.0"), history)
    for change in (
        "leader.ip=192.0.2.99", "mapping.offset_deg=[0,0,0,0,0,90]",
        "inputs.hold.driver=other:Pedal", "safety.max_servo_queue=9", "leader.payload_kg=1",
        "workspace.min_tool_height_mm=0.0", "motion.max_accel_deg_s2=100.0",
    ):  # fmt: skip
        with pytest.raises(gate.NotTested):
            follow(real(change), history)


# --- what was tested is only what really moved


def test_a_slow_test_of_one_joint_opens_nothing_else(history, phase_4):
    """J6 at 5 deg/s says nothing about all joints at 60."""
    fast = real(*FAST)
    everything_before(history, "follow", fast, without=("one_joint", "every_stop"))
    passed(history, "one_joint", fast, tested={6: 5.0})
    passed(history, "every_stop", fast, tested={6: 5.0})
    gate.check("follow", fast, history, None, (6,), 5.0)
    with pytest.raises(gate.NotTested, match="not passed yet with J1, J2, J3, J4, J5"):
        gate.check("follow", fast, history)
    with pytest.raises(gate.NotTested, match="J6 at 5 deg/s only, and 30 deg/s are needed"):
        gate.check("follow", fast, history, None, (6,), 60.0)


def test_recording_needs_every_joint_at_the_real_speed(history, phase_4):
    everything_before(history, "record", without=("follow", "stopping"))
    passed(history, "stopping")
    passed(history, "follow", tested={j: 10.0 for j in (4, 5, 6)})
    with pytest.raises(gate.NotTested, match="not passed yet with J1, J2, J3"):
        gate.check("record", real(), history)
    passed(history, "follow", tested={1: 10.0, 2: 10.0, 3: 6.0})
    with pytest.raises(gate.NotTested, match="J3 at 6 deg/s only, and 10 deg/s are needed"):
        gate.check("record", real(), history)
    passed(history, "follow", tested={3: 10.0})
    gate.check("record", real(), history)
    # The same tests are not enough for a higher limit.
    with pytest.raises(gate.NotTested, match="20 deg/s are needed"):
        gate.check("record", real("motion.max_speed_deg_s=20.0"), history)


def test_the_stopping_distance_counts_for_the_joints_it_was_measured_with(history, phase_4):
    everything_before(history, "record", without=("stopping",))
    passed(history, "stopping", tested={6: 10.0})
    with pytest.raises(gate.NotTested, match="not passed yet with J1"):
        gate.check("record", real(), history)
    passed(history, "stopping", tested={1: 10.0})
    gate.check("record", real(), history)


@pytest.mark.parametrize(("tested", "allowed"), [(1, (1, 2, 4)), (2, (2, 4)), (4, (4,))])
def test_a_model_that_answers_in_time_only_when_slow_stays_slow(history, phase_4, tested, allowed):
    everything_before(history, "trials", model="m")
    data = {"model": "m", "slower": tested}
    history.add("answers", real(), Verdict("ok", "", data), [])
    for slower in (1, 2, 4):
        if slower in allowed:
            gate.check("trials", real(), history, "m", slower=slower)
        else:
            with pytest.raises(gate.NotTested, match="too late for this speed") as e:
                gate.check("trials", real(), history, "m", slower=slower)
            assert e.value.test == "answers"


def test_the_order_in_the_guide_works_with_the_speeds_that_the_page_suggests(history, phase_4):
    """docs/FIRST_MOTION.md, steps 3 to 7, when somebody changes only the joint."""
    everything_before(history, "one_joint")

    def step(name, *joints):
        default = {f["name"]: f["default"] for f in tests.BY_NAME[name].fields if "default" in f}
        speed = float(default["speed"])
        gate.check(name, real(), history, None, joints, speed)
        passed(history, name, tested={j: speed for j in joints})

    step("one_joint", 6)
    step("every_stop", 6)
    for j in (5, 4, 3, 2, 1):
        step("one_joint", j)
    for j in (6, 5, 4, 3, 2, 1):
        step("follow", j)
    step("follow", *range(1, 7))
    step("stopping", 6)
    step("stopping", 1)
    step("repeatability", *range(1, 7))


def test_the_big_joints_wait_until_every_stop_has_worked(history, phase_4):
    everything_before(history, "one_joint")
    gate.check("one_joint", real(), history, None, (6,), 5.0)
    with pytest.raises(gate.NotTested, match='"One joint by itself"'):
        gate.check("one_joint", real(), history, None, (1,), 5.0)
    passed(history, "one_joint", tested={6: 5.0})
    with pytest.raises(gate.NotTested, match='"Every way to stop, while it moves"'):
        gate.check("one_joint", real(), history, None, (1,), 5.0)
    passed(history, "every_stop", tested={6: 5.0})
    gate.check("one_joint", real(), history, None, (1,), 5.0)


def test_a_speed_is_raised_in_steps(history, phase_4):
    fast = real(*FAST)
    everything_before(history, "one_joint", fast)
    with pytest.raises(ConfigError, match="J6 may move at 5 deg/s at most"):
        gate.check("one_joint", fast, history, None, (6,), 5.1)
    for speed, allowed in ((5.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0)):
        gate.check("one_joint", fast, history, None, (6,), speed)
        passed(history, "one_joint", fast, tested={6: speed})
        if allowed < 60:
            with pytest.raises(ConfigError, match=f"J6 may move at {allowed:g} deg/s at most"):
                gate.check("one_joint", fast, history, None, (6,), 60.0)
    gate.check("one_joint", fast, history, None, (6,), 60.0)


def test_a_failure_takes_back_what_that_joint_had_passed(history):
    passed(history, "one_joint")
    history.add("one_joint", real(), Verdict("fail", "it shook"), [], [3])
    assert history.tested("one_joint", real()) == {j: 10.0 for j in (1, 2, 4, 5, 6)}
    assert history.missing("one_joint", real()) == "not passed yet with J3"
    history.add("one_joint", real(), Verdict("fail", "which joint is unknown"), [])
    assert history.tested("one_joint", real()) == {}


# --- another day, another computer, another robot


def test_the_stops_must_be_tested_today(history, phase_4):
    everything_before(history, "follow")
    yesterday = (datetime.now().astimezone() - timedelta(days=1)).isoformat(timespec="seconds")
    edit(history, {"time": yesterday})
    everyone = "Pedal, Pedal unplugged, FR5 emergency stop, UR3 emergency stop"
    with pytest.raises(ConfigError, match=f"not tested today: {everyone}"):
        follow(real(), history)
    # The short version for one day is enough, but it never replaces the whole test.
    history.add("stops", real(), Verdict("skip", ""), DAILY[:3])
    with pytest.raises(ConfigError, match="not tested today: UR3 emergency stop"):
        follow(real(), history)
    history.add("stops", real(), Verdict("ok", "", {"part": "daily"}), DAILY)
    follow(real(), history)
    bad = [{**DAILY[2], "status": "fail"}]
    history.add("stops", real(), Verdict("fail", "", {"part": "daily"}), bad)  # later that day
    with pytest.raises(ConfigError, match="FR5 emergency stop"):
        follow(real(), history)


def test_a_short_version_alone_is_not_enough(history, phase_4):
    everything_before(history, "follow", without=("stops",))
    history.add("stops", real(), Verdict("ok", "", {"part": "daily"}), DAILY)
    with pytest.raises(ConfigError, match='first pass the test "Stops and cables"'):
        follow(real(), history)


def test_the_cameras_must_be_tested_today(history, phase_4):
    for name in ("record", "test_recording", "trials"):
        assert "cameras" in gate.needed(name)
    everything_before(history, "record")
    yesterday = (datetime.now().astimezone() - timedelta(days=1)).isoformat(timespec="seconds")
    edit(history, {"time": yesterday})
    history.add("stops", real(), Verdict("ok", "", {"part": "daily"}), DAILY)
    follow(real(), history)  # it uses no camera
    with pytest.raises(gate.NotTested, match='"Cameras" was not passed today'):
        gate.check("record", real(), history)
    passed(history, "cameras")
    gate.check("record", real(), history)


def test_another_computer_needs_its_own_tests(history, phase_4, monkeypatch):
    everything_before(history, "follow")
    monkeypatch.setattr(history_module, "this_computer", lambda: "another")
    with pytest.raises(ConfigError, match='first pass the test "Connections"'):
        follow(real(), history)


def test_exchanged_hardware_needs_new_tests(history, phase_4):
    everything_before(history, "follow")
    history.exchanged("new gripper")
    with pytest.raises(ConfigError, match='first pass the test "Connections"'):
        follow(real(), history)


def test_another_firmware_is_noticed_by_itself(history, phase_4):
    def connected(version):
        data = {"hardware": {"UR3": "CB3, PolyScope 3.15", "FR5": version}}
        history.add("connections", real(), Verdict("ok", "", data), [])

    connected("firmware 3.8.3")
    everything_before(history, "follow", without=("connections",))
    connected("firmware 3.8.3")
    follow(real(), history)
    connected("firmware 3.8.4")
    with pytest.raises(ConfigError, match='first pass the test "Stops and cables"'):
        follow(real(), history)
    assert "was firmware 3.8.3" in history.lines()[-2]["summary"]


def test_half_a_line_from_a_crash_spoils_nothing(history, phase_4):
    everything_before(history, "follow")
    whole = history.path.read_text()
    history.path.write_text(whole + '{"time": "2026-12-23T10:00:00+07:00", "test": "fol')
    assert history.damaged() == 1
    follow(real(), history)
    history.add("follow", real(), Verdict("ok", "", {"tested": FULL}), [])
    assert history.damaged() == 1 and history.lines()[-1]["test"] == "follow"


def test_every_model_needs_its_own_tests(history, phase_4):
    everything_before(history, "trials", model="pi05")
    gate.check("trials", real(), history, "pi05")
    for other in ("groot", ""):
        with pytest.raises(ConfigError, match="with this model"):
            gate.check("trials", real(), history, other)


# --- the settings, and every way to start


def test_the_length_of_the_tool_must_be_known(phase_4, history):
    everything_before(history, "follow")
    with pytest.raises(ConfigError, match="tool_offset_mm is still zero"):
        follow(real("workspace.tool_offset_mm=[0,0,0]"), history)
    drivers.check_motion_setup(real("workspace.tool_offset_mm=[0,0,0]", "workspace.no_tool=true"))
    with pytest.raises(ConfigError, match="gives the length of a tool"):
        real("workspace.no_tool=true")


@pytest.mark.parametrize(
    "command",
    [["teleop"], ["record", "datasets/x"], ["replay", "datasets/x", "0"], ["run", "results/x"]],
    ids=lambda c: c[0],
)
def test_every_command_asks_the_gate(command, monkeypatch, tmp_path, capsys):
    settings = [x for s in REAL for x in ("--set", s)]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli, "HISTORY", tmp_path / "history.jsonl")
    assert cli.main([*command, "--enable-motion", *settings]) == 2
    assert "locked until Phase 4" in capsys.readouterr().err
    if command[0] != "run":  # it asks once it knows the model, see test_run_model
        monkeypatch.setattr(drivers, "check_motion_lock", lambda *_: None)
        assert cli.main([*command, "--enable-motion", *settings]) == 2
        assert "first pass the test" in capsys.readouterr().err


def test_the_gate_is_asked_again_after_the_checklist(monkeypatch):
    """The list may stay open over night, or while someone changes the settings."""
    asked = []
    monkeypatch.setattr(cli.gate, "check", lambda *a: asked.append(a[0]))
    monkeypatch.setattr(cli.gate, "confirm", lambda word: asked.append("confirmed"))
    cli.ask_first("record", real(), True)
    assert asked == ["confirmed", "record"]


@pytest.mark.parametrize("answer", ["", "yes", EOFError()])
def test_without_the_typed_word_nothing_starts(answer):
    def ask(_):
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(ConfigError, match="Nothing moved"):
        gate.confirm("follow", ask)
    gate.confirm("follow", lambda _: "follow")


@pytest.mark.parametrize("name", ["connections", "state", "joints", "calibration", "computer"])
def test_the_ur3_becomes_loose_only_after_the_setup(history, tmp_path, monkeypatch, capsys, name):
    """The rehearsal moves no FR5, but an arm with a wrong weight sinks all the same."""
    rehearsal, title = tests.BY_NAME["rehearsal"], tests.BY_NAME[name].title
    b = Bench(real(), {}, False, history=history)
    everything_before(history, "rehearsal", without=(name,))
    with pytest.raises(gate.NotTested, match=f'first pass the test "{title}"') as e:
        tests.check_allowed(rehearsal, b)
    assert e.value.test == name
    passed(history, name, status="fail")
    with pytest.raises(gate.NotTested, match="was not passed"):
        tests.check_allowed(rehearsal, b)
    # The dry run in a terminal makes it loose too.
    monkeypatch.setattr(cli, "HISTORY", history.path)
    settings = [x for s in REAL for x in ("--set", s)]
    assert cli.main(["teleop", *settings]) == 2
    assert title in capsys.readouterr().err
    passed(
        history,
        name,
        real(
            "leader.ip=192.0.2.99",
            "motion.max_accel_deg_s2=49",
            "mapping.offset_deg=[90,0,0,0,0,0]",
        ),
    )
    with pytest.raises(gate.NotTested):  # not with these settings
        tests.check_allowed(rehearsal, b)
    passed(history, name)
    tests.check_allowed(rehearsal, b)


def test_nobody_is_surprised_by_a_loose_ur3():
    asked = []
    gate.hold_the_ur3(real(), asked.append)
    assert "Hold the UR3 now" in asked[0]
    gate.hold_the_ur3(drivers.with_mocks(real()), asked.append)
    assert len(asked) == 1

    def nobody(_):
        raise EOFError

    with pytest.raises(ConfigError, match="Nothing started"):
        gate.hold_the_ur3(real(), nobody)


def test_stand_ins_need_none_of_this(history):
    gate.check("follow", drivers.with_mocks(real()), history)


def test_a_dry_run_needs_none_of_this(history):
    b = Bench(real(), {"dry": True}, motion=False, history=history)
    tests.check_allowed(tests.BY_NAME["replay"], b)


def test_a_script_cannot_go_around_the_lock():
    """The control process itself refuses, whoever starts it."""
    from vla_fr5.process import ControlProcess
    from vla_fr5.session import TeleopSession

    for start in (ControlProcess, TeleopSession):
        with pytest.raises(ConfigError, match="locked until Phase 4"):
            start(real(), enable_motion=True)
        start(real(), enable_motion=False)  # reading, and dry runs
    with pytest.raises(ConfigError, match="locked until Phase 4"):
        drivers.make_follower(real(), enable_motion=True)


@pytest.mark.parametrize("driver", ["my_robot:MyFr5", "vla_fr5.fr5:Fr5Follower", "fr5_fairino"])
def test_the_lock_holds_for_a_driver_with_any_name(driver):
    config = real(f"follower.driver={driver}")
    with pytest.raises(ConfigError, match="locked until Phase 4"):
        drivers.check_motion_lock(config, True)


# --- found in the second review: docs/REVIEW_2.md


@pytest.mark.parametrize("change", ["model", "firmware", "control box", "generation"])
def test_an_exchanged_fr5_is_noticed_through_its_real_driver(history, phase_4, monkeypatch, change):
    """The page asks a made-up FR5, with the maker's own SDK."""
    from fake_fr5 import SDK, FakeFr5

    if not SDK.exists():
        pytest.skip("needs sim/fetch.sh")
    from vla_fr5 import fr5
    from vla_fr5.bench.setup import hardware

    fake = FakeFr5()
    monkeypatch.setattr(fr5, "COMMAND_PORT", fake.command_port)
    monkeypatch.setattr(fr5, "STATUS_PORT", fake.status_port)
    config = real("follower.ip=127.0.0.1", f"follower.options.sdk_path={SDK}")

    def connect():
        mock = replace(config, leader=replace(config.leader, driver="mock"))
        b = Bench(mock, history=history)
        hardware(b)
        history.add("connections", config, Verdict("ok", "", b.facts), [])

    try:
        connect()
        everything_before(history, "follow", config, without=("connections",))
        connect()
        follow(config, history)
        if change == "firmware":
            fake.answers["GetSoftwareVersion"] = [0, "FR5", "V3.8.3.1", "QX"]
        elif change == "model":
            fake.answers["GetSoftwareVersion"] = [0, "FR10", "V3.8.3", "QX"]
        elif change == "control box":
            fake.answers["GetSoftwareVersion"] = [0, "FR5", "V3.8.3", "QY"]
        else:
            fake.generation = "V5.0"
        connect()
        with pytest.raises(gate.NotTested):
            follow(config, history)
    finally:
        fake.close()


def test_the_robots_that_answer_must_be_the_tested_ones(history):
    """What the control process compares with. A line of another computer says nothing here."""
    assert history.robots() == {}
    robots = {"UR3": "CB3", "FR5": "firmware 3.8.3"}
    history.add("connections", real(), Verdict("ok", "", {"hardware": robots}), [])
    assert history.robots() == robots
    other = {"computer": "another", "hardware": {"UR3": "CB3", "FR5": "firmware 3.7.8"}}
    line = json.loads(history.path.read_text().splitlines()[-1]) | other
    with history.path.open("a") as file:
        file.write(json.dumps(line) + "\n")
    assert history.robots() == robots
    # So the same FR5 as before is no exchanged one, and the tests of this computer still count.
    everything_before(history, "follow", without=("connections",))
    history.add("connections", real(), Verdict("ok", "", {"hardware": robots}), [])
    assert not any(line["test"] == "exchanged" for line in history.lines())
    history.exchanged("a new gripper")
    assert history.robots() == {}


def test_a_robot_that_does_not_tell_its_version_is_a_failure(monkeypatch):
    from vla_fr5.bench.setup import hardware
    from vla_fr5.mocks import MockFollower, MockLeader

    monkeypatch.setattr(drivers, "is_mock", lambda name: False)
    monkeypatch.setattr(drivers, "make_leader", lambda config: MockLeader())
    monkeypatch.setattr(drivers, "make_follower", lambda config, enable_motion: MockFollower())
    with pytest.raises(DriverError, match="UR3 does not tell its model"):
        hardware(Bench(load_config()))


def test_after_a_failure_no_test_moves_all_joints(history, phase_4):
    """Repeatability moves all joints at once, as following does."""
    everything_before(history, "record")
    gate.check("repeatability", real(), history)
    passed(history, "follow", status="fail")
    for name in ("repeatability", "record", "replay"):
        with pytest.raises(gate.NotTested) as e:
            gate.check(name, real(), history)
        assert e.value.test == "follow"


@pytest.mark.parametrize("name", ["one_joint", "every_stop", "stopping", "follow"])
def test_a_failure_is_not_forgotten_with_the_old_settings(history, phase_4, name):
    """It failed with other settings. Going back to the old ones does not make the FR5 safe."""
    before, other = real(), real("motion.max_accel_deg_s2=60.0")
    everything_before(history, "record", before)
    everything_before(history, "record", other, without=(name,))
    history.add(name, other, Verdict("fail", "the FR5 went on"), [], [6])
    for again in ("computer", "rehearsal"):
        passed(history, again, before)
    with pytest.raises(gate.NotTested, match="not passed yet with J6") as e:
        gate.check("record", before, history)
    assert e.value.test == name


def test_a_stop_that_failed_today_counts_with_all_settings(history, phase_4):
    everything_before(history, "follow")
    bad = [*DAILY[:2], {**DAILY[2], "status": "fail"}, DAILY[3]]
    other = real("safety.max_servo_queue=9")
    history.add("stops", other, Verdict("fail", "", {"part": "daily"}), bad)
    with pytest.raises(ConfigError, match="not tested today: FR5 emergency stop"):
        follow(real(), history)


def test_a_new_tool_needs_every_test_with_motion_again(history, phase_4):
    bare = real("workspace.tool_offset_mm=[0,0,0]", "workspace.no_tool=true")
    everything_before(history, "record", bare)
    gate.check("record", bare, history)
    passed(history, "rehearsal")
    for name in ("one_joint", "every_stop", "follow", "stopping"):
        with pytest.raises(gate.NotTested) as e:
            gate.check("record", real(), history)
        assert e.value.test == name
        passed(history, name)
    gate.check("record", real(), history)


def test_lines_that_somebody_has_edited_count_as_nothing(history, phase_4):
    everything_before(history, "follow")
    lines = [json.loads(x) for x in history.path.read_text().splitlines()]
    for line in lines:
        del line["settings"]
    history.path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(gate.NotTested):
        follow(real(), history)


def test_all_joints_are_six_joints_whatever_the_settings_say(history, phase_4):
    """The permission was only for J6 then, but the movement was for all of them."""
    only_6 = real("motion.joints=[6]")
    test = tests.BY_NAME["follow"]
    for choice, joints in ((0, tests.ALL), (3, (3,))):
        params = {"joint": choice, "speed": 5.0}
        assert tests.asked(test, only_6, params) == (joints, 5.0)
    assert tests.asked(tests.BY_NAME["record"], only_6, {})[0] == (6,)
    everything_before(history, "follow", only_6, without=("one_joint", "every_stop"))
    for name in ("one_joint", "every_stop"):
        passed(history, name, only_6, tested={6: 5.0})
    b = Bench(only_6, {"joint": 6, "speed": 5.0}, True, history=history)
    tests.check_allowed(test, b)
    b.params["joint"] = 0
    with pytest.raises(gate.NotTested, match="J1, J2, J3, J4, J5"):
        tests.check_allowed(test, b)


def test_every_way_to_stop_is_no_faster_than_what_j6_has_passed(history, phase_4):
    config = real()
    everything_before(history, "one_joint", config)
    passed(history, "one_joint", config, tested={6: 2.0})
    gate.check("every_stop", config, history, None, (6,), 5.0)
    passed(history, "every_stop", config, tested={6: 5.0})
    with pytest.raises(gate.NotTested, match="J6 at 2 deg/s only, and 5 deg/s are needed"):
        gate.check("every_stop", config, history, None, (6,), 10.0)
    passed(history, "one_joint", config, tested={6: 5.0})
    gate.check("every_stop", config, history, None, (6,), 10.0)
    history.add("every_stop", config, Verdict("fail", "it went on"), [], [6])
    with pytest.raises(ConfigError, match="J6 may move at 5 deg/s at most"):  # its own first time
        gate.check("every_stop", config, history, None, (6,), 10.0)


@pytest.mark.parametrize("change", [None, "safety.deadline_miss_s=0.03"])
def test_a_daily_test_that_broke_off_takes_back_what_it_did_not_reach(history, change):
    """It failed before it said which stop was wrong. The passes from the morning do not stand."""
    today = datetime.now().astimezone().date().isoformat()
    history.add("stops", real(), Verdict("ok", "", {"part": "daily"}), DAILY)
    config = real(change) if change else real()
    history.add("stops", config, Verdict("fail", "the UR3 does not answer"), DAILY[:1])
    assert history.passed_on(today, real()) == {"Pedal"}


@pytest.mark.parametrize("name", ["stops", "one_joint"])
@pytest.mark.parametrize(("older", "newer"), [("ok", "fail"), ("fail", "ok"), ("fail", "fail")])
def test_an_older_run_that_ends_later_overrules_nothing(history, name, older, newer):
    """Two pages are open, or one was left alone. What failed counts whenever it ended."""
    today = datetime.now().astimezone().date().isoformat()
    runs = [(history.begin(name, real(), [6]), older), (history.begin(name, real(), [6]), newer)]
    history.current = ""
    for run, status in reversed(runs):
        results = [{**x, "status": status} for x in DAILY[:1]] + DAILY[1:]
        data = {"tested": {6: 5.0} if status == "ok" else {}}
        history.add(name, real(), Verdict(status, "", data), results, [6], run)
    assert history.last(real())[name]["status"] == "fail"
    assert not history.tested(name, real())
    assert "Pedal" not in history.passed_on(today, real()) and len(history.finished()) == 2


# --- found in the sixth review: docs/REVIEW_6.md


@pytest.mark.parametrize("name", ["one_joint", "every_stop", "follow", "stopping"])
def test_a_test_that_was_stopped_while_the_fr5_moved_has_to_be_done_again(history, name):
    """Somebody saw something, and pressed Stop in place of answering a question."""
    passed(history, name)
    before = history.tested(name, real())
    history.add(name, real(), Verdict("skip", "", {"again": False}), [], [6])
    assert history.tested(name, real()) == before
    history.add(name, real(), Verdict("skip", "", {"again": True}), [], [6])
    assert history.tested(name, real()) == {j: v for j, v in before.items() if j != 6}


def test_a_rehearsal_that_was_stopped_opens_no_motion(history, phase_4):
    everything_before(history, "one_joint")
    gate.check("one_joint", real(), history, None, (6,), 5.0)
    history.add("rehearsal", real(), Verdict("skip", "Stopped", {"again": True}), [])
    with pytest.raises(gate.NotTested, match="was not passed: Stopped") as e:
        gate.check("one_joint", real(), history, None, (6,), 5.0)
    assert e.value.test == "rehearsal"
    passed(history, "rehearsal")
    gate.check("one_joint", real(), history, None, (6,), 5.0)


def test_stops_that_were_stopped_early_count_only_as_far_as_they_got(history):
    """In the morning everything worked. Later somebody ended the test at the first stop."""
    today = datetime.now().astimezone().date().isoformat()
    history.add("stops", real(), Verdict("ok", "", {"part": "daily"}), DAILY)
    history.add("stops", real(), Verdict("skip", "", {"part": "daily", "again": True}), DAILY[:2])
    assert history.passed_on(today, real()) == {"Pedal", "Pedal unplugged"}


@pytest.mark.parametrize("name", ["stops", "follow", "connections"])
def test_a_test_that_began_before_an_exchange_says_nothing_about_the_new_one(history, name):
    """Another page has written down the exchange meanwhile."""
    today = datetime.now().astimezone().date().isoformat()
    run = history.begin(name, real(), [6])
    History(history.path).exchanged("another pedal")
    history.current = ""
    data = {"tested": {6: 10.0} if name == "follow" else {}}
    history.add(name, real(), Verdict("ok", "", data), DAILY, [6], run)
    assert name not in history.last(real()) and not history.passed_on(today, real())
    assert not history.tested(name, real())
    passed(history, name)
    assert name in history.last(real())


def test_the_test_that_notices_another_firmware_counts_itself(history):
    def connected(version):
        run = history.begin("connections", real())
        history.current = ""
        data = {"hardware": {"FR5": version}}
        history.add("connections", real(), Verdict("ok", "", data), [], run=run)

    connected("3.8.3")
    passed(history, "stops")
    connected("3.8.4")
    assert set(history.last(real())) == {"connections"}
    assert history.robots() == {"FR5": "3.8.4"}


def test_what_follows_the_ur3_is_no_faster_than_the_stops_that_were_tried(history, phase_4):
    """Every way to stop was tried at 5 deg/s, and then everything was allowed up to 60."""
    fast = real(*FAST)
    everything_before(history, "record", fast, without=("every_stop",))
    for name in ("one_joint", "follow", "stopping"):
        passed(history, name, fast, tested={j: 60.0 for j in tests.ALL})
    passed(history, "every_stop", fast, tested={6: 5.0})
    gate.check("follow", fast, history, None, (6,), 5.0)
    gate.check("one_joint", fast, history, None, (1,), 10.0)  # the next step
    for name, joints, speed in (
        ("one_joint", (1,), 11.0), ("follow", (6,), 10.0), ("stopping", (1,), 10.0),
        ("record", None, None), ("replay", None, None),
    ):  # fmt: skip
        with pytest.raises(gate.NotTested) as e:
            gate.check(name, fast, history, None, joints, speed)
        assert e.value.test == "every_stop"
    gate.check("every_stop", fast, history, None, (6,), 10.0)
    passed(history, "every_stop", fast, tested={6: 60.0})
    gate.check("record", fast, history)


def test_every_way_to_stop_can_be_tried_at_every_speed_that_can_be_set():
    limits = {t.name: f["max"] for t in tests.TESTS for f in t.fields if f["name"] == "speed"
              and f["kind"] == "number"}  # fmt: skip
    assert limits["every_stop"] == limits["follow"] == limits["one_joint"] == 60


def test_all_joints_follow_only_after_each_one_did_by_itself(history, phase_4):
    """A joint that was calibrated the wrong way round shows itself when it moves alone."""
    everything_before(history, "follow")
    for j in tests.ALL:
        with pytest.raises(gate.NotTested, match=f"first let J{j} follow the UR3 by itself"):
            gate.check("follow", real(), history, None, tests.ALL, 5.0)
        gate.check("follow", real(), history, None, (j,), 5.0)
        passed(history, "follow", tested={j: 5.0})
    gate.check("follow", real(), history, None, tests.ALL, 5.0)


MIXED = ("follower.driver=mock", "leader.payload_kg=0")


@pytest.mark.parametrize("motion", [True, False])
@pytest.mark.parametrize("name", ["follow", "record"])
def test_a_stand_in_for_the_fr5_makes_no_real_ur3_loose_too_early(
    history, monkeypatch, name, motion
):
    monkeypatch.setattr(cli, "HISTORY", history.path)
    config = real(*MIXED)
    with pytest.raises(gate.NotTested, match='first pass the test "This computer"'):
        cli.open_gate(name, config, motion)
    b = Bench(config, {"joint": 6}, True, history=history)
    with pytest.raises(gate.NotTested):
        tests.check_allowed(tests.BY_NAME[name], b)
    everything_before(history, "rehearsal", config)
    cli.open_gate(name, config, motion)
    tests.check_allowed(tests.BY_NAME[name], b)
    assert set(gate.STEERED) >= {t.name for t in tests.TESTS if t.loose}


def test_no_real_gripper_moves_without_the_word_for_motion(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_record", lambda *_: 1 / 0, raising=False)
    settings = ["follower.driver=mock", "leader.driver=mock", "leader.freedrive_driver=mock",
                "gripper.driver=my_gripper:Gripper", "inputs.hold.driver=mock"]  # fmt: skip
    options = [x for s in settings for x in ("--set", s)]
    assert cli.main(["record", str(tmp_path / "x"), *options]) == 2
    text = capsys.readouterr().err
    assert "needs --enable-motion" in text and "the gripper" in text and "FR5" not in text


def test_nobody_is_surprised_by_a_real_gripper_beside_a_stand_in():
    asked = []
    config = real(*MIXED, "gripper.driver=my_gripper:Gripper")
    gate.mind_the_gripper(config, asked.append)
    assert "gripper will move" in asked[0]
    gate.mind_the_gripper(real(*MIXED), asked.append)
    assert len(asked) == 1

    def nobody(_):
        raise EOFError

    with pytest.raises(ConfigError, match="nobody confirmed"):
        gate.mind_the_gripper(config, nobody)


@pytest.mark.parametrize("motion", [True, False])
def test_the_question_about_the_fingers_comes_before_the_start(monkeypatch, motion):
    asked = []
    monkeypatch.setattr(gate, "mind_the_gripper", lambda config: asked.append("fingers"))
    monkeypatch.setattr(gate, "hold_the_ur3", lambda config: asked.append("UR3"))
    cli.ask_first("follow", real(*MIXED, "gripper.driver=my_gripper:Gripper"), motion)
    assert asked == ["fingers"] * motion + ["UR3"]


def test_every_text_gives_the_emergency_stop_to_a_second_person():
    """Whoever steers has no hand free, and looks at the task instead of the FR5."""
    from vla_fr5 import replay, run_model
    from vla_fr5.bench import motion

    for text in (gate.BEFORE[0], motion.BEFORE[0], replay.CHECKLIST, run_model.CHECKLIST):
        first = " ".join(text.partition("2. ")[0].split())
        assert "A second person has the emergency stop of the FR5 in their hand" in first
    page = Path(gate.__file__).parent / "web/static/app.js"
    assert "A second person holds its emergency stop" in page.read_text()


def test_settings_that_are_partly_made_up_say_so(monkeypatch, capsys):
    monkeypatch.setattr(gate, "hold_the_ur3", lambda config: None)
    cli.ask_first("follow", real(*MIXED), True)
    assert "ONLY MADE UP in your settings: FR5" in capsys.readouterr().out
    cli.ask_first("follow", drivers.with_mocks(real()), True)
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "driver", ["lerobot", "vla_fr5.remote_model:LeRobotModel", "own_model:Own"]
)
def test_the_address_counts_whatever_the_model_is_called(tmp_path, monkeypatch, driver):
    (tmp_path / "own_model.py").write_text(
        "from vla_fr5.remote_model import LeRobotModel\nclass Own(LeRobotModel): pass\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ConfigError, match="it must be `private`"):
        drivers.check_model_address(
            real(f"model.driver={driver}", "model.address=tcp/127.0.0.1:7447")
        )
    drivers.check_model_address(real(f"model.driver={driver}", "model.address=private"))
    assert drivers.is_lerobot(driver) is (driver != "own_model:Own")


@pytest.mark.parametrize("driver", ["ur3_rtde", "vla_fr5.ur3:Ur3Leader"])
def test_a_missing_address_is_named_whatever_the_driver_is_called(driver):
    config = real(f"leader.driver={driver}")
    config = replace(config, leader=replace(config.leader, ip=None))
    with pytest.raises(ConfigError, match=r"leader.ip is not set"):
        drivers.make_leader(config)


def test_an_unknown_speed_of_the_answers_opens_no_trial(history, phase_4):
    everything_before(history, "trials", model="m")
    history.add("answers", real(), Verdict("ok", "", {"model": "m"}), [])
    with pytest.raises(gate.NotTested, match="nobody knows for which speed") as e:
        gate.check("trials", real(), history, "m", slower=4)
    assert e.value.test == "answers"


@pytest.mark.parametrize(
    ("address", "right"),
    [("private", True), ("tcp/127.0.0.1:7447", False), ("tcp/192.0.2.20:7447", False),
     ("unixsock-stream//tmp/model", False)],
)  # fmt: skip
def test_a_model_at_an_open_address_never_moves_a_real_fr5(history, phase_4, address, right):
    """Nobody can check who answers there. Without motion, it only gives a warning."""
    config = real(f"model.address={address}")
    everything_before(history, "trials", config, model="m")
    if right:
        gate.check("trials", config, history, "m")
        return
    with pytest.raises(ConfigError, match="it must be `private`"):
        gate.check("trials", config, history, "m")
    gate.check("replay", config, history)  # no model has a say in that
    gate.check("trials", drivers.with_mocks(config), history, "m")
