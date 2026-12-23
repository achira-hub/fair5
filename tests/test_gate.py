"""Nothing may move the real FR5 before every condition is met, whichever way it is started."""

import json
from dataclasses import replace
from datetime import datetime, timedelta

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
    verdict = Verdict(status, "", {"model": model, "tested": tested if status != "fail" else {}})
    history.add(name, config or real(), verdict, results, [int(j) for j in tested])


def everything_before(history, name, config=None, model=None, without=()):
    for before in gate.needed(name):
        if before not in without:
            passed(history, before, config, model=model)


def edit(history, change):
    """Change every line of the file, as time or another computer would."""
    lines = [json.loads(line) | change for line in history.path.read_text().splitlines()]
    history.path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_the_lock_comes_first(history):
    everything_before(history, "trials", model="m")
    with pytest.raises(ConfigError, match="locked until Phase 4"):
        gate.check("follow", real(), history)


@pytest.mark.parametrize("name", [t.name for t in tests.TESTS if t.moves])
def test_every_test_before_must_be_passed(history, phase_4, name):
    needed = gate.needed(name)
    assert {"connections", "joints", "calibration", "stops"} <= {*needed} or name == "gripper"
    if name not in ("one_joint", "gripper"):
        assert {"rehearsal", "computer", "one_joint"} <= {*needed}
    if name not in ("one_joint", "every_stop", "gripper"):
        assert "every_stop" in needed
    joints = (6,) if name in ("one_joint", "every_stop") else None
    for before in needed:
        title = tests.BY_NAME[before].title
        with pytest.raises(gate.NotTested, match=f'"{title}"') as e:
            gate.check(name, real(), history, "m", joints)
        assert e.value.test == before
        passed(history, before, status="fail", model="m")
        with pytest.raises(gate.NotTested, match=f'"{title}"'):
            gate.check(name, real(), history, "m", joints)
        passed(history, before, model="m")
    gate.check(name, real(), history, "m", joints)


def test_changed_settings_need_new_tests(history, phase_4):
    everything_before(history, "follow")
    gate.check("follow", real(), history)
    gate.check("follow", real("motion.joints=[6]", "motion.max_speed_deg_s=5.0"), history)
    for change in (
        "leader.ip=192.0.2.99", "mapping.offset_deg=[0,0,0,0,0,90]",
        "inputs.hold.driver=other:Pedal", "safety.max_servo_queue=9", "leader.payload_kg=1",
        "workspace.min_tool_height_mm=0.0", "motion.max_accel_deg_s2=100.0",
    ):  # fmt: skip
        with pytest.raises(gate.NotTested):
            gate.check("follow", real(change), history)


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
    with pytest.raises(ConfigError, match="J6 may move at 10 deg/s at most"):
        gate.check("one_joint", fast, history, None, (6,), 60.0)
    for speed, allowed in ((10.0, 20.0), (20.0, 40.0), (40.0, 80.0)):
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
        gate.check("follow", real(), history)
    # The short version for one day is enough, but it never replaces the whole test.
    history.add("stops", real(), Verdict("skip", ""), DAILY[:3])
    with pytest.raises(ConfigError, match="not tested today: UR3 emergency stop"):
        gate.check("follow", real(), history)
    history.add("stops", real(), Verdict("ok", "", {"part": "daily"}), DAILY)
    gate.check("follow", real(), history)
    bad = [{**DAILY[2], "status": "fail"}]
    history.add("stops", real(), Verdict("fail", "", {"part": "daily"}), bad)  # later that day
    with pytest.raises(ConfigError, match="FR5 emergency stop"):
        gate.check("follow", real(), history)


def test_a_short_version_alone_is_not_enough(history, phase_4):
    everything_before(history, "follow", without=("stops",))
    history.add("stops", real(), Verdict("ok", "", {"part": "daily"}), DAILY)
    with pytest.raises(ConfigError, match='first pass the test "Stops and cables"'):
        gate.check("follow", real(), history)


def test_the_cameras_must_be_tested_today(history, phase_4):
    for name in ("record", "test_recording", "trials"):
        assert "cameras" in gate.needed(name)
    everything_before(history, "record")
    yesterday = (datetime.now().astimezone() - timedelta(days=1)).isoformat(timespec="seconds")
    edit(history, {"time": yesterday})
    history.add("stops", real(), Verdict("ok", "", {"part": "daily"}), DAILY)
    gate.check("follow", real(), history)  # it uses no camera
    with pytest.raises(gate.NotTested, match='"Cameras" was not passed today'):
        gate.check("record", real(), history)
    passed(history, "cameras")
    gate.check("record", real(), history)


def test_another_computer_needs_its_own_tests(history, phase_4, monkeypatch):
    everything_before(history, "follow")
    monkeypatch.setattr(history_module, "this_computer", lambda: "another")
    with pytest.raises(ConfigError, match='first pass the test "Connections"'):
        gate.check("follow", real(), history)


def test_exchanged_hardware_needs_new_tests(history, phase_4):
    everything_before(history, "follow")
    history.exchanged("new gripper")
    with pytest.raises(ConfigError, match='first pass the test "Connections"'):
        gate.check("follow", real(), history)


def test_another_firmware_is_noticed_by_itself(history, phase_4):
    def connected(version):
        data = {"hardware": {"UR3": "CB3, PolyScope 3.15", "FR5": version}}
        history.add("connections", real(), Verdict("ok", "", data), [])

    connected("firmware 3.8.3")
    everything_before(history, "follow", without=("connections",))
    connected("firmware 3.8.3")
    gate.check("follow", real(), history)
    connected("firmware 3.8.4")
    with pytest.raises(ConfigError, match='first pass the test "Stops and cables"'):
        gate.check("follow", real(), history)
    assert "was firmware 3.8.3" in history.lines()[-2]["summary"]


def test_half_a_line_from_a_crash_spoils_nothing(history, phase_4):
    everything_before(history, "follow")
    whole = history.path.read_text()
    history.path.write_text(whole + '{"time": "2026-12-23T10:00:00+07:00", "test": "fol')
    assert history.damaged() == 1
    gate.check("follow", real(), history)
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
        gate.check("follow", real("workspace.tool_offset_mm=[0,0,0]"), history)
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
        gate.check("follow", config, history)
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
            gate.check("follow", config, history)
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
    bad = [{**DAILY[2], "status": "fail"}]
    other = real("safety.max_servo_queue=9")
    history.add("stops", other, Verdict("fail", "", {"part": "daily"}), bad)
    with pytest.raises(ConfigError, match="not tested today: FR5 emergency stop"):
        gate.check("follow", real(), history)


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
        gate.check("follow", real(), history)
