import grp
import os
import pwd
import re
import sys
from types import SimpleNamespace

import pytest
import yaml

from vla_fr5 import config as config_module
from vla_fr5 import drivers
from vla_fr5.bench.history import History
from vla_fr5.config import ConfigError, check_only_ours, load_config
from vla_fr5.dataset_fields import build_features
from vla_fr5.dry_run import DryRunFollower, DryRunGripper
from vla_fr5.fr5 import _load_sdk
from vla_fr5.interfaces import Gripper
from vla_fr5.store import append_line


def test_default_file_is_complete_and_safe(config):
    assert config.motion.max_speed_deg_s == 10
    assert config.safety.align_tolerance_deg == 3
    assert config.limits.high_deg[2] == 160
    assert config.leader.ip is None and config.follower.ip is None


def test_ip_addresses_can_be_set_by_file_and_by_command_line(tmp_path):
    mine = tmp_path / "local.yaml"
    mine.write_text("leader: {ip: 10.0.0.5}\nfollower: {ip: 10.0.0.6}\n")
    config = load_config(mine, ["follower.ip=10.0.0.7"])
    assert (config.leader.ip, config.follower.ip) == ("10.0.0.5", "10.0.0.7")


def test_any_tasks_and_any_cameras(tmp_path):
    mine = tmp_path / "local.yaml"
    camera = {"driver": "mock", "width": 320, "height": 240, "fps": 15, "options": {}}
    mine.write_text(yaml.safe_dump({"tasks": ["fold it", "pour it"], "cameras": {"side": camera}}))
    config = load_config(mine)
    assert config.tasks == ("fold it", "pour it")
    assert list(config.cameras) == ["side"]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("motion.max_sped_deg_s=5", "unknown setting 'motion.max_sped_deg_s'"),
        ("motion.max_speed_deg_s=61", "at most 60"),
        ("motion.max_speed_deg_s=0", "above 0"),
        ("motion.max_tool_speed_mm_s=1001", "at most 1000"),
        ("motion.max_speed_deg_s=.nan", "must be a number"),
        ("motion.max_speed_deg_s=fast", "must be a number"),
        ("motion.max_accel_deg_s2=301", "at most 300"),
        ("motion.fault_decel_deg_s2=40", "at least motion.max_accel_deg_s2"),
        ("motion.rate_hz=500", "62.5 to 125"),
        ("motion.joints=[]", "joints from 1 to 6"),
        ("motion.joints=[0]", "joints from 1 to 6"),
        ("motion.joints=[6, 7]", "joints from 1 to 6"),
        ("motion.joints=[6, 6]", "each once"),
        ("motion.joints=6", "must be a list"),
        ("safety.align_tolerance_deg=6", "at most 5"),
        ("safety.leader_max_age_s=1", "at most 0.1"),
        ("safety.max_tracking_error_deg=90", "at most 15"),
        ("mapping.sign=[1,1,1,1,1,0]", "1 or -1"),
        ("mapping.sign=[1,1,1]", "needs 6 values"),
        ("limits.margin_deg=-1", "negative"),
        ("limits.margin_deg=170", "no usable range"),
        ("inputs.gripper.behaviour=sometimes", "must be one of"),
        ("workspace.enabled=1", "must be bool"),
        ("tasks=[]", "at least one"),
        ("leader", "name=value"),
    ],
)
def test_bad_settings_are_refused_by_name(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=[override])


def test_same_ip_for_both_arms_is_refused():
    with pytest.raises(ConfigError, match="the same"):
        load_config(overrides=["leader.ip=10.0.0.5", "follower.ip=10.0.0.5"])


def test_any_gripper_class_can_be_plugged_in(tmp_path):
    config = load_config(
        overrides=["gripper.driver=spy:SpyGripper", f"gripper.options.log={tmp_path / 'log'}"]
    )
    gripper = drivers.make_gripper(config, enable_motion=True)
    assert isinstance(gripper, Gripper)
    assert type(gripper).__name__ == "SpyGripper"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("gripper.driver=nonsense", "unknown driver 'nonsense'"),
        ("gripper.driver=no_such_module:Thing", "cannot load"),
        ("gripper.driver=vla_fr5.mocks:MockCamera", "is not a Gripper"),
        ("gripper.options.colour=red", "wrong options"),
    ],
)
def test_bad_drivers_are_explained(override, message):
    with pytest.raises(ConfigError, match=message):
        drivers.make_gripper(load_config(overrides=[override]), enable_motion=False)


def test_real_arm_without_an_ip_is_refused(config):
    with pytest.raises(ConfigError, match=r"leader\.ip is not set|arrives in"):
        drivers.make_leader(config)


def test_motion_is_off_unless_asked_for(config):
    config = drivers.with_mocks(config)
    assert isinstance(drivers.make_follower(config, enable_motion=False), DryRunFollower)
    assert isinstance(drivers.make_gripper(config, enable_motion=False), DryRunGripper)
    assert not isinstance(drivers.make_follower(config, enable_motion=True), DryRunFollower)


def test_a_script_does_not_get_a_real_fr5_past_the_lock():
    config = load_config(overrides=["follower.ip=192.0.2.1"])
    with pytest.raises(ConfigError, match="Phase 4"):
        drivers.make_follower(config, enable_motion=True)


def test_a_real_ur3_is_not_set_loose_before_its_weight_is_known():
    def make(*overrides):
        return drivers.make_freedrive(load_config(overrides=["leader.ip=192.0.2.1", *overrides]))

    with pytest.raises(ConfigError, match="payload_kg"):
        make()
    with pytest.raises(ConfigError, match="payload_cog_m"):
        make("leader.payload_kg=0.4")
    assert make("leader.payload_kg=0")
    assert make("leader.payload_kg=0.4", "leader.payload_cog_m=[0,0,0.03]")


@pytest.mark.parametrize(
    ("override", "text"),
    [
        ("motion.max_accel_deg_s2=20", "to stop"),
        ("motion.max_speed_deg_s=60", "to stop"),
        ("safety.max_servo_queue=11", "1 to 10"),
        ("safety.deadline_max_misses=21", "0 to 20"),
        ("safety.max_leader_gap_deg=31", "at most 30"),
        ("safety.hold_max_age_s=0.21", "at most 0.2"),
        ("safety.follower_max_age_s=0.21", "at most 0.2"),
        ("safety.deadline_hard_s=0.11", "at most 0.1"),
        ("leader.payload_cog_m=[0,0,30]", "metres"),
        ("leader.payload_kg=3.5", "0 to 3"),
        ("leader.payload_kg=-1", "0 to 3"),
        ("motion.fault_decel_deg_s2=301", "at most 300"),
        ("motion.smoothing_cutoff_hz=-1", "not be negative"),
        ("motion.settle_s=3", "0 to 2"),
        ("safety.deadline_miss_s=0.06", "at most 0.05"),
        ("safety.max_leader_gap_deg=2", "larger than safety.align_tolerance_deg"),
        ("workspace.min_mm=[0,0,2000]", "below workspace.max_mm"),
        ("workspace={no_tool: true, tool_offset_mm: [0,0,90]}", "gives the length of a tool"),
        ("model.max_gap_deg=31", "at most 30"),
        ("workspace.tool_offset_mm=[0,0,0.15]", "MILLIMETRES"),
        ("workspace.tool_offset_mm=[0,0,9]", "MILLIMETRES"),
        ("workspace.tool_offset_mm=[40,0,0]", "third number is missing"),
        ("workspace.tool_offset_mm=[12,0,0.15]", "MILLIMETRES"),
        ("workspace.tool_offset_mm=[0.03,0,150]", "MILLIMETRES"),
        ("workspace.tool_offset_mm=[40,0,3]", "reaches out by only 3 mm"),
        ("workspace.tool_offset_mm=[0,0,10000]", "the most that this program accepts"),
        ("workspace.tool_offset_mm=[400,0,400]", "the most that this program accepts"),
        ("workspace.min_tool_height_mm=0.05", "MILLIMETRES"),
        ("workspace.min_tool_height_mm=-3000", "cannot even reach"),
        ("dataset.fps=61", "15 to 60"),
        ("dataset.fps=14", "15 to 60"),
        ("dataset.max_episode_s=0", "above 0"),
        ("dataset.max_picture_age_s=0.6", "at most 0.5"),
        ("cameras.wrist.fps=0", "must be > 0"),
        ("cameras.wrist.fps=29.5", "whole number"),
        ("tasks=[' ']", "an instruction is empty"),
        ("tasks=[a, a]", "listed twice"),
        ("motion=5", "must hold named settings"),
        ("cameras=5", "must hold named settings"),
    ],
)
def test_settings_that_weaken_the_safety_too_much_are_refused(override, text):
    with pytest.raises(ConfigError, match=text):
        load_config(overrides=[override])


def test_the_name_of_a_camera_is_a_plain_word(tmp_path):
    camera = {"driver": "mock", "width": 320, "height": 240, "fps": 15, "options": {}}
    for cameras, message in (
        ({"my camera": camera}, "must be a plain name"),
        ({"wrist": {**camera, "zoom": 2}}, r"unknown setting 'cameras.wrist.zoom'"),
        ({"wrist": {"driver": "mock"}}, r"missing setting 'cameras.wrist.width'"),
    ):
        (tmp_path / "local.yaml").write_text(yaml.safe_dump({"cameras": cameras}))
        with pytest.raises(ConfigError, match=message):
            load_config(tmp_path / "local.yaml")


def test_a_file_that_holds_no_settings_is_refused(tmp_path):
    (tmp_path / "local.yaml").write_text("- just\n- a list\n")
    with pytest.raises(ConfigError, match="must hold named settings"):
        load_config(tmp_path / "local.yaml")


def test_an_old_mapping_never_undoes_the_calibration(tmp_path):
    calibration, mine = tmp_path / "calibration.yaml", tmp_path / "local.yaml"
    calibration.write_text("mapping: {calibrated: today}\n")
    mine.write_text("mapping: {sign: [1, 1, 1, 1, 1, 1]}\n")
    with pytest.raises(ConfigError, match="mapping is also set"):
        load_config(mine, (), calibration)
    with pytest.raises(ConfigError, match="mapping is also set"):
        load_config(None, ["mapping.calibrated=never"], calibration)


def test_a_section_that_is_written_twice_is_refused(tmp_path):
    """YAML would keep only the last one, without a word."""
    file = tmp_path / "local.yaml"
    file.write_text("safety: {hold_max_age_s: 0.1}\nmotion: {}\nsafety: {hold_max_age_s: 0.05}\n")
    with pytest.raises(ConfigError, match="'safety' is written twice"):
        load_config(file)


@pytest.mark.parametrize("mock", ["mock", "vla_fr5.mocks:MockButton"])
def test_a_real_follower_never_moves_on_a_mock_pedal(mock):
    config = load_config(overrides=["leader.driver=spy:SpyLeader", f"inputs.hold.driver={mock}"])
    with pytest.raises(ConfigError, match=r"inputs\.hold\.driver is a mock"):
        drivers.check_motion_setup(config)


# --- files that decide what runs here and whether the FR5 may move


@pytest.mark.parametrize("what", ["the file", "its folder", "a folder above"])
def test_settings_that_other_users_can_change_are_refused(tmp_path, what):
    """They name programs that this one starts."""
    folder = tmp_path / "my project" / "my settings"
    folder.mkdir(parents=True)
    file = folder / "local.yaml"
    file.write_text("motion: {max_speed_deg_s: 5}\n")
    assert load_config(file).motion.max_speed_deg_s == 5
    open_one = {"the file": file, "its folder": folder}.get(what, folder.parent)
    open_one.chmod(0o777)
    with pytest.raises(ConfigError, match=f"chmod go-w '{open_one}'"):
        load_config(file)
    if what != "the file":
        open_one.chmod(0o1777)  # like /tmp: others can only change what is theirs
        assert load_config(file)


def test_a_link_to_good_settings_is_only_as_safe_as_its_place(tmp_path, monkeypatch):
    """Whoever can change the link can let it lead to another file at any time."""
    good, place = tmp_path / "good", tmp_path / "place"
    good.mkdir()
    place.mkdir()
    (good / "mine.yaml").write_text("motion: {max_speed_deg_s: 5}\n")
    (good / "second.yaml").symlink_to("mine.yaml")
    link = place / "local.yaml"
    link.symlink_to("../good/second.yaml")
    assert load_config(link).motion.max_speed_deg_s == 5
    place.chmod(0o777)
    with pytest.raises(ConfigError, match=f"can change {place}"):
        load_config(link)

    place.chmod(0o1777)  # like /tmp: everybody can change their own link, and this is not ours
    assert load_config(link)
    good.chmod(0o777)
    with pytest.raises(ConfigError, match=r"can change .*good"):
        load_config(link)
    good.chmod(0o755)
    look = config_module.Path.lstat

    def somebody_elses(path):
        s = look(path)
        if path != link:
            return s
        return SimpleNamespace(st_uid=s.st_uid + 1, st_mode=s.st_mode, st_gid=s.st_gid)

    monkeypatch.setattr(config_module.Path, "lstat", somebody_elses)
    with pytest.raises(ConfigError, match=r"local\.yaml belongs to another user"):
        load_config(link)


def test_a_group_of_one_person_may_write(tmp_path, monkeypatch):
    file = tmp_path / "local.yaml"
    file.write_text("")
    file.chmod(0o664)
    me = pwd.getpwuid(os.getuid()).pw_name
    for name, members, good in ((me, [], True), (me, ["someone"], False), ("students", [], False)):
        group = SimpleNamespace(gr_name=name, gr_mem=members)
        monkeypatch.setattr(grp, "getgrgid", lambda _, group=group: group)
        if good:
            check_only_ours(file)
        else:
            with pytest.raises(ConfigError, match="other users of this computer can change"):
                check_only_ours(file)


def test_files_of_another_user_are_refused(tmp_path, monkeypatch):
    file = tmp_path / "local.yaml"
    file.write_text("")
    real = os.getuid()
    monkeypatch.setattr(config_module, "PROJECT_ROOT", config_module.Path("/"))
    monkeypatch.setattr(os, "getuid", lambda: real + 1)
    with pytest.raises(ConfigError, match="belongs to another user"):
        check_only_ours(file)


def test_passed_tests_that_others_can_write_count_as_nothing(tmp_path):
    file = tmp_path / "hardware_tests.jsonl"
    append_line(file, {"test": "computer"})
    assert not file.stat().st_mode & 0o022
    file.chmod(0o666)
    with pytest.raises(ConfigError, match="chmod go-w"):
        History(file).lines()


@pytest.mark.parametrize("which", ["fairino/Robot.py", "fairino/more/part.py", "socket.py"])
def test_an_sdk_that_others_can_change_is_not_loaded(tmp_path, which):
    (tmp_path / "fairino" / "more").mkdir(parents=True)
    (tmp_path / "fairino" / "Robot.py").write_text("raise SystemExit('this ran')\n")
    (tmp_path / which).touch()
    (tmp_path / which).chmod(0o666)
    with pytest.raises(ConfigError, match=re.escape(which)):
        _load_sdk(str(tmp_path))
    assert str(tmp_path.resolve()) not in sys.path


@pytest.mark.parametrize("linked", ["fairino", "fairino/more"])
def test_an_sdk_with_a_link_to_another_place_is_not_loaded(tmp_path, linked):
    """Nobody has looked at what lies there."""
    sdk, elsewhere = tmp_path / "sdk", tmp_path / "elsewhere"
    (sdk / linked).parent.mkdir(parents=True)
    elsewhere.mkdir()
    program = elsewhere / "Robot.py"
    program.write_text("raise SystemExit('this ran')\n")
    program.chmod(0o666)
    (sdk / linked).symlink_to(elsewhere)
    with pytest.raises(ConfigError, match="leads out of the folder of the FR5 SDK"):
        _load_sdk(str(sdk))
    assert str(sdk.resolve()) not in sys.path


@pytest.mark.parametrize("name", ["leader", "follower", "command", "gripper"])
def test_a_camera_never_takes_the_place_of_another_field(tmp_path, name):
    """Its age would be written over that of the robot, and nobody would see it."""
    camera = "{driver: mock, width: 64, height: 48, fps: 30, options: {}}"
    (file := tmp_path / "mine.yaml").write_text(f"cameras: {{{name}: {camera}}}")
    with pytest.raises(ConfigError, match=f"'{name}' cannot be the name of a camera"):
        load_config(file)
    file.write_text(f"cameras: {{{name}_camera: {camera}}}")
    fields = build_features(load_config(file))
    assert {f"debug.{name}_age_s", f"debug.{name}_camera_age_s"} <= {*fields}
