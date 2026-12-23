import os
import re
import signal

import pytest

from vla_fr5.cli import StopRequest, main


@pytest.mark.parametrize("command", [["teleop"], ["record", "a"], ["run", "a"]])
def test_real_motion_is_locked_until_phase_4(capsys, command):
    settings = ["leader.ip=10.0.0.1", "follower.ip=10.0.0.2", "inputs.hold.driver=my:Pedal"]
    arguments = [x for s in settings for x in ("--set", s)]
    assert main([*command, "--enable-motion", *arguments]) == 2
    assert "locked until Phase 4" in capsys.readouterr().err


def test_naming_the_fr5_driver_by_its_class_does_not_open_the_lock(capsys):
    settings = ["leader.ip=10.0.0.1", "follower.ip=10.0.0.2", "inputs.hold.driver=my:Pedal"]
    arguments = [x for s in [*settings, "follower.driver=vla_fr5.fr5:Fr5Follower"]
                 for x in ("--set", s)]  # fmt: skip
    assert main(["teleop", "--enable-motion", "--joints", "6", *arguments]) == 2
    assert "locked until Phase 4" in capsys.readouterr().err


def test_run_checks_its_options_and_needs_a_terminal(capsys, monkeypatch):
    assert main(["run", "--mock", "a", "--slower", "11"]) == 2
    assert "--slower must be from 1 to 10" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin", open(os.devnull))
    assert main(["run", "--mock", "a"]) == 2
    assert "directly in a terminal" in capsys.readouterr().err


def test_teleop_with_one_joint_reports_the_motion(capsys):
    assert main(["teleop", "--mock", "--enable-motion", "--joints", "6", "--duration", "5"]) == 0
    text = capsys.readouterr().out
    assert "ONLY J6 CAN FOLLOW" in text
    report = text.partition("Motion report")[2]
    moved = {j: float(x) for j, x in re.findall(r"(J\d) +([\d.]+) deg", report)}
    assert list(moved) == ["J6"] and moved["J6"] > 4
    assert "The other joints moved by at most 0.00 deg" in report


def test_recording_and_replaying_need_all_six_joints(capsys, tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    one = ["--mock", "--set", "motion.joints=[6]"]
    assert main(["record", *one, str(tmp_path / "new")]) == 2
    assert "all six joints" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()


def test_a_dry_run_cannot_be_recorded(capsys, tmp_path):
    settings = ["leader.ip=10.0.0.1", "follower.ip=10.0.0.2", "inputs.hold.driver=my:Pedal"]
    arguments = [x for s in settings for x in ("--set", s)]
    assert main(["record", str(tmp_path / "new"), *arguments]) == 2
    assert "no real motion to save" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()


def test_recording_needs_a_terminal(capsys, tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    monkeypatch.setattr("sys.stdin", open(os.devnull))
    assert main(["record", "--mock", str(tmp_path / "new")]) == 2
    assert "needs a keyboard" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_stop_signals_set_a_flag_and_raise_nothing(name):
    """An exception here could skip the clean-up. That was seen in about 1 of 150 stops, which is
    too rare for the tests that stop a whole program to catch."""
    number = getattr(signal, name)
    before = {n: signal.getsignal(n) for n in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        stop = StopRequest()
        assert not stop
        os.kill(os.getpid(), number)
        os.kill(os.getpid(), number)  # pressing again must not cut the clean-up short
        assert stop
    finally:
        for n, handler in before.items():
            signal.signal(n, handler)


def test_your_own_settings_are_used_without_naming_them(capsys, tmp_path, monkeypatch):
    import vla_fr5.cli

    own, other = tmp_path / "local.yaml", tmp_path / "other.yaml"
    own.write_text("tasks: [mine]")
    other.write_text("tasks: [other]")
    monkeypatch.setattr(vla_fr5.cli, "LOCAL", own)
    for options, task, note in (([], "- mine", True), (["--config", str(other)], "- other", False)):
        assert main(["config", *options]) == 0
        said = capsys.readouterr()
        assert task in said.out and (f"Settings: {own}" in said.err) == note
    assert main(["config", "--mock"]) == 0  # practice never depends on them
    assert "mine" not in capsys.readouterr().out
