"""What `vla-fr5 status` says. It touches no device."""

from dataclasses import replace

from conftest import with_table

from vla_fr5 import cli, status
from vla_fr5.config import load_config
from vla_fr5.drivers import with_mocks


def levels(config, tmp_path):
    return {p.name: p.level for p in status.parts(config, tmp_path / "a", tmp_path / "b")}


def test_a_new_computer(tmp_path):
    config = load_config()
    found = levels(config, tmp_path)
    assert found["Settings"] == found["UR3"] == found["FR5"] == "missing"
    assert found["Calibration"] == found["Table"] == "missing"
    assert found["Pedal"] == found["Gripper"] == found["Camera wrist"] == "stand-in"
    assert found["Motion"] == "locked"
    assert "Settings page" in status.next_step(status.parts(config, tmp_path / "a", tmp_path / "b"))


def test_what_is_set_is_no_longer_missing(tmp_path):
    (tmp_path / "a").write_text("")
    config = with_table(load_config(None, ("leader.ip=192.0.2.10", "follower.ip=192.0.2.11")))
    config = replace(config, mapping=replace(config.mapping, calibrated="2026-12-01"))
    found = levels(config, tmp_path)
    assert {found[n] for n in ("Settings", "UR3", "FR5", "Calibration", "Table")} == {"ok"}


def test_stand_ins_never_count_as_set(tmp_path):
    found = levels(with_mocks(load_config()), tmp_path)
    assert found["UR3"] == found["FR5"] == found["Pedal"] == "stand-in"


def test_the_command_alone_shows_the_status(capsys):
    assert cli.main(["status"]) == 0
    said = capsys.readouterr().out
    assert "Next: " in said and "touches no device" in said and "vla-fr5 web" in said
