"""The whole `record` command: control process, cameras, gripper and dataset, with stand-ins."""

import json
import os
import pty
import sys
import time
from dataclasses import replace

import numpy as np
import pytest
from conftest import with_table
from operator_keys import Operator, Terminal

from vla_fr5.config import Config, ConfigError, load_config
from vla_fr5.drivers import with_mocks
from vla_fr5.record import Keyboard, check_setup, run_record
from vla_fr5.recorder import DISCARD, NO, QUIT, START_STOP, YES
from vla_fr5.validate import run_validate

pytest.importorskip("lerobot.datasets.lerobot_dataset")
SAVED = r"\[ready\] [^\r]*gripper \d\.\d\d\r"  # without the word "saving" at the end
SMALL = [f"cameras.{c}.{s}" for c in ("overhead", "wrist") for s in ("width=64", "height=48")]


def run(config, folder, *script, **options):
    operator = Operator(*script)
    code = run_record(config, folder, keys=operator.key, show=operator.show, **options)
    assert not operator.script, operator.text[-3000:]
    return code, operator.text


def test_record_and_continue_a_dataset_with_stand_ins(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = with_mocks(load_config(overrides=SMALL))
    folder = tmp_path / "blocks"
    episode = [
        ("Space: start", 0.8, START_STOP),
        ("Recording", 2.0, START_STOP),
        ("Did it succeed", 0, YES),
    ]
    code, _ = run(
        config, folder,
        *episode,
        (r"\[ready\] episode 2 .* saving", 0, None),
        (SAVED, 0, START_STOP),
        ("Recording", 2.0, START_STOP),
        ("Did it succeed", 0, NO),
        (SAVED, 0, QUIT),
        keep_failures=True,
    )  # fmt: skip
    assert code == 0
    # This time it quits while the episode is still being saved.
    code, _ = run(config, folder, ("1 episodes so far", 0, None), *episode, ("start", 0, QUIT))
    assert code == 0

    assert run_validate(folder, plots=False) and run_validate(tmp_path / "blocks_failures")
    data = LeRobotDataset("local/blocks", root=folder, video_backend="pyav")
    failures = LeRobotDataset("local/f", root=tmp_path / "blocks_failures", video_backend="pyav")
    assert data.num_episodes == 2 and failures.num_episodes == 1
    assert data.fps == 30 and data.meta.robot_type == "mock"
    for d in (data, failures):
        for episode in d.meta.episodes:
            check_episode(d, episode)
    notes = [json.loads(x) for x in (folder / "meta/vla_fr5_episodes.jsonl").open()]
    assert [(n["episode"], n["session"], n["result"]) for n in notes] == [
        (0, 0, "success"),
        (1, 1, "success"),
    ]


def check_episode(data, episode):
    rows = data.hf_dataset.select(
        range(episode["dataset_from_index"], episode["dataset_to_index"])
    ).with_format("numpy")
    state, action = np.stack(rows["observation.state"]), np.stack(rows["action"])
    assert len(rows) >= 45 and state.shape[1] == action.shape[1] == 7
    assert np.ptp(action[:, :6], axis=0).max() > np.radians(1)  # it moves
    assert not np.array_equal(state, action)
    assert np.abs(state[:, :6] - action[:, :6]).max() < np.radians(5)
    np.testing.assert_allclose(np.diff(rows["timestamp"]), 1 / 30, atol=1e-4)
    for age in ("overhead", "wrist"):
        assert 0 <= np.min(rows[f"debug.{age}_age_s"])
        assert np.max(rows[f"debug.{age}_age_s"]) < 0.15
    picture = data[episode["dataset_from_index"]]["observation.images.wrist"]
    assert tuple(picture.shape) == (3, 48, 64) and float(picture.std()) > 0.01


def custom(config: Config, log) -> Config:
    """Stand-ins as custom drivers, which the program takes for real devices."""
    inputs = config.inputs
    config = with_table(config)
    return replace(
        config,
        tasks=("pick it up",),
        mapping=replace(config.mapping, calibrated="for this test"),
        leader=replace(config.leader, driver="spy:SpyLeader"),
        follower=replace(config.follower, driver="spy:SpyFollower", options={"log": str(log)}),
        gripper=replace(config.gripper, driver="spy:SpyGripper", options={"log": str(log)}),
        inputs=replace(
            inputs,
            hold=replace(inputs.hold, driver="spy:SpyButton"),
            gripper=replace(inputs.gripper, driver="spy:SpyButton"),
        ),
        cameras={n: replace(c, driver="spy:SpyCamera") for n, c in config.cameras.items()},
    )


def test_a_fault_while_recording_loses_only_that_episode(tmp_path):
    config = custom(with_mocks(load_config(overrides=SMALL)), tmp_path / "log")
    options = {**config.follower.options, "fail_after_s": 8}
    config = replace(config, follower=replace(config.follower, options=options))
    code, text = run(
        config, tmp_path / "blocks",
        ("Space: start", 0.6, START_STOP),
        # Without a sensor, nobody knows yet where the gripper is.
        ("Use the gripper input once first", 1.8, START_STOP),
        ("Recording", 1.8, START_STOP),
        ("Did it succeed", 0, YES),
        (SAVED, 0, START_STOP),
        ("Recording", 0, None),
    )  # fmt: skip
    assert code == 1
    assert "made-up SDK error" in text or "after a fault" in text
    assert "Saved episodes are safe" in text and "unfinished episode was discarded" in text
    notes = (tmp_path / "blocks/meta/vla_fr5_episodes.jsonl").read_text().splitlines()
    assert len(notes) == 1
    assert (tmp_path / "log").read_text().split()[-1] == "close"


@pytest.mark.parametrize("end", [QUIT, "stop"])
def test_the_arms_stop_before_the_program_waits_for_a_save(tmp_path, monkeypatch, end):
    """Making the video can take a minute. The UR3 must not stay loose, nor the FR5 follow."""
    from vla_fr5.store import Store

    log, save, arms_at_rest = tmp_path / "log", Store.save, []

    def slow(store, *args):
        end = time.monotonic() + 15
        while (last := log.read_text().split()[-1]) != "close" and time.monotonic() < end:
            time.sleep(0.05)
        arms_at_rest.append(last == "close")
        return save(store, *args)

    monkeypatch.setattr(Store, "save", slow)
    asked = []
    code, text = run(
        custom(with_mocks(load_config(overrides=SMALL)), log), tmp_path / "blocks",
        ("Space: start", 2.4, START_STOP),
        ("Recording", 1.8, START_STOP),
        ("Did it succeed", 0, YES),
        *([("Space: start", 0, QUIT)] if end == QUIT else []),
        stop=lambda: end != QUIT and bool(asked),
        watch=lambda moment, recorder: asked.append(1) if recorder.saving else None,
    )  # fmt: skip
    assert code == 0 and arms_at_rest == [True]
    assert "Both arms have stopped" in text
    assert len((tmp_path / "blocks/meta/vla_fr5_episodes.jsonl").read_text().splitlines()) == 1


def test_stand_ins_and_real_devices_cannot_be_mixed(tmp_path):
    mocks = with_mocks(load_config())
    assert check_setup(mocks) == "mock"
    real = custom(mocks, tmp_path / "log")
    assert check_setup(real) == "fr5"
    for part in ("leader", "gripper"):
        with pytest.raises(ConfigError, match=rf"{part}\.driver: still a mock"):
            check_setup(replace(real, **{part: getattr(mocks, part)}))
    with pytest.raises(ConfigError, match=r"cameras\.wrist\.driver"):
        check_setup(replace(real, cameras={**real.cameras, "wrist": mocks.cameras["wrist"]}))
    with pytest.raises(ConfigError, match="your own instructions"):
        check_setup(replace(real, tasks=mocks.tasks))
    with pytest.raises(ConfigError, match="at least one camera"):
        check_setup(replace(real, cameras={}))


def test_in_a_real_terminal_keys_need_no_enter_and_ctrl_c_ends_cleanly(tmp_path):
    small = [x for s in SMALL for x in ("--set", s)]
    with Terminal("record", "--mock", *small, str(tmp_path / "blocks")) as terminal:
        terminal.wait_for("following")
        terminal.type(" ")
        terminal.wait_for("Recording")
        assert not terminal.waits_for_enter()
        terminal.type("D")  # with Caps Lock
        terminal.wait_for("Discarded")
        terminal.type("\x03")
        terminal.wait_for("Stopping.")
        assert terminal.ends() == 0
        assert terminal.waits_for_enter()


# --- keys


@pytest.fixture
def keys(monkeypatch):
    """What the program sees when these bytes come from the terminal."""
    here, there = pty.openpty()
    with os.fdopen(there) as terminal, monkeypatch.context() as m:
        m.setattr(sys, "stdin", terminal)
        with Keyboard() as keyboard:

            def press(data: bytes):
                os.write(here, data)
                time.sleep(0.02)
                return keyboard()

            yield press
    os.close(here)


def test_a_special_key_does_nothing(keys):
    """The last letter of "left" is D, which throws an episode away. That of F2 is Q."""
    for data in (b"\x1b[D", b"\x1b[C", b"\x1b[1;5D", b"\x1bOD", b"\x1bOQ", b"\x1b[12~", b"\x1b[[B",
                 b"\x1b[3~", b"\x1bd"):  # fmt: skip
        assert keys(data) is None, data
    assert keys(b"d") == DISCARD and keys(b"q") == QUIT and keys(b" ") == START_STOP
    assert keys(b"\x1b[Dy") == YES  # a real key right after it


def test_a_special_key_that_arrives_in_pieces_does_nothing(keys):
    assert keys(b"\x1b[") is None and keys(b"D") is None
    assert keys(b"\x1b") is None and keys(b"OQ") is None
    assert keys(b"\x1b") is None  # the key Esc by itself
    time.sleep(0.15)
    assert keys(b"n") == NO
