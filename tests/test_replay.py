"""`replay`: the recording leads in place of the UR3, and every safety rule stays in force."""

import os
import pty
import select
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import with_table
from test_validate import changed, dataset, make  # noqa: F401  (`dataset` is a fixture)

from vla_fr5.cli import main
from vla_fr5.config import ConfigError, load_config
from vla_fr5.controller import Reason, State
from vla_fr5.drivers import with_mocks
from vla_fr5.episodes import Recording
from vla_fr5.loop import ControlLoop
from vla_fr5.messages import explain
from vla_fr5.mocks import MockFollower
from vla_fr5.replay import ReplayError, ReplayLeader, play, replay_config, run_replay, why_not

DT = 0.008


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


def recorded(episode=None, robot="mock") -> Recording:
    return Recording(Path("blocks"), robot, [episode or make(seconds=4)])


def test_the_recording_runs_only_while_the_fr5_follows():
    clock = Clock()
    leader = ReplayLeader(np.arange(31.0)[:, None] * np.ones(6), 30, 0.5, clock=clock)
    leader.connect()

    def read_for(seconds):
        for _ in range(round(seconds / DT)):
            clock.now += DT
            sample = leader.read()
            assert sample.t == clock.now and sample.ok
        return sample

    assert read_for(1).progress_s == 0
    leader.set_following(True)
    sample = read_for(1)
    assert sample.progress_s == pytest.approx(0.5)
    np.testing.assert_allclose(np.degrees(sample.q_rad), 15)  # 1 degree per step, half speed
    leader.set_following(False)
    assert read_for(1).progress_s == pytest.approx(0.5)
    leader.set_following(True)
    clock.now += 3  # a computer that stalls must not make the arm jump ahead
    assert leader.read().progress_s == pytest.approx(0.51)
    assert read_for(5).progress_s == 1.0
    np.testing.assert_allclose(np.degrees(leader.read().q_rad), 30)


def simulate(episode, speed, held, seconds, **options):
    """The real control loop and the recording, with a clock that is not real."""
    config = replay_config(with_mocks(load_config()), episode, speed)
    clock, rows = Clock(), []
    leader = ReplayLeader(**config.leader.options, clock=clock)
    follower = MockFollower(**config.follower.options, clock=clock, **options)
    leader.connect()
    follower.connect()
    began = clock.now

    def wait(due):
        clock.now = max(clock.now, due)

    loop = ControlLoop(
        config, leader, follower, lambda now: any(a <= now - began < b for a, b in held),
        lambda **row: rows.append(row), dry_run=False, clock=clock, wait=wait,
    )  # fmt: skip
    loop.run(lambda: clock.now - began > seconds)
    return rows, follower


def test_releasing_the_pedal_pauses_and_the_next_press_goes_on_from_there():
    episode = make(seconds=8)
    rows, follower = simulate(episode, 0.5, [(0.5, 5.5), (8.0, 99)], 21)
    t = np.array([r["t"] for r in rows]) - 100
    progress = np.array([r["progress_s"] for r in rows])
    fr5 = np.array([r["follower_deg"] for r in rows])
    state = np.array([r["state"] for r in rows])

    assert progress[t < 0.49].max() == 0
    assert progress[t < 5.4].max() == pytest.approx(2.45, abs=0.05)
    paused = (t > 5.6) & (t < 7.9)
    assert np.ptp(progress[paused]) == 0
    rest = (t > 6.5) & (t < 7.9)
    assert np.ptp(fr5[rest], axis=0).max() < 0.01 and (state[rest] == State.IDLE).all()
    assert progress[-1] == pytest.approx(episode.duration_s)
    np.testing.assert_allclose(fr5[-1], episode.action[-1, :6], atol=0.05)
    assert max(r["reason"] for r in rows) <= Reason.SHUTDOWN

    commands = np.array([q for _, q in follower.sent])
    speed = np.abs(np.diff(commands, axis=0)).max() / DT
    assert 3.5 < speed < 5.5  # recorded at up to 8.4 deg/s


def test_the_start_check_refuses_an_fr5_that_stands_elsewhere():
    episode = make(seconds=4)
    elsewhere = replace(episode, action=episode.action + [5, 0, 0, 0, 0, 0, 0])
    config = replay_config(with_mocks(load_config()), elsewhere, 0.5)
    leader = ReplayLeader(**config.leader.options)
    follower = MockFollower()  # at the pose of the episode that was not changed
    rows = []
    leader.connect()
    follower.connect()
    end = time.monotonic() + 0.3
    ControlLoop(
        config, leader, follower, lambda now: now > end - 0.2, lambda **r: rows.append(r), False
    ).run(lambda: time.monotonic() > end)
    assert rows[-1]["reason"] == Reason.MISALIGNED and rows[-1]["progress_s"] == 0
    assert not follower.sent
    text = explain(
        Reason.MISALIGNED, rows[-1]["target_deg"], rows[-1]["follower_deg"],
        None, 3.0, "recording",  # type: ignore[arg-type]
    )  # fmt: skip
    assert "J1: recording gives 5." in text and "UR3" not in text


def test_an_fr5_that_is_blocked_stops_the_replay():
    episode = make(seconds=8)
    rows, follower = simulate(episode, 1.0, [(0.5, 99)], 6, lag_s=1.5)
    assert rows[-1]["state"] == State.FAULT and rows[-1]["reason"] == Reason.TRACKING
    assert "stop" in follower.calls


def test_episodes_that_do_not_fit_your_settings_are_refused():
    config, good = with_mocks(load_config()), make(seconds=4)
    assert why_not(config, recorded(), good, 0.5) == []
    far = changed(good, "action", slice(None), 5, lambda q: q + 168)
    assert "J6 goes from" in why_not(config, recorded(), far, 0.5)[0]
    broken = changed(good, "action", 3, 2, np.nan)
    assert "values are missing" in why_not(config, recorded(), broken, 0.5)[0]

    slow = replace(config, motion=replace(config.motion, max_speed_deg_s=2.0))
    (text,) = why_not(slow, recorded(), good, 0.5)
    assert "your limit is 2. Repeat it at 0.2" in text
    assert why_not(slow, recorded(), good, float(text.split("Repeat it at ")[1].split()[0])) == []

    crawl = replace(config, motion=replace(config.motion, max_tool_speed_mm_s=10.0))
    [text] = why_not(crawl, recorded(), good, 1.0)
    assert "mm/s, but your limit is 10. Repeat it at 0." in text
    box = replace(config.workspace, enabled=True, max_mm=(900.0, 900.0, 200.0))
    assert why_not(replace(config, workspace=box), recorded(), good, 0.5) == [
        "the tool leaves the workspace box"
    ]
    real = replace(config, follower=replace(config.follower, driver="spy:SpyFollower"))
    assert "stand-ins" in why_not(real, recorded(), good, 0.5)[0]
    assert why_not(real, recorded(robot="fr5"), good, 0.5) == []
    with pytest.raises(ReplayError, match="cannot be replayed:\n  J6 goes"):
        run_replay(config, recorded(far), 0)
    with pytest.raises(ReplayError, match="no episode 7"):
        run_replay(config, recorded(), 7)
    one_joint = replace(config, motion=replace(config.motion, joints=(6,)))
    with pytest.raises(ReplayError, match="all six joints"):
        run_replay(one_joint, recorded(), 0)
    for speed in (0, 1.01, -1, float("nan")):
        with pytest.raises(ConfigError, match="--speed"):
            run_replay(config, recorded(), 0, speed)


@pytest.mark.parametrize("answer", ["", "yes", "replay", "replay 1", "REPLAY 0"])
def test_nothing_is_even_connected_without_the_exact_confirmation(answer, monkeypatch, capsys):
    monkeypatch.setattr("vla_fr5.replay.TeleopSession", None)
    config = with_mocks(load_config())
    assert run_replay(config, recorded(), 0, enable_motion=True, ask=lambda _: answer) == 1
    text = capsys.readouterr().out
    assert "THE FR5 WILL MOVE" in text and "Not confirmed. Nothing moved." in text


def spies(log, held=((0.3, 99),), **follower):
    """Custom drivers, which the program takes for real devices."""
    config = with_table(load_config())
    inputs = replace(
        config.inputs,
        hold=replace(config.inputs.hold, driver="spy:SpyButton", options={"held_s": held}),
    )
    return replace(
        config,
        follower=replace(
            config.follower, driver="spy:SpyFollower", options={"log": str(log), **follower}
        ),
        gripper=replace(config.gripper, driver="spy:SpyGripper", options={"log": str(log)}),
        inputs=inputs,
    )


def run(config, episode, motion=True, speed=1.0):
    asked = []

    def ask(text):
        asked.append(text)
        return "replay 0"

    code = run_replay(config, recorded(episode, "fr5"), 0, speed, motion, ask=ask)
    assert len(asked) == motion
    return code


def test_a_whole_episode_with_its_gripper(tmp_path, capsys):
    """This one closes its gripper after 2 seconds."""
    began = time.monotonic()
    assert run(spies(tmp_path / "log"), make(seconds=4)) == 0
    assert 4 < time.monotonic() - began < 9
    calls = (tmp_path / "log").read_text().split("\n")
    assert [c for c in calls if c.startswith("gripper")] == ["gripper 1", "gripper 0"]
    assert calls.index("servo_start") < calls.index("gripper 0") < calls.index("servo_end")
    text = capsys.readouterr().out
    assert "Finished. Largest difference from the recording: 0." in text


def test_a_recording_of_another_fr5_is_refused(monkeypatch):
    """V5 and V6 have links of different length, so the same angles lead to another place."""
    from vla_fr5.process import ControlProcess

    enter = ControlProcess.__enter__

    def connected(self):
        enter(self)
        self.details["generation"] = "V6.0"
        return self

    monkeypatch.setattr(ControlProcess, "__enter__", connected)
    e = replace(make(seconds=4), robots={"generation": "V5.0"})
    with pytest.raises(ReplayError, match=r"with an FR5 V5\.0, and this is an FR5 V6\.0"):
        play(with_mocks(load_config()), e, 1.0, True)


def test_a_dry_run_asks_nothing_and_moves_nothing(tmp_path, capsys):
    assert run(spies(tmp_path / "log"), make(seconds=2), motion=False) == 0
    calls = (tmp_path / "log").read_text().split()
    assert set(calls) == {"follower_connect", "close"}
    assert "will not move" in capsys.readouterr().out


def test_a_pedal_that_is_stuck_does_not_start_the_replay(tmp_path, capsys):
    class Later:
        end = time.monotonic() + 3

        def __bool__(self):
            return time.monotonic() > self.end

    config = spies(tmp_path / "log", held=((0.0, 99),))
    code = run_replay(
        config, recorded(make(seconds=4), "fr5"), 0, 1.0, True, Later, lambda _: "replay 0"
    )
    assert code == 1
    assert set((tmp_path / "log").read_text().split()) == {"follower_connect", "close"}
    assert "This press does not count" in capsys.readouterr().out


def test_a_fault_ends_the_replay(tmp_path, capsys):
    assert run(spies(tmp_path / "log", fail_after_s=1), make(seconds=4)) == 1
    calls = (tmp_path / "log").read_text().split()
    assert calls[-3:] == ["stop", "servo_end", "close"]
    text = capsys.readouterr().out
    assert "A call to the FR5 failed." in text and "Stopped before the end." in text


def test_the_ur3_is_not_needed_and_the_mapping_is_not_applied():
    config = load_config(
        overrides=[
            "leader.driver=ur3_rtde",
            "leader.freedrive_driver=ur3_rtde",
            "leader.ip=1.2.3.4",
        ]
    )
    mapping = replace(config.mapping, sign=(-1,) * 6, offset_deg=(90.0,) * 6)
    used = replay_config(replace(config, mapping=mapping), make(), 0.5)
    assert used.leader.driver == "vla_fr5.replay:ReplayLeader"
    assert used.leader.freedrive_driver == "mock"
    assert used.mapping.sign == (1,) * 6 and used.mapping.offset_deg == (0.0,) * 6
    for part in ("limits", "motion", "safety", "workspace", "inputs", "gripper", "follower"):
        assert getattr(used, part) == getattr(config, part)


def test_the_real_fr5_is_locked_and_a_confirmation_cannot_be_piped_in(dataset, capsys):  # noqa: F811
    real = ["--set", "follower.driver=fr5_fairino", "--set", "follower.ip=10.0.0.2"]
    assert main(["replay", str(dataset), "0", "--enable-motion", *real]) == 2
    assert "locked until Phase 4" in capsys.readouterr().err
    code = "from vla_fr5.cli import main; import sys; sys.exit(main(sys.argv[1:]))"
    command = [sys.executable, "-c", code, "replay", "--mock", str(dataset), "0"]
    piped = subprocess.run(command, input="replay 0\n", capture_output=True, text=True)
    assert piped.returncode == 2 and "in a terminal" in piped.stderr


def test_in_a_real_terminal(dataset):  # noqa: F811
    terminal, end = pty.openpty()
    code = "from vla_fr5.cli import main; import sys; sys.exit(main(sys.argv[1:]))"
    child = subprocess.Popen(
        [sys.executable, "-c", code, "replay", "--mock", str(dataset), "3", "--speed", "1"],
        stdin=end, stdout=end, stderr=end, start_new_session=True,
    )  # fmt: skip
    text, answered, deadline = "", False, time.monotonic() + 40
    try:
        while child.poll() is None:
            assert time.monotonic() < deadline, text
            if select.select([terminal], [], [], 0.1)[0]:
                text += os.read(terminal, 65536).decode(errors="ignore")
            if "to go on:" in text and not answered:
                answered = True
                os.write(terminal, b"replay 3\n")
        while select.select([terminal], [], [], 0)[0]:
            if not (rest := os.read(terminal, 65536)):
                break  # on a Mac, a terminal whose program has ended is readable for ever
            text += rest.decode(errors="ignore")
    finally:
        child.kill()
        os.close(terminal)
        os.close(end)
    assert child.returncode == 0, text
    assert "Episode 3: place" in text and "Finished. Largest difference" in text


@pytest.mark.parametrize("known", ["", "V6.0"])
def test_an_unknown_fr5_is_said_and_not_passed_over(monkeypatch, known):
    """LeRobot's own tools drop what is not theirs, for example when episodes are deleted."""
    from vla_fr5.process import ControlProcess

    enter = ControlProcess.__enter__

    def connected(self):
        enter(self)
        self.details["generation"] = "V6.0"
        return self

    monkeypatch.setattr(ControlProcess, "__enter__", connected)
    said = []
    e = replace(make(seconds=4), robots={"generation": known})
    play(with_mocks(load_config()), e, 1.0, True, stop=lambda: True, say=said.append)
    assert any("does not say whether" in text for text in said) is not bool(known)
