"""Every rule of the recording workflow, with made-up moments instead of devices."""

import random
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from vla_fr5.config import load_config
from vla_fr5.controller import Reason, State
from vla_fr5.interfaces import Frame
from vla_fr5.loop import SNAPSHOT
from vla_fr5.recorder import DISCARD, NO, QUIT, START_STOP, YES, Moment, Recorder, Stage
from vla_fr5.store import StoreError

TASKS = ("red to blue", "blue to red", "red to red")
FPS = 30


class FakeStore:
    def __init__(self, root) -> None:
        self.root, self.frames, self.episodes = root, [], []
        self.saved: Counter[str] = Counter()
        self.error: Exception | None = None

    @property
    def steps(self):
        return len(self.frames)

    def add(self, frame):
        self.frames.append(frame)

    def discard(self):
        self.frames = []

    def save(self, note):
        if self.error:
            raise self.error
        self.episodes.append((note, self.frames))
        self.frames = []

    def copy_to(self, other, note):
        other.frames, self.frames = self.frames, []
        other.save(note)


class Desk:
    """An operator, a clock and devices."""

    def __init__(self, tmp_path, keep_failures=False, **settings) -> None:
        self.config = replace(load_config(), tasks=TASKS)
        self.config = replace(self.config, dataset=replace(self.config.dataset, **settings))
        self.store = FakeStore(tmp_path)
        self.failures = FakeStore(tmp_path) if keep_failures else None
        self.said: list[str] = []
        self.recorder = Recorder(
            self.config, self.store, self.failures, self.said.append, random.Random(1)
        )
        self.now, self.state, self.reason = 100.0, State.IDLE, Reason.NONE
        self.camera_fps = dict.fromkeys(self.config.cameras, 30.0)
        self.camera_age = dict.fromkeys(self.config.cameras, 0.0)
        self.silent_s = 0.0

    def moment(self) -> Moment:
        s = np.zeros((), SNAPSHOT)
        s["state"], s["reason"], s["command_valid"] = self.state, self.reason, 1
        s["t"] = self.now - self.silent_s
        s["follower_deg"][0], s["command_deg"][0] = self.now, self.now + 1
        pictures = {}
        for name, c in self.config.cameras.items():
            index = int(self.now * self.camera_fps[name] + 1e-6)
            taken = min(self.now, index / self.camera_fps[name]) - self.camera_age[name]
            pictures[name] = Frame(np.zeros((c.height, c.width, 3), np.uint8), taken, index)
        return Moment(self.now, s[()], pictures, 0.25, 0.75)

    def step(self, key=None, after=1 / FPS) -> Stage:
        self.now += after
        self.recorder.step(self.moment(), key)
        return self.recorder.stage

    def steps(self, seconds) -> Stage:
        for _ in range(round(seconds * FPS)):
            self.step()
        return self.recorder.stage

    def follow(self) -> None:
        self.state, self.reason = State.FOLLOWING, Reason.NONE

    def release(self) -> None:
        self.state, self.reason = State.STOPPING, Reason.RELEASED

    def record(self, seconds=3.0) -> Stage:
        self.follow()
        self.step(START_STOP)
        return self.steps(seconds)

    def finish_saving(self) -> None:
        future = self.recorder._saving
        if future:
            future[0].exception()
        self.step()


@pytest.fixture
def desk(tmp_path):
    return Desk(tmp_path)


def test_recording_starts_with_the_pedal_and_ends_when_it_is_released(desk):
    assert desk.step(START_STOP) is Stage.WAITING
    assert desk.steps(1) is Stage.WAITING and desk.store.steps == 0
    desk.follow()
    assert desk.step() is Stage.RECORDING
    desk.steps(3)
    desk.release()
    assert desk.step() is Stage.REVIEW
    assert desk.store.steps == 91  # nothing from the time before or after
    assert desk.step(YES) is Stage.READY
    desk.finish_saving()
    ((note, frames),) = desk.store.episodes
    assert note["result"] == "success" and note["ended"] == "Hold-to-run was released."
    assert len(frames) == 91 and {f["task"] for f in frames} == {note["task"]}
    assert frames[0]["observation.state"][6] == 0.25 and frames[0]["action"][6] == 0.75
    assert note["dropped_pictures"] == {"overhead": 0, "wrist": 0} and note["steps_late"] == 0


def test_space_ends_an_episode_and_keys_out_of_place_do_nothing(desk):
    for key in (YES, NO, DISCARD):
        assert desk.step(key) is Stage.READY
    assert desk.record() is Stage.RECORDING
    assert desk.step(YES) is Stage.RECORDING and desk.step(QUIT) is Stage.RECORDING
    assert desk.step(START_STOP) is Stage.REVIEW
    steps = desk.store.steps
    assert desk.step(START_STOP) is Stage.REVIEW and desk.step(QUIT) is Stage.REVIEW
    assert desk.steps(60) is Stage.REVIEW and desk.store.steps == steps
    assert desk.step(DISCARD) is Stage.READY and desk.store.steps == 0
    assert desk.step(QUIT) is Stage.FINISHED and not desk.recorder.failed
    assert not desk.store.episodes


def test_waiting_can_be_taken_back(desk):
    for key in (START_STOP, DISCARD, QUIT):
        assert desk.step(START_STOP) is Stage.WAITING
        assert desk.step(key) is Stage.READY


def test_discard_keeps_the_task_and_every_task_gets_equally_many_episodes(desk):
    for number in range(1, 13):
        task = desk.recorder.task
        desk.record()
        desk.step(DISCARD)
        assert desk.recorder.task == task and desk.recorder.episode == number
        desk.record()
        desk.step(START_STOP)
        desk.step(YES)
        desk.finish_saving()
        counts = [desk.store.saved[t] for t in TASKS]
        assert max(counts) - min(counts) <= 1 and sum(counts) == number
    order = [note["task"] for note, _ in desk.store.episodes]
    assert len({tuple(order[i : i + 3]) for i in range(0, 12, 3)}) > 1  # not always the same order


def test_a_failure_is_left_out_unless_asked_for(tmp_path, desk):
    desk.record()
    desk.step(START_STOP)
    assert desk.step(NO) is Stage.READY
    assert not desk.store.episodes and not desk.store.steps and not desk.store.saved.total()

    keeps = Desk(tmp_path, keep_failures=True)
    keeps.record()
    keeps.step(START_STOP)
    keeps.step(NO)
    keeps.finish_saving()
    assert not keeps.store.episodes and not keeps.store.saved.total()
    assert keeps.failures and keeps.failures.episodes[0][0]["result"] == "failure"


def spoil_fault(desk):
    desk.state, desk.reason = State.FAULT, Reason.LEADER_STALE


def spoil_old_picture(desk):
    desk.camera_age["wrist"] = 0.2


def spoil_silence(desk):
    desk.silent_s = 0.1


@pytest.mark.parametrize(
    ("spoil", "after", "text"),
    [
        (spoil_fault, 1 / FPS, "a fault stopped the FR5"),
        (spoil_old_picture, 1 / FPS, "wrist camera gave no new picture for 0."),
        (spoil_silence, 1 / FPS, "control loop was silent"),
        (lambda desk: None, 0.1, "lost 100 ms"),
    ],
)
def test_an_episode_with_a_hole_is_never_saved(desk, spoil, after, text):
    desk.record()
    spoil(desk)
    assert desk.step(after=after) is Stage.READY
    assert desk.store.steps == 0
    assert any("Not saved" in s and text in s for s in desk.said), desk.said


def test_one_late_step_is_kept_and_counted(desk):
    desk.record()
    desk.step(after=2 / FPS)
    desk.steps(1)
    desk.step(START_STOP)
    desk.step(YES)
    desk.finish_saving()
    assert desk.store.episodes[0][0]["steps_late"] == 1


@pytest.mark.parametrize(
    ("fps", "text"), [(15.0, "wrist camera gave 15.0 pictures a second instead of 30"), (29.97, "")]
)
def test_a_slow_camera_is_noticed(desk, fps, text):
    desk.camera_fps["wrist"] = fps
    desk.record(5)
    stage = desk.step(START_STOP)
    assert stage is (Stage.READY if text else Stage.REVIEW)
    assert text in "".join(desk.said)
    assert (desk.recorder.dropped["wrist"] > 60) == bool(text)
    assert desk.recorder.dropped["overhead"] == 0


def test_a_wrong_pace_is_noticed(desk):
    desk.follow()
    desk.step(START_STOP)
    for _ in range(100):
        desk.step(after=1 / 25)
    assert desk.step(START_STOP) is Stage.READY
    assert "25.0 steps a second instead of 30" in "".join(desk.said)


def test_slips_of_the_finger_and_forgotten_recordings(tmp_path):
    desk = Desk(tmp_path, max_episode_s=10.0)
    desk.record(1.0)
    assert desk.step(START_STOP) is Stage.READY and "shorter than" in "".join(desk.said)
    desk.record(9.9)
    assert desk.recorder.stage is Stage.RECORDING
    assert desk.steps(0.3) is Stage.REVIEW


def test_full_disk_refuses_to_start(desk, monkeypatch):
    monkeypatch.setattr(
        "vla_fr5.recorder.shutil.disk_usage", lambda _: SimpleNamespace(free=4_000_000_000)
    )
    desk.follow()
    assert desk.step(START_STOP) is Stage.READY and "4.0 GB" in desk.said[-1]


@pytest.mark.parametrize("error", [StoreError("disk error"), OSError("no space"), KeyError("x")])
def test_a_failed_save_is_reported_and_ends_the_session(desk, error):
    desk.store.error = error
    desk.record()
    desk.step(START_STOP)
    desk.step(YES)
    desk.finish_saving()
    assert desk.recorder.stage is Stage.FINISHED and desk.recorder.failed
    assert not desk.store.saved.total() and "SAVING FAILED" in desk.said[-1]


def test_closing_waits_for_the_save_and_drops_an_episode_without_a_verdict(desk):
    desk.record()
    desk.step(START_STOP)
    desk.step(YES)
    desk.recorder.close()
    assert len(desk.store.episodes) == 1

    other = Desk(desk.store.root)
    other.record()
    other.recorder.close()
    assert not other.store.episodes and not other.store.steps


def test_without_a_sensor_an_episode_begins_with_what_the_gripper_was_told_before_it(desk):
    """Not with what it was told at the end of the last episode, nor with a guess."""
    moment, told = desk.moment, [0.0]
    desk.moment = lambda: replace(
        moment(), gripper_state=told[0], gripper_command=told[0], gripper_measured=False
    )
    for closed in (True, False, True):
        told[0] = 0.0 if closed else 1.0
        desk.release()
        desk.steps(0.2)  # the operator uses the gripper, and nothing is recorded
        desk.record(2.0)
        desk.release()
        desk.step()
        states = {float(f["observation.state"][6]) for f in desk.store.frames}
        assert states == {told[0]}
        desk.step(YES)
        desk.finish_saving()


def test_without_a_sensor_the_command_is_never_its_own_state(desk, monkeypatch):
    """Otherwise a model learns that the gripper always is where it should go, and never uses it."""
    added, told = [], iter([1.0] * 20 + [0.0] * 200)
    monkeypatch.setattr(desk.recorder._store, "add", added.append)
    moment = desk.moment

    def blind():
        now = next(told)
        return replace(moment(), gripper_state=now, gripper_command=now, gripper_measured=False)

    desk.moment = blind
    desk.record(2.0)
    state = [f["observation.state"][6] for f in added]
    action = [f["action"][6] for f in added]
    switch = action.index(0.0)
    assert state[:3] == action[:3] == [1.0] * 3
    assert state[switch] == 1.0 and state[switch + 1 :] == action[switch:-1]
