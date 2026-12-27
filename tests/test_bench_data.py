"""Recording, repeating and running a model on the page, done by the made-up person."""

import time
from dataclasses import replace

import numpy as np
import pytest
from made_up_person import Person, bench

pytest.importorskip("lerobot.datasets.lerobot_dataset")

from vla_fr5.bench import data, model
from vla_fr5.config import ConfigError
from vla_fr5.episodes import load
from vla_fr5.practice import Panel

READY = np.array([0.0, -90, 90, -90, -90, 0])
TASK = "put the cube in the bowl"


def practice(tmp_path, delays=None, **params):
    b, panel = bench(tmp_path, **params)
    cameras = {
        name: replace(c, options={**c.options, "delay_s": (delays or {}).get(name, 0.05)})
        for name, c in b.config.cameras.items()
    }
    return replace(b, config=replace(b.config, tasks=(TASK,), cameras=cameras)), panel


def press(person):
    """Hold the pedal, and once more if the press came before the program was ready."""
    for _ in range(10):
        person.panel["pedal"] = 0
        time.sleep(0.3)
        person.panel["pedal"] = 1
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            if person.seen.get("state") == "FOLLOWING":
                return
            time.sleep(0.02)


def release(person):
    person.panel["pedal"] = 0


def swing(person):
    """Start and stop briskly, and use the gripper."""
    for i, to in enumerate((8, 0, -8, 0, 8)):  # the gripper is open again at the end
        person.turn("ur3", READY + [to, to, -to, to, to, to], 0.6)
        person.panel["squeeze"] = i % 2
        time.sleep(0.9)
    person.panel["squeeze"] = 0
    release(person)


RECORD = [
    ("You will record|The FR5 will copy", "go"), ("^Next: ", data.START_STOP),
    ("^Hold the pedal", press), ("^Recording: ", swing), ("Did it work", data.YES),
    ("Checking", lambda p: None),
]  # fmt: skip


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """One recorded test episode. Several tests look at it."""
    tmp_path = tmp_path_factory.mktemp("recorded")
    b, panel = practice(tmp_path, {"overhead": 0.05, "wrist": 0.15})
    panel.set_arm("ur3", READY)
    panel.set_arm("fr5", READY)
    person = Person(panel, RECORD)
    return b, person, data.test_recording(b, person)


def test_a_test_recording_measures_what_matters(recorded):
    b, person, verdict = recorded
    assert verdict.status in ("ok", "warn"), (person.results, person.said[-5:])
    for name in ("Steps", "FR5 against its command", "Gripper", "overhead video"):
        assert person.status(name) in ("ok", "warn"), person.results
    episode = load(b.recordings / verdict.data["folder"]).episodes[0]
    assert episode.task == TASK and np.ptp(episode.state[:, 0]) > 15
    # The state is measured, and never a copy of the command.
    assert not np.allclose(episode.state[:, :6], episode.action[:, :6], atol=0.01)


def test_the_delay_of_a_camera_is_found(recorded):
    b, person, verdict = recorded
    episode = load(b.recordings / verdict.data["folder"]).episodes[0]
    for camera, delay in (("overhead", 0.05), ("wrist", 0.15)):
        found = data.camera_delay(episode, camera)
        assert found is not None, person.results
        assert found[0] == pytest.approx(delay + 0.015, abs=0.04)
    assert person.status("wrist against the arm") == "warn"  # so the user is told


def test_an_even_movement_says_nothing_about_the_delay(recorded):
    """It fits with many delays. A number would only look like a measurement."""
    b, _, verdict = recorded
    episode = load(b.recordings / verdict.data["folder"]).episodes[0]
    slow = np.sin(np.linspace(0, 6, len(episode.state)))[:, None] * 20
    even = replace(episode, state=np.hstack([READY + slow, episode.state[:, 6:]]))
    assert data.camera_delay(even, "overhead") is None


def repeat(recorded, **params):
    b, _, verdict = recorded
    b = replace(b, params={"folder": verdict.data["folder"], "episode": 0, "speed": 0.5, **params})
    panel = Panel(b.panel)
    panel["pedal"] = 0
    person = Person(
        panel,
        [("will repeat episode", "go"), ("Bring the FR5", "put"), ("Hold the pedal", press),
         ("again\\?", "yes"), ("has to go back", "back"), ("", lambda p: None)],
    )  # fmt: skip
    return person, panel, data.replay(b, person)


def test_an_episode_is_repeated_and_compared(recorded):
    person, _, verdict = repeat(recorded, times=2)
    assert verdict.status in ("ok", "warn"), (person.results, person.said)
    assert person.text("Task") == "it worked in 2 of 2 repetitions"
    assert len(verdict.data["runs"]) == 2 and person.status("Alike") == "ok"
    apart = np.array(verdict.data["runs"][0]) - np.array(verdict.data["recorded"])
    assert np.abs(apart).max() < 3
    assert {"overhead", "recorded overhead"} <= set(person.shown)


def test_a_repetition_says_first_how_fast_it_will_be(recorded):
    b, _, verdict = recorded

    class Careful(Person):
        def choose(self, title, text, *_, **__):
            raise ConfigError(text)

    b = replace(b, params={"folder": verdict.data["folder"], "episode": 0, "speed": 0.5})
    with pytest.raises(ConfigError, match=r"At most [\d.]+ degrees a second"):
        data.replay(b, Careful(Panel(b.panel), []))


def test_a_dry_run_of_an_episode_moves_nothing(recorded):
    person, panel, verdict = repeat(recorded, times=1, dry=True)
    assert verdict.status in ("ok", "warn"), (person.results, person.said)
    episode = load(recorded[0].recordings / recorded[2].data["folder"]).episodes[0]
    assert np.allclose(panel.arm("fr5"), episode.action[0, :6], atol=1e-3)


@pytest.mark.parametrize("name", ["", "../recorded", "nothing-here"])
def test_a_recording_that_is_not_there(recorded, name):
    with pytest.raises(Exception, match=r"name|dataset"):
        repeat(recorded, folder=name)


# --- a model


def trial(person):
    press(person)


def test_a_dry_run_of_the_model_moves_nothing(tmp_path):
    b, panel = practice(tmp_path, dry=True)
    panel.set_arm("fr5", READY)

    def look(person):
        time.sleep(1.5)
        assert person.seen["dry"]
        person._keys.append((time.monotonic(), model.START_STOP))

    keys = iter([model.START_STOP, model.QUIT])  # a dry run is not counted, so it stays trial 1

    def begin(person):
        person._keys.append((time.monotonic() + 0.1, next(keys)))

    rules = [("^Trial 1", begin), ("^Hold the pedal", trial), ("model runs", look),
             ("Did the model want", "yes")]  # fmt: skip
    person = Person(panel, rules)
    verdict = model.run(b, person)
    assert verdict.status in ("ok", "warn"), (person.results, person.said)
    assert np.allclose(panel.arm("fr5"), READY, atol=1e-6)
    assert not b.results.exists()  # a dry run is no trial


def test_trials_of_the_model(tmp_path):
    b, panel = practice(tmp_path, dry=False, results="made-up", slower=2)
    panel.set_arm("fr5", READY)

    def end(person):
        time.sleep(1.5)
        person._keys.append((time.monotonic(), model.START_STOP))

    answers = iter([model.YES, model.NO])

    def judge(person):
        still_braking = "STILL BRAKING" in person.texts[-1]
        release(person)
        if still_braking:
            return  # the page asks once more when the FR5 stands
        time.sleep(0.3)
        person._keys.append((time.monotonic(), next(answers)))

    rules = [("nobody knows", "go"), ("^Trial [12]", model.START_STOP), ("^Hold the pedal", trial),
             ("model runs", end), ("Did it do", judge), ("^Trial 3", model.QUIT)]  # fmt: skip
    person = Person(panel, rules)
    verdict = model.run(b, person)
    assert "1 of 2" in person.text("Trials"), (person.results, person.said)
    assert verdict.status in ("ok", "warn")
    assert np.abs(panel.arm("fr5") - READY).max() > 0.2  # it did move
    assert len(list((b.results / "made-up").iterdir())) >= 1


def test_trials_need_motion(tmp_path):
    b, panel = practice(tmp_path, dry=False, results="made-up")
    with pytest.raises(ConfigError, match="motion is not enabled"):
        model.run(replace(b, motion=False), Person(panel, []))


def test_practice_has_no_model_to_ask(tmp_path):
    b, panel = practice(tmp_path, folder="x")
    assert model.answers(b, Person(panel, [])).status == "skip"
