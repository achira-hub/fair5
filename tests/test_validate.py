"""`validate`: a good episode passes, and each kind of damage is found and named."""

import json
import re
import shutil
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from vla_fr5.config import load_config
from vla_fr5.dataset_fields import build_features
from vla_fr5.episodes import Episode, Video, load
from vla_fr5.store import JOURNAL, Store, StoreError
from vla_fr5.validate import check_numbers, gripper_ignores, measure_lag, run_validate, validate

SMALL = [f"cameras.{c}.{s}" for c in ("overhead", "wrist") for s in ("width=64", "height=48")]
FPS = 30
START = 3_000_000.0
"""The clock of a computer that has been running for five weeks."""


def path(t):
    """Every joint swings by 8 degrees, at most at 8.4 deg/s."""
    swing = 8 * np.sin(np.outer(t, np.ones(6)) * 2 * np.pi / 6)
    gripper = np.where((t % 6 > 2) & (t % 6 < 4), 0.0, 1.0)
    return np.column_stack([np.array([0, -90, 90, -90, -90, 0]) + swing, gripper])


def make(seconds=8.0, lag_s=0.042, number=0, late_s=0.0) -> Episode:
    """What the recorder would save: commands every 8 ms, and an FR5 that follows `lag_s` later.
    Every ninth step comes `late_s` late."""
    chance = np.random.default_rng(number)
    steps = np.arange(round(seconds * FPS))
    since = steps / FPS + chance.normal(0, 0.001, len(steps)) + late_s * (steps % 9 == 8)
    now = START + since - since.min()
    sent = np.floor(now / 0.008) * 0.008
    ages = {
        "leader": np.full(len(now), 0.005),
        "command": now - sent,
        "follower": chance.uniform(0.005, 0.015, len(now)),
        "overhead": np.full(len(now), 0.0002),
        "wrist": np.full(len(now), 0.020),
        "gripper": np.full(len(now), 0.010),
    }
    settings = load_config(overrides=SMALL).to_dict()
    videos = {name: Video(None, 0, 0) for name in ("overhead", "wrist")}  # type: ignore[arg-type]
    state = path(now - ages["follower"] - lag_s - START)
    return Episode(number, "pick", FPS, state, path(sent - START), now, ages, videos, {}, settings)


def changed(episode: Episode, name: str, rows, column, value) -> Episode:
    values = getattr(episode, name).copy()
    values[rows, column] = value(values[rows, column]) if callable(value) else value
    return replace(episode, **{name: values})


def test_a_good_episode_passes_and_its_delay_is_measured():
    for lag in (0.020, 0.042, 0.150):
        result = check_numbers(make(lag_s=lag))
        assert not result.errors and not result.warnings
        assert result.lag_s == pytest.approx(lag, abs=0.004)
        assert result.lag_error_deg and result.lag_error_deg < 0.05
        assert result.missing_steps == 0


def hole(e):
    return replace(e, time_s=e.time_s + np.where(np.arange(len(e.time_s)) > 100, 0.1, 0))


def slow_pace(e):
    return replace(e, time_s=START + (e.time_s - START) * 1.2)


def camera_of_the_future(e):
    return replace(e, ages_s={**e.ages_s, "wrist": e.ages_s["wrist"] - 1.8e9})


def silent_camera(e):
    age = e.ages_s["wrist"].copy()
    age[50:60] = 0.02 + np.arange(10) / FPS
    return replace(e, ages_s={**e.ages_s, "wrist": age})


ERRORS = {
    "there is a hole of 13": hole,
    "25.0 steps a second instead of 30": slow_pace,
    "wrist camera was silent for 0.32 s": silent_camera,
    "times of the wrist camera lie in the future": camera_of_the_future,
    "missing or infinite": lambda e: changed(e, "action", 10, 3, np.nan),
    "command is 5.0 deg outside the range of J6": lambda e: changed(e, "action", 9, 5, 175.0),
    "FR5 is 2.0 deg outside the range of J1": lambda e: changed(e, "state", 9, 0, -172.0),
    "command of J2 moves at": lambda e: changed(e, "action", slice(90, None), 1, lambda q: q + 3),
    "J4 of the FR5 is 6.0 deg away": lambda e: changed(e, "state", 9, 3, e.action[9, 3] + 6),
    "gripper command is not between": lambda e: changed(e, "action", 9, 6, 1.5),
    "only a copy of the command, and": lambda e: replace(e, state=e.action),
    "a copy of the command of 1 steps before": lambda e: replace(
        e, state=np.column_stack([np.roll(e.action, 1, axis=0)[:, :6], e.state[:, 6]])
    ),
    "follows only 8 ms after its command": lambda e: make(lag_s=0.008),
    "sensor does not react": lambda e: changed(e, "state", slice(None), 6, 1.0),
    "sensor moves the other way": lambda e: changed(e, "state", slice(None), 6, lambda x: 1 - x),
    "moves before its command": lambda e: replace(e, state=e.action, action=e.state),
    "time runs backwards": lambda e: replace(e, time_s=e.time_s[::-1]),
    "only 2 steps": lambda e: replace(e, time_s=e.time_s[:2]),
}


@pytest.mark.parametrize("text", ERRORS)
def test_damage_is_found_and_named(text):
    found = check_numbers(ERRORS[text](make())).errors
    assert any(text in error for error in found), found


def waits(e, steps):
    """The same movement, but the operator hesitates before it."""
    hold = lambda rows: np.concatenate([np.repeat(rows[:1], steps, 0), rows])[: len(rows)]  # noqa: E731
    return replace(e, action=hold(e.action), state=hold(e.state))


WARNINGS = {
    "switches twice within 0.3 s": lambda e: changed(e, "action", slice(90, 94), 6, 1.0),
    "follows 300 ms after": lambda e: make(lag_s=0.3),
    "no joint turns more than": lambda e: changed(e, "action", slice(None), slice(0, 6), 1.0),
    "dropped 12 pictures": lambda e: replace(e, note={"dropped_pictures": {"wrist": 12}}),
    "settings are unknown": lambda e: replace(e, settings={}),
    "uneven steps": lambda e: make(late_s=0.02),
    "nothing moves in the first 1.6 s": lambda e: waits(e, 45),
    "away from its command on average": lambda e: changed(
        e, "state", slice(None), slice(0, 6), lambda q: q + 1
    ),
}


@pytest.mark.parametrize("text", WARNINGS)
def test_oddities_are_warnings_only(text):
    result = check_numbers(WARNINGS[text](make()))
    assert any(text in warning for warning in result.warnings), result.warnings
    if text != "no joint turns more than":  # there, the FR5 is also far from its command
        assert not result.errors


def test_only_the_joints_can_be_a_copy():
    """The gripper is measured, and still the angles are not."""
    e = make()
    copied = replace(e, state=np.column_stack([e.action[:, :6], e.state[:, 6]]))
    assert not np.array_equal(copied.state, copied.action)
    assert "only a copy of the command, and" in check_numbers(copied).errors[0]


@pytest.mark.parametrize("width", [0.0, 0.4, 0.8])
def test_a_gripper_that_holds_something_is_right(width):
    """It stops at the object, far from "closed"."""
    e = make()
    late = np.roll(e.action[:, 6], 12)  # it needs 0.4 s
    held = changed(e, "state", slice(None), 6, np.maximum(late, width))
    assert not check_numbers(held).errors


def test_a_gripper_that_moves_all_the_time_is_judged_too():
    e = make()
    wave = 0.5 + 0.5 * np.sin(e.time_s - e.time_s[0])
    used = changed(e, "action", slice(None), 6, wave)
    follows = changed(used, "state", slice(None), 6, np.roll(wave, 3))
    assert not check_numbers(follows).errors
    stuck = changed(used, "state", slice(None), 6, 0.5)
    assert "always gives the same value" in check_numbers(stuck).errors[0]


def test_steps_that_were_missed_are_counted():
    e = make()
    late = replace(e, time_s=e.time_s + (np.arange(len(e.time_s)) > 100) / FPS)
    result = check_numbers(late)
    assert result.missing_steps == 1 and not result.errors


def test_no_delay_is_made_up_from_a_very_short_or_still_episode():
    assert measure_lag(make(seconds=1.0)) is None


# --- with a dataset on the disk ------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Four episodes: good, wrist picture stands still, wrist lens covered, good."""
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    config = load_config(overrides=[*SMALL, "tasks=[pick, place]"])
    root = tmp_path_factory.mktemp("validate") / "blocks"
    store = Store(root, config, "mock")
    store.open()
    store.begin_session({}, True)
    background = np.random.default_rng(0).integers(60, 120, (48, 64, 3))
    for number in range(4):
        e = make(seconds=4, number=number)
        for i in range(len(e.time_s)):
            frame = {"task": "place" if number == 3 else "pick"}
            for name, rows in (("observation.state", e.state), ("action", e.action)):
                frame[name] = np.append(np.radians(rows[i, :6]), rows[i, 6]).astype(np.float32)
            for name in build_features(config):
                if name.endswith("_age_s"):
                    age = e.ages_s[name.removeprefix("debug.").removesuffix("_age_s")][i]
                    frame[name] = np.array([age], np.float32)
                elif name.startswith("observation.images"):
                    picture = background.copy()
                    x = 5 + (0 if number == 1 and "wrist" in name else i // 3)
                    picture[10:40, x : x + 8] = 230
                    covered = number == 2 and "wrist" in name
                    frame[name] = (picture * (not covered)).astype(np.uint8)
            frame["debug.leader_rad"] = np.zeros(6, np.float32)
            frame["debug.time_s"] = np.array([e.time_s[i]])
            store.add(frame)
        store.save({"result": "success", "dropped_pictures": {"overhead": 0, "wrist": number // 2}})
    store.close()
    return root


def test_episodes_are_read_back_as_they_were_recorded(dataset):
    recording = load(dataset)
    assert recording.robot_type == "mock" and [e.number for e in recording.episodes] == [0, 1, 2, 3]
    for number, e in enumerate(recording.episodes):
        original = make(seconds=4, number=number)
        np.testing.assert_allclose(e.state, original.state, atol=1e-4)
        np.testing.assert_allclose(e.action, original.action, atol=1e-4)
        np.testing.assert_array_equal(e.time_s, original.time_s)
        np.testing.assert_allclose(e.ages_s["wrist"], original.ages_s["wrist"], atol=1e-6)
        assert e.settings["motion"] == original.settings["motion"]
        assert e.note["dropped_pictures"]["wrist"] == number // 2
    assert [e.task for e in recording.episodes] == ["pick", "pick", "pick", "place"]


def test_report_of_a_whole_dataset(dataset, capsys):
    before = {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}
    assert run_validate(dataset) is False
    text = capsys.readouterr().out
    assert "3 x pick" in text and "1 x place" in text and "less than half as many" in text
    assert "follows its command after 4" in text and "wrist: 2 pictures dropped" in text
    assert "WARNING  episode 1: the wrist picture stays the same for 3." in text
    assert "ERROR    episode 2: the wrist pictures show nothing" in text
    assert "--exclude 2\n" in text
    assert text.count("ERROR") == 1 and text.count("WARNING") == 2, text
    report = dataset.with_name("blocks_report")
    assert (report / "report.txt").read_text() in text
    assert len(list(report.glob("episode_*.png"))) == 4
    assert {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()} == before


def test_single_episodes_can_be_chosen(dataset, capsys):
    assert run_validate(dataset, only=[0, 3], plots=False) is True
    assert "2 episodes" in capsys.readouterr().out
    with pytest.raises(StoreError, match="no episode 7"):
        validate(load(dataset), [0, 7])


def test_videos_that_are_damaged_or_too_short_are_found(dataset):
    recording = load(dataset)
    e = recording.episodes[0]
    video = e.videos["wrist"]
    for other, text in (
        (replace(video, end_s=video.end_s - 0.5), "has 105 pictures for 120 steps"),
        (replace(video, path=dataset / "meta" / "info.json"), "cannot be read"),
        (replace(video, path=dataset / "gone.mp4"), "cannot be read"),
    ):
        damaged = replace(recording, episodes=[replace(e, videos={"wrist": other})])
        ((result),) = validate(damaged)
        assert any(text in error for error in result.errors), result.errors


def test_what_is_no_finished_dataset_is_refused(dataset, tmp_path):
    with pytest.raises(StoreError, match="is not a dataset"):
        load(tmp_path)
    (dataset / JOURNAL).mkdir()
    try:
        (dataset / JOURNAL / "files.json").write_text("[]")
        with pytest.raises(StoreError, match="interrupted"):
            load(dataset)
    finally:
        (dataset / JOURNAL / "files.json").unlink()
        (dataset / JOURNAL).rmdir()
    store = Store(tmp_path / "empty", load_config(), "mock")
    store.open()
    store.close()
    with pytest.raises(StoreError, match="no episodes yet"):
        load(tmp_path / "empty")


# --- the gripper: what is right, and what is not


def grip(command, state, fps=FPS):
    """`command` and `state`: [seconds, value] pairs. The sensor needs 0.3 s for its way."""
    rows = [np.repeat([v for _, v in x], [round(s * fps) for s, _ in x]) for x in (command, state)]
    size = min(map(len, rows))
    smooth = np.convolve(np.pad(rows[1], 9, "edge"), np.ones(10) / 10, "full")[9 : 9 + size]
    return gripper_ignores(smooth, rows[0][:size].astype(float), fps)


RIGHT = {
    "a wide object": ([(2, 1), (3, 0), (2, 1)], [(2.2, 1), (3, 0.96), (2, 1)]),
    "squeezes harder": ([(2, 0.45), (3, 0.1)], [(5, 0.5)]),
    "holds, and lets go only a little": ([(2, 0), (3, 0.35)], [(5, 0.5)]),
    "holds something from the start": ([(5, 0)], [(5, 0.55)]),
    "grasps twice": ([(1, 1), (2, 0), (1, 1), (2, 0)], [(1.2, 1), (2, 0.5), (1, 1), (2, 0.5)]),
}


@pytest.mark.parametrize("name", RIGHT)
def test_a_gripper_that_works_is_never_called_stuck(name):
    assert grip(*RIGHT[name]) == ""


WRONG = {
    "stuck open": ([(2, 1), (3, 0), (2, 1)], [(7, 1.0)], "not react|same value"),
    "never moved": ([(2, 1), (3, 0)], [(5, 0.55)], "same value"),
    "stuck in the middle": ([(2, 0), (3, 1)], [(5, 0.2)], "not react"),
    "unplugged after the grasp": ([(2, 1), (3, 0), (3, 1)], [(2.2, 1), (6, 0.5)], "not react"),
    "swapped, short rests": ([(1, 1), (6, 0), (1, 1)], [(1.2, 0), (6, 1), (1, 0)], "other way"),
    "swapped, closed at once": ([(1.2, 1), (6, 0)], [(1.4, 0), (6, 1)], "other way"),
}


@pytest.mark.parametrize("name", WRONG)
def test_a_gripper_that_does_not_work_is_named(name):
    command, state, text = WRONG[name]
    assert re.search(text, grip(command, state))


# --- the delay


@pytest.mark.parametrize("beside", [0.05, 0.1])
def test_an_arm_that_stands_beside_its_command_is_not_too_fast(beside):
    """It hardly moves, and always stands a little to the side. The delay is then hard to see."""
    chance = np.random.default_rng(3)
    for number in range(12):
        e = make(lag_s=0.06, number=number)
        small = np.array([1, 1, 1, 1, 1, 1, 8]) / 8  # 1 degree to each side
        middle = np.array([0, -90, 90, -90, -90, 0, 0])
        action, state = ((x - middle) * small + middle for x in (e.action, e.state))
        state[:, :6] += chance.normal(0, beside, 6)
        assert not check_numbers(replace(e, action=action, state=state)).errors


def test_an_arm_without_a_delay_is_still_noticed_when_it_hardly_moves():
    e = make(lag_s=0.0)
    noise = np.random.default_rng(1).normal(0, 0.002, (len(e.state), 6))
    middle = np.array([0, -90, 90, -90, -90, 0])
    rows = (path(e.time_s - e.ages_s["follower"] - START)[:, :6] - middle) / 4 + middle
    state = np.column_stack([rows + noise, e.state[:, 6]])
    action = np.column_stack([(e.action[:, :6] - middle) / 4 + middle, e.action[:, 6]])
    assert any("No robot" in x or "before" in x for x in
               check_numbers(replace(e, action=action, state=state)).errors)  # fmt: skip


# --- what a person left out


def test_ticks_belong_to_a_recording_and_not_to_its_name(tmp_path):
    from vla_fr5.episodes import leave_out, left_out
    from vla_fr5.store import SESSIONS

    def recording(name, started):
        file = tmp_path / name / SESSIONS
        file.parent.mkdir(parents=True)
        file.write_text(f'{{"started": "{started}"}}\n{{"started": "later"}}\n')
        return tmp_path / name

    cube = recording("cube", "Monday")
    leave_out(cube, [40, 2])
    assert left_out(cube) == [2, 40]
    with (cube / SESSIONS).open("a") as file:  # the recording goes on
        file.write('{"started": "Tuesday"}\n')
    assert left_out(cube) == [2, 40]
    shutil.copytree(cube, tmp_path / "gpu" / "copied")  # to the training computer, and nothing else
    assert left_out(tmp_path / "gpu" / "copied") == [2, 40]
    cube.rename(tmp_path / "bowl")
    assert left_out(tmp_path / "bowl") == [2, 40]
    assert left_out(recording("cube", "Friday")) == []


@pytest.mark.parametrize("text", ["", "{", '{"episodes": "3"}', "[3]", '{"episodes": null}'])
def test_ticks_that_cannot_be_read_are_not_forgotten(tmp_path, text):
    """An empty list came back, and the next tick on the page then replaced the damaged file."""
    from vla_fr5.episodes import LEFT_OUT, leave_out, left_out
    from vla_fr5.store import StoreError

    (file := tmp_path / "cube" / LEFT_OUT).parent.mkdir(parents=True)
    leave_out(tmp_path / "cube", [3])
    file.write_text(text)
    with pytest.raises(StoreError, match="cannot be read"):
        left_out(tmp_path / "cube")
    assert file.read_text() == text


def test_ticks_from_before_are_still_found(tmp_path):
    from vla_fr5.episodes import identity, leave_out, left_out

    cube = tmp_path / "cube"
    (cube / "meta").mkdir(parents=True)
    (cube / "meta" / "info.json").write_text("{}")
    beside = tmp_path / "cube_report" / "left_out.json"
    beside.parent.mkdir()
    beside.write_text(json.dumps({"recording": identity(cube), "episodes": [3]}))
    assert left_out(cube) == [3]
    leave_out(cube, [])
    assert left_out(cube) == []


def test_ticks_that_come_at_the_same_time_all_count(tmp_path, monkeypatch):
    from vla_fr5.web.library import Library

    (tmp_path / "cube" / "meta").mkdir(parents=True)
    library = Library(tmp_path, tmp_path)
    monkeypatch.setattr(library, "_episode", lambda *_: None)
    read = library.left_out
    monkeypatch.setattr(library, "left_out", lambda name: (read(name), time.sleep(0.02))[0])
    threads = [threading.Thread(target=library.leave_out, args=("cube", n, True)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert read("cube") == list(range(8))


def test_old_readings_are_noticed():
    e = make()
    ages = {**e.ages_s, "follower": e.ages_s["follower"] + 0.05}
    assert any(
        "angles of the FR5 were" in x for x in check_numbers(replace(e, ages_s=ages)).warnings
    )
    assert not any("angles of the FR5 were" in x for x in check_numbers(e).warnings)
    ages = {**e.ages_s, "gripper": np.full(len(e.time_s), 0.4)}
    assert any("gripper gave no new" in x for x in check_numbers(replace(e, ages_s=ages)).errors)
