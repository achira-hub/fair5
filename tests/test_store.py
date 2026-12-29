"""The dataset on the disk: continuing it, and surviving failures and crashes."""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from vla_fr5.config import load_config
from vla_fr5.dataset_fields import build_features
from vla_fr5.store import EPISODES, JOURNAL, SESSIONS, Store, StoreError, _what_changed

pytest.importorskip("lerobot.datasets.lerobot_dataset")
SMALL = [f"cameras.{c}.{s}" for c in ("overhead", "wrist") for s in ("width=64", "height=48")]


@pytest.fixture
def config():
    return load_config(overrides=SMALL)


def opened(root, config, sensor=True):
    store = Store(root, config, "mock")
    store.open()
    store.begin_session({"leader": "UR3"}, sensor)
    return store


def fill(store, config, mark, steps=6, task="pick it up"):
    """Steps in which every value tells which episode and which step it belongs to."""
    for i in range(steps):
        frame = {"task": task}
        for name, f in build_features(config).items():
            value = 40 * mark if f["dtype"] == "video" else mark + i / 100
            frame[name] = np.full(
                f["shape"], value, "uint8" if f["dtype"] == "video" else f["dtype"]
            )
        store.add(frame)


def record(store, config, mark, **options):
    fill(store, config, mark, **options)
    store.save({"result": "success"})


def content(root):
    """(mark, steps) of every episode, read as a training program would."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset(f"local/{root.name}", root=root, video_backend="pyav")
    found = []
    for episode in data.meta.episodes:
        rows = [data[i] for i in range(episode["dataset_from_index"], episode["dataset_to_index"])]
        marks = [float(row["action"][0]) for row in rows]
        mark = round(marks[0])
        np.testing.assert_allclose(marks, mark + np.arange(len(rows)) / 100, atol=1e-5)
        for row in rows:
            for camera in ("overhead", "wrist"):
                shade = float(row[f"observation.images.{camera}"].mean()) * 255
                assert shade == pytest.approx(40 * mark, abs=4)
            assert int(row["episode_index"]) == episode["episode_index"]
        found.append((mark, len(rows)))
    return found


def lines(root, name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


def test_record_close_and_continue(tmp_path, config):
    root = tmp_path / "data"
    store = opened(root, config)
    record(store, config, 1, steps=5)
    record(store, config, 2, task="put it down")
    store.close()
    old = {p: p.read_bytes() for p in root.rglob("*") if p.suffix in (".mp4", ".parquet")}

    store = opened(root, config)
    assert store.saved == {"pick it up": 1, "put it down": 1}
    record(store, config, 3)
    store.close()
    assert content(root) == [(1, 5), (2, 6), (3, 6)]
    for path, data in old.items():
        assert path.name == "tasks.parquet" or path.read_bytes() == data

    episodes, sessions = lines(root, EPISODES), lines(root, SESSIONS)
    assert [e["episode"] for e in episodes] == [0, 1, 2]
    assert [e["session"] for e in episodes] == [0, 0, 1]
    assert [s["session"] for s in sessions] == [0, 1]
    assert sessions[0]["config"] == json.loads(json.dumps(config.to_dict()))
    assert sessions[0]["software"]["lerobot"] and len(sessions[0]["software"]["code_sha256"]) == 64
    assert "git_commit" in sessions[0]["software"]
    assert not (root / JOURNAL).exists() and not (root / "images").exists()


def test_discarded_steps_leave_no_trace(tmp_path, config):
    root = tmp_path / "data"
    store = opened(root, config)
    fill(store, config, 1)
    store.discard()
    record(store, config, 2, steps=4)
    fill(store, config, 3)
    store.close()
    assert content(root) == [(2, 4)]
    assert not list(root.rglob("*.png"))


def test_a_session_without_episodes_can_be_started_again(tmp_path, config):
    root = tmp_path / "data"
    for _ in range(2):
        opened(root, config).close()
    store = opened(root, config)
    record(store, config, 1)
    store.close()
    assert content(root) == [(1, 6)]


def test_saving_leaves_nothing_outside_the_dataset(tmp_path, config, monkeypatch, capfd):
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temporary))
    store = opened(tmp_path / "data", config)
    for mark in (1, 2, 3):
        record(store, config, mark)
        assert len(list(temporary.glob("vla-fr5-*"))) == 1
    store.close()
    assert not [p for p in temporary.iterdir() if p.is_dir()] and not (tmp_path / "cache").exists()
    assert capfd.readouterr() == ("", "")  # the screen belongs to the status line


def test_one_dataset_cannot_be_recorded_twice_at_once(tmp_path, config):
    first = opened(tmp_path / "data", config)
    fill(first, config, 1)
    first._begin_save()  # a second program must not undo this
    with pytest.raises(StoreError, match="in use by another"):
        opened(tmp_path / "data", config)
    first._end_save()
    first.save({})
    first.close()
    opened(tmp_path / "data", config).close()
    assert content(tmp_path / "data") == [(1, 6)]


def test_a_saved_episode_is_never_reported_as_lost(tmp_path, config, monkeypatch):
    store = opened(tmp_path / "data", config)
    fill(store, config, 1)
    monkeypatch.setattr(store, "_open", lambda: 1 / 0)
    with pytest.raises(StoreError, match="the episode is saved, but"):
        store.save({})
    store.close()
    assert content(tmp_path / "data") == [(1, 6)]


def test_failures_go_to_a_dataset_of_their_own(tmp_path, config):
    good, bad = opened(tmp_path / "data", config), opened(tmp_path / "data_failures", config)
    record(good, config, 1)
    fill(good, config, 2, steps=5)
    good.copy_to(bad, {"result": "failure"})
    record(good, config, 3)
    good.close()
    bad.close()
    assert content(tmp_path / "data") == [(1, 6), (3, 6)]
    assert content(tmp_path / "data_failures") == [(2, 5)]
    assert lines(tmp_path / "data_failures", EPISODES)[0]["result"] == "failure"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (["dataset.fps=15"], "30 steps per second"),
        (["cameras.wrist.width=32"], "these fields differ: observation.images.wrist"),
    ],
)
def test_other_settings_cannot_continue_a_dataset(tmp_path, config, change, reason):
    root = tmp_path / "data"
    store = opened(root, config)
    record(store, config, 1)
    store.close()
    with pytest.raises(StoreError, match=reason):
        Store(root, load_config(overrides=SMALL + change), "mock").open()
    with pytest.raises(StoreError, match="robot type 'mock'"):
        Store(root, config, "fr5").open()
    with pytest.raises(StoreError, match="gripper state"):
        opened(root, config, sensor=False)
    assert content(root) == [(1, 6)]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (["motion.max_speed_deg_s=5"], "the speed limit was 10.0, and is 5.0 now"),
        (["cameras.wrist.fps=15"], "the picture rate of wrist was 30, and is 15 now"),
        (["gripper.options={travel_s: 2}"], "the options of the gripper"),
        (["inputs.gripper.behaviour=proportional"], "the behaviour of the gripper input"),
    ],
)
def test_a_mixture_is_refused(tmp_path, config, change, reason):
    """The fields are the same, but a model would learn from two different setups."""
    root = tmp_path / "data"
    start = load_config(overrides=[*SMALL, "gripper.options={travel_s: 1}"])
    store = opened(root, start)
    record(store, start, 1)
    store.close()
    with pytest.raises(StoreError, match=reason):
        opened(root, load_config(overrides=[*SMALL, "gripper.options={travel_s: 1}", *change]))
    opened(root, start).close()


def test_a_file_that_has_the_name_of_the_lock_is_not_emptied(tmp_path, config):
    (lock := tmp_path / ".data.lock").write_text("somebody else's")
    opened(tmp_path / "data", config).close()
    assert lock.read_text() == "somebody else's"


BARE = "workspace.tool_offset_mm=[0,0,0]", "workspace.no_tool=true"


@pytest.mark.parametrize(
    ("before", "now", "refused"),
    [
        (["workspace.tool_offset_mm=[0,0,150]"], ["workspace.tool_offset_mm=[0,0,154]"], False),
        (["workspace.tool_offset_mm=[0,0,150]"], ["workspace.tool_offset_mm=[0,0,156]"], True),
        (["workspace.tool_offset_mm=[0,0,150]"], BARE, True),
        (BARE, ["workspace.tool_offset_mm=[0,0,30]"], True),
        (BARE, BARE, False),
        ([], ["workspace.tool_offset_mm=[0,0,150]"], False),  # it was not known before
    ],
)
def test_another_tool_cannot_continue_a_dataset(before, now, refused):
    session = {"config": load_config(None, [*SMALL, *before]).to_dict()}
    changed = _what_changed([session], {}, load_config(None, [*SMALL, *now]))
    assert bool(changed) is refused and all("length of the tool" in c for c in changed)


def test_a_tool_cannot_grow_a_little_every_day():
    """Each time it was compared with the last session only, and 4 mm more were always allowed."""
    config = [load_config(None, [*SMALL, f"workspace.tool_offset_mm=[0,0,{z}]"])
              for z in (150, 154, 158)]  # fmt: skip
    sessions = [{"config": c.to_dict()} for c in config[:2]]
    assert not _what_changed(sessions[:1], {}, config[1])
    assert _what_changed(sessions, {}, config[2]) == [
        "the length of the tool was [0.0, 0.0, 150.0], and is [0.0, 0.0, 158.0] now"
    ]


def test_another_fr5_cannot_continue_a_dataset(tmp_path, config):
    """V5 and V6 have links of different length."""
    root = tmp_path / "data"
    for generation in ("V5.0", "V6.0"):
        store = Store(root, config, "mock")
        store.open()
        try:
            if generation == "V6.0":
                with pytest.raises(StoreError, match=r"the FR5 was V5\.0, and is V6\.0 now"):
                    store.begin_session({"generation": generation}, True)
            else:
                store.begin_session({"generation": generation}, True)
                record(store, config, 1)
        finally:
            store.close()


def test_videos_of_a_crash_are_removed(tmp_path, config):
    """LeRobot makes them in folders of its own, and cannot do that itself after a crash."""
    root = tmp_path / "data"
    store = opened(root, config)
    record(store, config, 1)

    def make(name, file):
        (root / name).mkdir()
        (root / name / file).touch()

    make("tmp_clips_1", "holiday.mp4")  # somebody else's, and there before
    fill(store, config, 2)
    store._begin_save()
    make("tmpab12_x9k", "observation.images.wrist_001.mp4")
    make("tmpcd12_x9k", "observation.images.wrist_streaming.mp4")
    make("tmpfilme_24", "film.mp4")
    make("tmpnotes_24", "notes.txt")
    make("tmpzz12_x9k", "my notes.docx")
    store._lock.close()  # as the system does when a program dies
    opened(root, config).close()
    assert not (root / "tmpab12_x9k").exists() and not (root / "tmpcd12_x9k").exists()
    assert (root / "tmpfilme_24" / "film.mp4").exists()  # a person may use such names too
    assert (root / "tmpnotes_24" / "notes.txt").exists()
    assert (root / "tmpzz12_x9k" / "my notes.docx").exists()  # that is not from this program
    assert (root / "tmp_clips_1" / "holiday.mp4").exists()
    opened(root, config).close()  # nothing was interrupted, so nothing is removed
    assert (root / "tmp_clips_1" / "holiday.mp4").exists()
    assert content(root) == [(1, 6)]


@pytest.mark.parametrize("name", ["tmp_clips_1/a.mp4", "tmp20261223/list.txt", ".unfinished/x"])
def test_a_wrong_folder_loses_nothing(tmp_path, config, name):
    """Somebody gives `record` the folder of their videos."""
    videos = tmp_path / "Videos"
    for file in (videos / name, videos / "thesis.docx"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("important")
    with pytest.raises(StoreError, match="not a dataset"):
        opened(videos, config)
    assert (videos / name).read_text() == "important"


def test_a_folder_that_may_not_be_written_is_explained(tmp_path, config):
    (parent := tmp_path / "shared").mkdir()
    parent.chmod(0o500)
    try:
        with pytest.raises(StoreError, match="may not write in"):
            opened(parent / "data", config)
    finally:
        parent.chmod(0o700)


def session(config, generation="V6.0", **gripper):
    config = replace(config, gripper=replace(config.gripper, **gripper))
    return {"config": config.to_dict(), "robots": {"generation": generation}}, config


def test_another_plug_is_the_same_gripper(config):
    before, _ = session(config, options={"port": "/dev/ttyUSB0", "force": 20})
    _, now = session(config, options={"force": 20, "port": "/dev/ttyUSB1"})
    assert not _what_changed([before], {"generation": "V6.0"}, now)


@pytest.mark.parametrize(
    ("before", "now", "what"),
    [
        ({"options": {}}, {"options": {"force": 20}}, "options of the gripper"),
        ({"options": {"force": 20}}, {"options": {}}, "options of the gripper"),
        ({"type": "open_close"}, {"type": "continuous"}, "type of the gripper"),
    ],
)
def test_another_gripper_is_noticed(config, before, now, what):
    (old, _), (_, new) = session(config, **before), session(config, **now)
    assert what in _what_changed([old], {"generation": "V6.0"}, new)[0]


CAMERA = "cameras.wrist.options"


@pytest.mark.parametrize(
    ("before", "now", "what"),
    [
        ([], ["cameras.wrist.driver=usb"], "driver of camera wrist"),
        ([f"{CAMERA}={{serial: 7}}"], [f"{CAMERA}={{serial: 8}}"], "options of camera wrist"),
        (
            [f"{CAMERA}={{device: /dev/v4l/by-id/usb-A}}"],
            [f"{CAMERA}={{device: /dev/v4l/by-id/usb-B}}"], "options of camera wrist",
        ),
        ([f"{CAMERA}={{device: 0}}"], [f"{CAMERA}={{device: 2}}"], ""),  # another plug
        (
            ["workspace.tool_offset_mm=[0,0,150]"], ["workspace.tool_offset_mm=[0,0,190]"],
            "length of the tool",
        ),
        (["workspace.tool_offset_mm=[0,0,150]"], ["workspace.tool_offset_mm=[0,0,153]"], ""),
        ([], ["workspace.tool_offset_mm=[0,0,150]"], ""),  # it was not entered before
    ],
)  # fmt: skip
def test_another_camera_or_tool_is_noticed(before, now, what):
    old = load_config(overrides=[*SMALL, *before]).to_dict()
    new = load_config(overrides=[*SMALL, *now])
    changed = _what_changed([{"config": old, "robots": {}}], {}, new)
    assert what in changed[0] if what else not changed


def test_an_unknown_fr5_in_between_hides_nothing(config):
    sessions = [session(config, name)[0] for name in ("V5.0", "")]
    assert not _what_changed(sessions, {"generation": ""}, config)
    assert not _what_changed(sessions, {"generation": "V5.0"}, config)
    assert "V5.0, and is V6.0" in _what_changed(sessions, {"generation": "V6.0"}, config)[0]


def test_an_old_recording_says_why_it_cannot_be_continued(tmp_path, config, monkeypatch):
    fields = {k: v for k, v in build_features(config).items() if k != "debug.gripper_age_s"}
    with monkeypatch.context() as m:
        m.setattr("vla_fr5.store.build_features", lambda _: fields)
        m.setitem(globals(), "build_features", lambda _: fields)
        store = opened(tmp_path / "data", config)
        record(store, config, 1)
        store.close()
    with pytest.raises(StoreError, match="older version of this program"):
        opened(tmp_path / "data", config)


def test_two_programs_with_other_temporary_folders_still_see_each_other(
    tmp_path, config, monkeypatch
):
    first = opened(tmp_path / "data", config)
    (tmp_path / "other").mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "other"))
    with pytest.raises(StoreError, match="in use by another"):
        opened(tmp_path / "data", config)
    first.close()


@pytest.mark.parametrize("name", ["thesis.docx", "images/holiday.jpg", "meta/info.json/x"])
def test_a_folder_that_is_no_dataset_is_never_touched(tmp_path, config, name):
    file = tmp_path / "mine" / name
    file.parent.mkdir(parents=True)
    file.write_text("important")
    with pytest.raises(StoreError, match="not a dataset"):
        opened(tmp_path / "mine", config)
    assert file.read_text() == "important"


FOREIGN = [
    "images/holiday.jpg", "images/observation.images.wrist/me.png", "images/trip/frame-000001.png",
    "meta/thesis.docx", "videos/party.mp4", "data/table.csv", ".unfinished/x",
]  # fmt: skip


@pytest.mark.parametrize("episodes", [0, 1])
@pytest.mark.parametrize("name", FOREIGN)
def test_what_somebody_puts_in_a_dataset_is_never_deleted(tmp_path, config, name, episodes):
    """The pictures of a trip lay in `images`, and a dataset without an episode went with them."""
    root = tmp_path / "data"
    store = opened(root, config)
    if episodes:
        record(store, config, 1)
    fill(store, config, 2)
    store.close()
    lost = root / "images" / "observation.images.wrist" / "episode-000001" / "frame-000000.png"
    if episodes:  # a crash leaves such pictures
        lost.parent.mkdir(parents=True)
        lost.touch()
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text("important")
    if episodes:
        store = opened(root, config)
        assert not lost.exists()
        record(store, config, 3)
        store.close()
        assert content(root) == [(1, 6), (3, 6)]
    else:
        with pytest.raises(StoreError, match="it holds"):
            opened(root, config)
    assert (root / name).read_text() == "important"


def test_an_undo_removes_only_what_a_recording_makes(tmp_path, config):
    """The program died while it saved, and somebody looked at the dataset before the next start."""
    root = tmp_path / "data"
    store = opened(root, config)
    record(store, config, 1)
    notes = [root / name for name in FOREIGN]
    (root / "meta" / "notes.txt").write_text("before")
    fill(store, config, 2)
    store._begin_save()
    store._dataset.save_episode(parallel_encoding=False)
    store._dataset.finalize()
    store._lock.close()  # as the system does when a program dies
    for file in [*notes, root / "meta" / "notes.txt"]:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("important")
    opened(root, config).close()
    assert all(file.read_text() == "important" for file in [*notes, root / "meta" / "notes.txt"])
    assert content(root) == [(1, 6)] and not (root / JOURNAL / "files.json").exists()


@pytest.mark.parametrize("text", ["[]", '["my list"]', '{"a": 1}', "half a li"])
def test_a_list_that_is_not_ours_removes_nothing(tmp_path, config, text):
    root = tmp_path / "data"
    store = opened(root, config)
    record(store, config, 1)
    store.close()
    (root / JOURNAL).mkdir()
    (root / JOURNAL / "files.json").write_text(text)
    with pytest.raises(StoreError, match="was not made by this program"):
        opened(root, config)
    assert content(root) == [(1, 6)] and (root / JOURNAL / "files.json").read_text() == text


@pytest.mark.parametrize("text", ["{}", '{"total_episodes": 0}', "no json"])
def test_the_description_of_something_else_is_no_dataset(tmp_path, config, text):
    info = tmp_path / "mine" / "meta" / "info.json"
    info.parent.mkdir(parents=True)
    info.write_text(text)
    with pytest.raises(StoreError, match="is not a dataset"):
        opened(tmp_path / "mine", config)
    assert info.read_text() == text


def test_a_picture_that_never_reached_the_disk_is_noticed(tmp_path, config):
    root = tmp_path / "data"
    store = opened(root, config)
    record(store, config, 1)
    fill(store, config, 2)
    writer = store._dataset.writer
    writer._wait_image_writer()
    next((root / "images").rglob("frame-000005.png")).unlink()
    with pytest.raises(StoreError, match="the episode is lost"):
        store.save({})
    record(store, config, 3)
    store.close()
    assert content(root) == [(1, 6), (3, 6)]


CRASH = """
import os, sys
from pathlib import Path
sys.path[:0] = {path!r}
import test_store as t
from vla_fr5.config import load_config
from vla_fr5.store import Store
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_writer import DatasetWriter

config = load_config(overrides=t.SMALL)
store = t.opened(Path({root!r}), config)
if {before}:
    t.record(store, config, 1)
t.fill(store, config, 2)
owner, name, when = {point}
original = getattr(owner, name)

def die(*args, **kwargs):
    if when == "after":
        original(*args, **kwargs)
    os._exit(9)

setattr(owner, name, die)
store.save({{}})
"""


@pytest.mark.parametrize("before", [True, False], ids=["later", "first"])
@pytest.mark.parametrize(
    ("point", "survives"),
    [
        ("Store, '_begin_save', 'before'", False),
        ("DatasetWriter, '_save_episode_video', 'before'", False),
        ("DatasetWriter, '_save_episode_video', 'after'", False),
        ("LeRobotDataset, 'save_episode', 'after'", False),
        ("LeRobotDataset, 'finalize', 'after'", False),
        ("Store, '_check_saved', 'after'", False),
        ("Store, '_end_save', 'after'", True),
    ],
)
def test_a_crash_while_saving_costs_only_that_episode(tmp_path, config, before, point, survives):
    root = tmp_path / "data"
    code = CRASH.format(path=sys.path[:1] + [__file__.rpartition("/")[0]], root=str(root),
                        before=before, point=point)  # fmt: skip
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "TMPDIR": str(tmp_path)},
    )
    assert run.returncode == 9, run.stderr[-2000:]

    store = opened(root, config)
    record(store, config, 3)
    store.close()
    expected = [(1, 6)] * before + [(2, 6)] * survives + [(3, 6)]
    assert content(root) == expected
    assert [e["episode"] for e in lines(root, EPISODES)] == list(range(len(expected)))
    assert not (root / JOURNAL).exists() and not (root / "images").exists()


def test_a_crash_during_the_undo_is_undone_as_well(tmp_path, config, monkeypatch):
    root = tmp_path / "data"
    store = opened(root, config)
    record(store, config, 1)
    fill(store, config, 2)
    store._begin_save()
    store._dataset.save_episode(parallel_encoding=False)
    store._dataset.finalize()
    store._lock.close()  # as the system does when a program dies
    copy, calls = shutil.copy2, []

    def fails_once(source, target):
        calls.append(source)
        if len(calls) == 2:
            raise OSError("power cut")
        return copy(source, target)

    monkeypatch.setattr("vla_fr5.store.shutil.copy2", fails_once)
    with pytest.raises(OSError, match="power cut"):
        Store(root, config, "mock").open()
    store = opened(root, config)
    record(store, config, 3)
    store.close()
    assert content(root) == [(1, 6), (3, 6)]
