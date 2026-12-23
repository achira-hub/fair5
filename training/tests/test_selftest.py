import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import CONFIGS

from vla_fr5_train import evaluate as ev
from vla_fr5_train import probe
from vla_fr5_train import selftest as st
from vla_fr5_train.checks import ACTION, GRIPPER, STATE, check_dataset, open_dataset
from vla_fr5_train.practice import make_practice_dataset, motion
from vla_fr5_train.prepare import prepare
from vla_fr5_train.probe import Result


@pytest.fixture(scope="module")
def practice(tmp_path_factory):
    root = tmp_path_factory.mktemp("practice") / "data"
    make_practice_dataset(root, episodes=4, seconds=2.5)
    return root


def checkpoint(folder, split=0.1):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train_config.json").write_text(json.dumps({"dataset": {"eval_split": split}}))
    return folder


def test_practice_data_passes_our_own_checks(practice):
    report = check_dataset(practice)
    assert not report.errors
    data = open_dataset(practice)
    tasks = [t[0] for t in data.meta.episodes["tasks"]]
    assert tasks == ["pick up the red block", "pick up the blue block"] * 2
    with pytest.raises(FileExistsError):
        make_practice_dataset(practice)


def test_practice_arm_closes_only_when_it_is_down_at_the_block():
    block = np.array([200.0, 300.0])
    tool, lowered, opening = motion(block, 240)
    first_closed = int(np.argmin(opening))
    assert np.allclose(tool[first_closed], block) and lowered[first_closed] == 1
    assert lowered[0] == lowered[-1] == 0


@pytest.mark.parametrize("share", [0.0, 0.1, 0.5])
def test_held_out_episodes_are_the_ones_lerobot_holds_out(practice, share, monkeypatch):
    from lerobot.configs.default import DatasetConfig
    from lerobot.datasets import factory

    chosen = []
    data = open_dataset(practice)
    monkeypatch.setattr(factory, "make_dataset", lambda cfg: data)
    monkeypatch.setattr(
        factory, "LeRobotDataset", lambda *a, episodes=None, **k: chosen.append(episodes) or data
    )
    cfg = SimpleNamespace(
        dataset=DatasetConfig(repo_id="x", root=str(practice), eval_split=share),
        trainable_config=None, tolerance_s=1e-4, rename_map={},
    )  # fmt: skip
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *a, **k: None)
    factory.make_train_eval_datasets(cfg)
    tasks = [t[0] for t in data.meta.episodes["tasks"]]
    train, held_out = ev.split_episodes(tasks, share)
    if share == 0:
        assert (train, held_out, chosen) == ([0, 1, 2, 3], [], [])
    else:
        assert [sorted(c) for c in chosen] == [train, held_out]


def fake_model(monkeypatch, root, actions):
    """A model whose prediction is computed from the true recording."""
    data = open_dataset(root).hf_dataset.with_format("numpy")
    state, action = np.stack(data[STATE]), np.stack(data[ACTION])
    used = []

    def predict(item):
        used.append(int(item["episode_index"]))
        i = int(item["index"])
        return actions(state[i], np.pad(action[i : i + 50], ((0, 50), (0, 0)), "edge")[:50])

    monkeypatch.setattr(ev, "load_model", lambda path, device: predict)
    return used


def test_a_perfect_model_scores_zero_error(practice, tmp_path, monkeypatch):
    used = fake_model(monkeypatch, practice, lambda state, action: action)
    score = ev.evaluate(checkpoint(tmp_path), practice)
    assert score.joint_deg == 0 and score.gripper == 1 and score.still_deg > 0.5
    assert set(used) == {2, 3} and score.steps == 150  # only the held-out episodes
    ev.save_picture(score, tmp_path / "picture.png")
    assert (tmp_path / "picture.png").stat().st_size > 10_000

    used.clear()
    ev.evaluate(checkpoint(tmp_path), practice, training_episodes=True)
    assert set(used) == {0, 1}


def test_a_model_that_never_moves_scores_the_same_as_the_comparison(
    practice, tmp_path, monkeypatch
):
    fake_model(monkeypatch, practice, lambda state, action: np.repeat(state[None], 50, 0))
    score = ev.evaluate(checkpoint(tmp_path), practice)
    assert score.joint_deg == pytest.approx(score.still_deg)


def test_bad_predictions_and_missing_episodes_are_reported(practice, tmp_path, monkeypatch):
    fake_model(monkeypatch, practice, lambda state, action: action * np.nan)
    with pytest.raises(RuntimeError, match="infinite"):
        ev.evaluate(checkpoint(tmp_path), practice)
    with pytest.raises(ValueError, match="no held-out"):
        ev.evaluate(checkpoint(tmp_path, split=0.0), practice)


@pytest.fixture
def parts(monkeypatch, tmp_path):
    """The self-test without the slow parts. `fits` says which memory tests succeed."""
    seen = SimpleNamespace(fits=[], probes=[], trained=[], code=0, error=0.2)

    def measure(config, data, batches, extra):
        seen.probes.append(extra)
        return Result(8, 30.0, 0.5) if seen.fits.pop(0) else None

    def train(config, data, run, passes, options, checkpoints):
        seen.trained.append(options)
        seen.passes = passes
        return seen.code

    def fake_prepare(settings, recording, data, exclude):
        (data / "meta").mkdir(parents=True)
        info = {"total_frames": 3000, "features": {"camera": {"dtype": "video"}}}
        (data / "meta" / "info.json").write_text(json.dumps(info))
        return SimpleNamespace(errors=[])

    def evaluate(path, data, training, device, limit):
        picture = np.zeros((5, GRIPPER + 1))
        return ev.Score(seen.error, 2.0, 0.99, 100, picture, picture)

    monkeypatch.setattr(probe, "probe", measure)
    monkeypatch.setattr(probe, "gpu", lambda: ("test GPU", 39.4))
    monkeypatch.chdir(tmp_path)  # the measurements are kept in the working folder
    monkeypatch.setattr(st, "train", train)
    monkeypatch.setattr(st, "evaluate", evaluate)
    monkeypatch.setattr(st, "prepare", fake_prepare)
    monkeypatch.setattr(st, "check_model", lambda settings: None)
    monkeypatch.setattr(st, "computer", lambda: ["GPU: test"])
    seen.run = lambda out, name="pi05": st.selftest(
        CONFIGS / f"{name}.yaml", out, [], make_data=lambda path: path.mkdir()
    )
    return seen


def test_selftest_trains_the_largest_version_that_fits_and_continues(parts, tmp_path):
    parts.fits = [False, True]
    assert parts.run(tmp_path) == 0
    assert "--policy.freeze_vision_encoder=true" in parts.trained[0]
    assert "--batch_size=8" in parts.trained[0]
    assert "--accelerator.gradient_accumulation.steps=4" in parts.trained[0]
    assert parts.passes * 3000 * 0.9 / 32 == pytest.approx(2000)  # updates
    report = (tmp_path / "report.txt").read_text()
    assert (
        "What fits: vision encoder frozen, batch 8" in report
        and "RESULT: the model learned" in report
    )
    assert (tmp_path / "new-episode.png").exists()

    assert parts.run(tmp_path) == 0  # the same command again
    assert len(parts.probes) == 2  # memory is not measured twice


@pytest.mark.parametrize(
    ("fits", "code", "error", "result", "text"),
    [
        (False, 0, 0.2, 1, "does not fit on this GPU"),
        (True, 7, 0.2, 7, "stopped with error 7"),
        (True, 0, 1.9, 2, "did not learn"),
    ],
)
def test_selftest_never_reports_a_failure_as_success(
    parts, tmp_path, fits, code, error, result, text
):
    parts.fits, parts.code, parts.error = [fits], code, error
    assert parts.run(tmp_path, "groot") == result
    assert text in (tmp_path / "report.txt").read_text()


def test_practice_data_can_be_prepared_for_both_models(practice, pi05, groot, tmp_path):
    for name, settings in (("pi05", pi05), ("groot", groot)):
        assert not prepare(settings, practice, tmp_path / name, []).errors


def test_selftest_stops_at_once_without_the_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="vla download"):
        st.selftest(CONFIGS / "pi05.yaml", tmp_path / "out", ["--policy.pretrained_path=/none"])
    assert not (tmp_path / "out").exists()
