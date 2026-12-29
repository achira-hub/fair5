"""The gripper direction is the dangerous part: a mistake would open the gripper instead of closing
it. So these tests run LeRobot's own input and output steps, also after saving and loading them."""

import hashlib
import json
import shutil

import numpy as np
import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from vla_fr5_train.checks import ACTION, GRIPPER, MIN_RANGE_RAD, STATE, open_dataset
from vla_fr5_train.prepare import (
    LEFT_OUT,
    NOTE,
    forgotten_in,
    pi05_stats,
    prepare,
    prepare_once,
    read_note,
)

OPEN, CLOSED = 1.0, 0.0


def fingerprint(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }  # fmt: skip


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    """A stand-in. The real one needs a licence and has nothing to do with the numbers here."""
    folder = tmp_path_factory.mktemp("tokenizer")
    raw = Tokenizer(models.WordLevel({"<pad>": 0, "<unk>": 1}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>"
    ).save_pretrained(folder)
    return str(folder)


@pytest.fixture
def pi05_copy(recording, pi05, tmp_path):
    prepare(pi05, recording, tmp_path / "pi05", [])
    return tmp_path / "pi05"


def pi05_processors(copy, tokenizer):
    dataset = open_dataset(copy)
    config = PI05Config(
        device="cpu", use_relative_actions=True, text_tokenizer_name=tokenizer,
        action_feature_names=dataset.meta.features[ACTION]["names"],
        input_features={STATE: PolicyFeature(FeatureType.STATE, (7,))},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (7,))},
    )  # fmt: skip
    return make_pre_post_processors(config, dataset_stats=dataset.meta.stats)


def sample(gripper_state, gripper_action):
    state = torch.tensor([[0.2, -1.5, 1.4, -1.4, -1.5, 0.1, gripper_state]])
    joints = state[:, None, :6] + torch.linspace(0, 0.2, 50)[None, :, None]
    action = torch.cat([joints, torch.full((1, 50, 1), gripper_action)], dim=-1)
    return {STATE: state, ACTION: action, "task": ["pick"]}


@pytest.mark.parametrize("saved", [False, True], ids=["new", "saved and loaded"])
def test_pi05_sees_its_own_gripper_direction_and_the_robot_sees_ours(
    pi05_copy, tokenizer, tmp_path, saved
):
    before, after = pi05_processors(pi05_copy, tokenizer)
    if saved:
        before.save_pretrained(tmp_path / "checkpoint")
        after.save_pretrained(tmp_path / "checkpoint")
        before, after = make_pre_post_processors(
            PI05Config(device="cpu"), pretrained_path=str(tmp_path / "checkpoint")
        )
    for ours, model in ((CLOSED, 1.0), (OPEN, -1.0), (0.25, 0.5)):  # pi0.5: closed is high
        batch = sample(ours, ours)
        seen = before(batch)
        torch.testing.assert_close(seen[STATE][:, GRIPPER], torch.tensor([model]))
        torch.testing.assert_close(seen[ACTION][..., GRIPPER], torch.full((1, 50), model))
        torch.testing.assert_close(after(seen[ACTION]), batch[ACTION], atol=1e-5, rtol=0)


def test_pi05_joints_are_relative_and_well_scaled(pi05_copy, tokenizer, recording):
    before, _ = pi05_processors(pi05_copy, tokenizer)
    dataset = open_dataset(recording)
    state = torch.stack(list(dataset.hf_dataset[STATE]))
    action = torch.stack(list(dataset.hf_dataset[ACTION]))
    batch = {STATE: state[:1], ACTION: action[None, :50], "task": ["pick"]}
    seen = before(batch)[ACTION][..., :6]
    assert seen.abs().max() < 1.5
    # A pose far from the training poses gives the same input, because only the change counts.
    batch = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
    batch[STATE][..., :6] += 0.3
    batch[ACTION][..., :6] += 0.3
    torch.testing.assert_close(before(batch)[ACTION][..., :6], seen, atol=1e-4, rtol=0)


def groot_processors(dataset, groot, base):
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "Gr00tN1d7"}))
    (base / "processor_config.json").write_text(
        json.dumps({"processor_kwargs": {"use_percentiles": True, "use_relative_action": True}})
    )
    policy = groot["policy"]
    config = GrootConfig(
        device="cpu", base_model_path=str(base), embodiment_tag=policy["embodiment_tag"],
        chunk_size=policy["chunk_size"], n_action_steps=policy["n_action_steps"],
        use_relative_actions=True, relative_exclude_joints=policy["relative_exclude_joints"],
        input_features={STATE: PolicyFeature(FeatureType.STATE, (7,))},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (7,))},
    )  # fmt: skip
    return make_pre_post_processors(
        config, dataset_stats=dataset.meta.stats, dataset_meta=dataset.meta
    )


def pack(before, state, action):
    """GR00T's training targets. Stops before the step that needs NVIDIA's licensed tokenizer.

    That step does not touch numbers.
    """
    images = {f"observation.images.{c}": torch.zeros(1, 3, 48, 64) for c in ("overhead", "wrist")}
    for seen in before.step_through({STATE: state, ACTION: action, "task": ["pick"], **images}):
        if seen.get(ACTION) is not None and seen[ACTION].shape[-1] > 7:
            return seen[ACTION]
    raise AssertionError("no packed action")


def test_groot_keeps_our_gripper_direction(recording, groot, tmp_path):
    prepare(groot, recording, tmp_path / "groot", [])
    dataset = open_dataset(tmp_path / "groot")
    before, after = groot_processors(dataset, groot, tmp_path / "base")
    state = torch.stack(list(dataset.hf_dataset[STATE]))[:1]
    action = torch.stack(list(dataset.hf_dataset[ACTION]))[None, :16].clone()
    for ours, model in ((CLOSED, -1.0), (OPEN, 1.0)):
        action[..., GRIPPER] = ours
        target = pack(before, state, action)
        torch.testing.assert_close(target[0, :16, GRIPPER], torch.full((16,), model))
        restored = after(target)
        torch.testing.assert_close(restored[0, :16, :7], action[0], atol=1e-4, rtol=0)


@pytest.mark.parametrize("model", ["pi05", "groot"])
def test_motion_only_at_the_end_of_an_episode_survives(
    model, make_dataset, tokenizer, tmp_path, request
):
    def turn_at_the_end(state, action):
        path = np.append(state[:, 0], action[-1, 0])
        path[-26:] += np.linspace(0, -1.5, 26)  # radians, faster than anything before
        state[:, 0], action[:, 0] = path[:-1], path[1:]

    settings = request.getfixturevalue(model)
    prepare(settings, make_dataset(turn_at_the_end), tmp_path / "copy", [])
    dataset = open_dataset(tmp_path / "copy")
    if model == "groot":
        before, after = groot_processors(dataset, settings, tmp_path / "base")
    else:
        before, after = pi05_processors(tmp_path / "copy", tokenizer)
    end = dataset.meta.episodes[0]["dataset_to_index"]
    states, actions = (torch.stack(list(dataset.hf_dataset[k])) for k in (STATE, ACTION))
    state, action = states[end - 20 : end - 19], actions[end - 20 : end - 4][None]
    if model == "groot":
        target = pack(before, state, action)
    else:
        target = before({STATE: state, ACTION: action, "task": ["pick"]})[ACTION]
        assert target[..., :GRIPPER].abs().max() < 1.5  # the scale fits this motion too
    restored = after(target)[0, :16, :GRIPPER]
    assert (restored - action[0, :, :GRIPPER]).abs().max() < np.radians(3)


@pytest.mark.parametrize("model", ["pi05", "groot"])
def test_the_recording_is_never_changed(recording, tmp_path, request, model):
    before = fingerprint(recording)
    out = tmp_path / "copy"
    prepare(request.getfixturevalue(model), recording, out, [])
    assert fingerprint(recording) == before
    assert read_note(out)["policy"] == model
    assert open_dataset(out).meta.total_frames == open_dataset(recording).meta.total_frames


def test_excluded_episodes_are_left_out(recording, pi05, tmp_path):
    before = fingerprint(recording)
    prepare(pi05, recording, tmp_path / "copy", [1])
    dataset = open_dataset(tmp_path / "copy")
    assert dataset.meta.total_episodes == 3
    assert dataset.meta.total_frames == 70 + 60 + 75
    assert dataset[70]["task"] == "pick"  # episode 2 moved up, with its own instruction
    assert fingerprint(recording) == before


def test_episodes_that_were_left_out_on_the_page_are_not_forgotten(recording, pi05, tmp_path):
    """The recorder's program writes this file. The name is in both programs."""
    from vla_fr5.episodes import leave_out

    source = tmp_path / "cube"
    shutil.copytree(recording, source)
    leave_out(source, [1, 2])
    report = prepare(pi05, source, tmp_path / "all", [1])
    assert any("left out the episodes 2," in w for w in report.warnings)
    report = prepare(pi05, source, tmp_path / "fewer", [1, 2])
    assert not any("left out" in w for w in report.warnings)


def test_a_copy_that_is_used_again_does_not_hide_them_either(recording, pi05, tmp_path):
    """Somebody marks an episode after the first start. The second start used it without a word."""
    from vla_fr5.episodes import leave_out

    source, copy = tmp_path / "cube", tmp_path / "copy"
    shutil.copytree(recording, source)
    assert not prepare(pi05, source, copy, [1]).errors
    assert forgotten_in(copy) == ""
    leave_out(source, [1, 2])
    assert prepare_once(pi05, source, copy, [1]) is None
    assert "left out the episodes 2," in forgotten_in(copy)
    shutil.rmtree(source)  # on the GPU computer there may be only the copy
    assert forgotten_in(copy) == ""


@pytest.mark.parametrize("text", ["", '{"episodes": [1', "[1, 2]", '{"episodes": "12"}'])
def test_ticks_that_cannot_be_read_stop_the_preparation(recording, pi05, tmp_path, text):
    """It looked like "nothing was left out", and the bad episodes went into the training."""
    source = tmp_path / "cube"
    shutil.copytree(recording, source)
    (source / LEFT_OUT).write_text(text)
    with pytest.raises(ValueError, match="cannot be read"):
        prepare(pi05, source, tmp_path / "all", [])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cube"]


def test_only_its_own_unfinished_copy_is_removed(recording, pi05, tmp_path, monkeypatch):
    out, unfinished = tmp_path / "copy", tmp_path / ".copy.unfinished"
    unfinished.mkdir()
    (unfinished / "thesis.docx").write_text("important")
    with pytest.raises(FileExistsError, match="is in the way"):
        prepare(pi05, recording, out, [])
    assert (unfinished / "thesis.docx").read_text() == "important" and not out.exists()
    (elsewhere := tmp_path / "elsewhere").mkdir()
    unfinished.rename(tmp_path / "moved")
    unfinished.symlink_to(elsewhere)
    with pytest.raises(FileExistsError, match="is in the way"):
        prepare(pi05, recording, out, [])
    unfinished.unlink()

    with monkeypatch.context() as patch:  # the power fails in the middle
        patch.setattr("vla_fr5_train.prepare.write_stats", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            prepare(pi05, recording, out, [])
    assert (unfinished / "dataset").is_dir() and not out.exists()
    prepare(pi05, recording, out, [])
    assert out.is_dir() and not unfinished.exists() and (out / NOTE).is_file()


def test_a_damaged_episode_can_be_left_out(make_dataset, pi05, tmp_path):
    """The guide says so, and `validate` names the number."""

    def one_is_copied(state, action):
        if len(state) == 65:
            state[:] = action

    root = make_dataset(one_is_copied)
    assert any("identical" in e for e in prepare(pi05, root, tmp_path / "all", []).errors)
    assert not prepare(pi05, root, tmp_path / "copy", [1]).errors
    assert open_dataset(tmp_path / "copy").meta.total_episodes == 3


def test_existing_folders_and_bad_recordings_are_refused(recording, make_dataset, pi05, tmp_path):
    with pytest.raises(FileExistsError):
        prepare(pi05, recording, tmp_path, [])
    with pytest.raises(ValueError, match="inside"):
        prepare(pi05, recording, recording / "copy", [])
    bad = make_dataset(lambda s, a: s.__setitem__(slice(None), a), lengths=(40, 40))
    assert prepare(pi05, bad, tmp_path / "bad", []).errors
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="was not made by"):
        read_note(recording)


def test_a_joint_that_hardly_moves_keeps_a_sensible_range():
    q01 = np.array([-0.5, 1.0, 0, 0, 0, 0, 0.3])
    q99 = np.array([0.5, 1.0001, 0, 0, 0, 0, 0.9])
    stats = pi05_stats({"q01": q01, "q99": q99, "mean": q01})
    width = stats["q99"] - stats["q01"]
    np.testing.assert_allclose(width[0], 1.0)
    np.testing.assert_allclose(width[1:6], MIN_RANGE_RAD)
    assert (stats["q01"][GRIPPER], stats["q99"][GRIPPER]) == (1.0, 0.0)
