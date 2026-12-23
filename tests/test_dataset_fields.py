"""Field names, types and shapes, checked with LeRobot's own validator."""

import numpy as np
import pytest

from vla_fr5.config import load_config
from vla_fr5.dataset_fields import JOINT_NAMES, VIDEO_CODEC, build_features, build_frame
from vla_fr5.interfaces import Frame
from vla_fr5.loop import SNAPSHOT

feature_utils = pytest.importorskip("lerobot.datasets.feature_utils")


@pytest.fixture
def snapshot():
    s = np.zeros((), SNAPSHOT)
    s["command_valid"] = 1
    s["follower_deg"], s["command_deg"] = [90, 0, 0, 0, 0, 0], [91, 0, 0, 0, 0, 0]
    s["leader_rad"] = 0.5
    s["leader_t"], s["follower_t"], s["command_t"] = 9.99, 9.98, 9.97
    return s[()]


@pytest.fixture
def images(config):
    return {
        name: Frame(np.zeros((c.height, c.width, 3), np.uint8), 9.95, 1)
        for name, c in config.cameras.items()
    }


def test_lerobot_accepts_the_frame(config, snapshot, images):
    frame = build_frame(snapshot, images, 0.4, 0.0, "pick it up", now=10.0)
    feature_utils.validate_frame(frame, build_features(config))


def test_values_are_radians_with_the_gripper_last(snapshot, images):
    frame = build_frame(snapshot, images, 0.4, 0.0, "pick it up", now=10.0)
    state, action = frame["observation.state"], frame["action"]
    assert state.shape == action.shape == (7,)
    assert state.dtype == action.dtype == np.float32
    np.testing.assert_allclose(state[[0, 6]], [np.pi / 2, 0.4], rtol=1e-6)
    np.testing.assert_allclose(action[[0, 6]], [np.radians(91), 0.0], rtol=1e-6)
    assert frame["task"] == "pick it up"
    assert frame["debug.leader_age_s"][0] == pytest.approx(0.01)
    assert frame["debug.wrist_age_s"][0] == pytest.approx(0.05)


@pytest.mark.parametrize("opening", [0.0, 0.37, 1.0])
def test_any_gripper_opening_is_stored_as_it_is(config, snapshot, images, opening):
    frame = build_frame(snapshot, images, opening, opening, "pick it up", now=10.0)
    feature_utils.validate_frame(frame, build_features(config))
    assert frame["observation.state"][6] == frame["action"][6] == np.float32(opening)


def test_debug_fields_stay_out_of_training(config):
    training = {n for n in build_features(config) if n.startswith(("observation", "action"))}
    assert training == {
        "observation.state",
        "action",
        "observation.images.overhead",
        "observation.images.wrist",
    }
    assert "gripper" in JOINT_NAMES[-1]


def test_fields_follow_the_cameras_in_the_config():
    config = load_config(overrides=["cameras.wrist.width=320", "cameras.wrist.height=240"])
    assert build_features(config)["observation.images.wrist"]["shape"] == (240, 320, 3)


@pytest.mark.parametrize(("field", "value"), [("dry_run", 1), ("command_valid", 0)])
def test_steps_without_a_real_action_are_refused(snapshot, images, field, value):
    changed = snapshot.copy()
    changed[field] = value
    with pytest.raises(ValueError, match=r"must not be saved|no action"):
        build_frame(changed, images, 1.0, 1.0, "pick it up", now=10.0)


def test_video_is_saved_in_a_format_every_training_tool_reads(config, snapshot, images, tmp_path):
    import av
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset.create(
        "local/test",
        30,
        build_features(config),
        root=tmp_path / "data",
        robot_type="fr5",
        rgb_encoder=RGBEncoderConfig(vcodec=VIDEO_CODEC),
    )
    for _ in range(3):
        dataset.add_frame(build_frame(snapshot, images, 1.0, 1.0, "pick it up", now=10.0))
    dataset.save_episode(parallel_encoding=False)
    dataset.finalize()

    videos = list((tmp_path / "data" / "videos").rglob("*.mp4"))
    assert len(videos) == 2
    for path in videos:
        with av.open(path) as video:
            assert video.streams.video[0].codec_context.name == "h264"
