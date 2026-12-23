import numpy as np
import pytest
from vla_fr5.dataset_fields import JOINT_NAMES as RECORDER_NAMES

from vla_fr5_train.checks import JOINT_NAMES, check_dataset


def test_names_are_the_ones_the_recorder_writes():
    assert JOINT_NAMES == RECORDER_NAMES


def test_a_good_recording_has_no_errors(recording):
    report = check_dataset(recording)
    assert report.errors == []
    assert report.tasks == {"pick": 2, "place": 2}
    # Only the small number of episodes is worth a warning.
    assert all("NVIDIA advises" in w for w in report.warnings), report.warnings


def degrees(state, action):
    state[:, :6], action[:, :6] = np.degrees(state[:, :6]), np.degrees(action[:, :6])


def gripper_in_percent(state, action):
    state[:, 6] *= 100


def copied(state, action):
    state[:] = action


def copied_joints(state, action):
    """The gripper is measured, and would hide that the angles are not."""
    state[:, :6] = action[:, :6]


def swapped(state, action):
    before = state.copy()
    state[:], action[:] = action, before


def gripper_is_stuck(state, action):
    state[:, 6] = 1


def gripper_is_reversed(state, action):
    state[:, 6] = 1 - state[:, 6]


def missing_value(state, action):
    action[5, 2] = np.nan


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (degrees, "degrees"),
        (gripper_in_percent, "outside 0 to 1"),
        (copied, "identical"),
        (copied_joints, "identical"),
        (swapped, "No robot is so fast"),
        (gripper_is_stuck, "gripper sensor does not follow"),
        (gripper_is_reversed, "gripper sensor does not follow"),
        (missing_value, "missing or infinite"),
    ],
)
def test_wrong_values_are_errors(make_dataset, edit, message):
    report = check_dataset(make_dataset(edit, lengths=(120, 120)))
    assert any(message in e for e in report.errors), report


def test_suspicious_episodes_are_warnings(make_dataset):
    def edit(state, action):
        action[:, 6] = state[:, 6] = 1
        action[70:73, 6] = 0  # flickers
        action[:65, :6] = action[0, :6]  # nothing moves for over two seconds
        state[:, 3] = action[:, 3] = 1.0  # one joint never moves

    text = str(check_dataset(make_dataset(edit, lengths=(100, 100))))
    for expected in ("switches twice", "no motion", "joint 4 moves less"):
        assert expected in text


def test_a_broken_video_is_an_error(make_dataset):
    root = make_dataset(lengths=(40, 40))
    video = next((root / "videos").rglob("*.mp4"))
    video.write_bytes(video.read_bytes()[: video.stat().st_size // 3])
    assert any("cannot be read" in e for e in check_dataset(root).errors)


def test_a_wrong_folder_does_not_search_the_internet(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a LeRobot dataset"):
        check_dataset(tmp_path)


def test_an_episode_that_is_left_out_cannot_stop_the_rest(make_dataset):
    """`validate` says which episode to leave out. The training must then accept the others."""

    def one_is_wrong(state, action):
        if len(state) == 121:
            state[:, 6] = 1

    root = make_dataset(one_is_wrong, lengths=(120, 121, 122))
    assert any("gripper sensor" in e for e in check_dataset(root).errors)
    report = check_dataset(root, exclude=[1])
    assert report.errors == [] and report.episodes == 2 and report.frames == 242
    assert "no episode is left" in check_dataset(root, exclude=[0, 1, 2]).errors


def test_an_object_as_wide_as_the_gripper_is_no_fault(make_dataset):
    def holds(state, action):
        state[:, 6] = np.maximum(state[:, 6], 0.96)

    assert check_dataset(make_dataset(holds, lengths=(240, 240))).errors == []
