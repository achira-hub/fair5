"""The fields of one recorded step, in LeRobot v3 form."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import Config
from .interfaces import Frame

# "gripper" must appear in the name. MolmoAct2 uses that to leave it out of normalisation, and
# pi0.5 uses it to keep the gripper absolute when training on relative actions.
JOINT_NAMES = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]

_AGES = ("leader", "follower", "command")

# The recorder must pass RGBEncoderConfig(vcodec=VIDEO_CODEC) to LeRobotDataset.create. LeRobot's
# own default is AV1, which NVIDIA's GR00T loader does not guarantee to read.
VIDEO_CODEC = "h264"


def build_features(config: Config) -> dict[str, dict[str, Any]]:
    """The `features` argument of LeRobotDataset.create.

    LeRobot treats every field starting with "observation" or "action" as training data, so the
    debug fields must not start with either.
    """
    vector = {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES}
    single = {"dtype": "float32", "shape": (1,), "names": None}
    features: dict[str, dict[str, Any]] = {"observation.state": vector, "action": dict(vector)}
    for name, camera in config.cameras.items():
        features[f"observation.images.{name}"] = {
            "dtype": "video",
            "shape": (camera.height, camera.width, 3),
            "names": ["height", "width", "channels"],
        }
        features[f"debug.{name}_age_s"] = dict(single)
    features["debug.leader_rad"] = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES[:6]}
    # LeRobot's own "timestamp" is only frame number / fps. This is the real time of the step.
    features["debug.time_s"] = {"dtype": "float64", "shape": (1,), "names": None}
    for name in (*_AGES, "gripper"):
        features[f"debug.{name}_age_s"] = dict(single)
    return features


def units(robot: str) -> str:
    """The units of state and action, in one name. The model's server uses the same one, so that a
    model for another robot, or in degrees, is refused."""
    return f"{robot}-radians-gripper-1-open"


def seen_by_model(
    snapshot: np.void, pictures: dict[str, Frame], gripper_state: float
) -> dict[str, np.ndarray]:
    """What a model gets to see. It must be exactly what `build_frame` records."""
    seen = {"observation.state": _joints(snapshot["actual_deg"], gripper_state)}
    return seen | {f"observation.images.{name}": p.image for name, p in pictures.items()}


def _joints(deg: np.ndarray, gripper: float) -> np.ndarray:
    return np.append(np.radians(deg), gripper).astype(np.float32)


def build_frame(
    snapshot: np.void,
    frames: dict[str, Frame],
    gripper_state: float,
    gripper_command: float,
    task: str,
    now: float,
    gripper_age_s: float = 0.0,
) -> dict[str, Any]:
    """The argument of LeRobotDataset.add_frame."""
    if snapshot["dry_run"]:
        raise ValueError("a dry run has no real FR5 motion, so it must not be saved")
    if not snapshot["command_valid"]:
        raise ValueError("no command has been sent to the FR5 yet, so there is no action to save")

    def single(value: float, dtype: type = np.float32) -> np.ndarray:
        return np.array([value], dtype)

    frame: dict[str, Any] = {
        "observation.state": _joints(snapshot["follower_deg"], gripper_state),
        "action": _joints(snapshot["command_deg"], gripper_command),
        "debug.leader_rad": snapshot["leader_rad"].astype(np.float32),
        "debug.time_s": single(now, np.float64),
        "debug.gripper_age_s": single(gripper_age_s),
        "task": task,
    }
    for name in _AGES:
        frame[f"debug.{name}_age_s"] = single(now - snapshot[f"{name}_t"])
    for name, image in frames.items():
        frame[f"observation.images.{name}"] = image.image
        frame[f"debug.{name}_age_s"] = single(now - image.t)
    return frame
