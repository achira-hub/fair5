import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # tests must never depend on the internet

from pathlib import Path

import numpy as np
import pytest
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset
from vla_fr5.config import load_config
from vla_fr5.dataset_fields import VIDEO_CODEC, build_features

from vla_fr5_train.train import load_settings

CONFIGS = Path(__file__).parents[1] / "configs"
FPS = 30


def example_episode(number: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """State and action of a smooth made-up motion. The gripper closes halfway."""
    t = np.arange(length + 1) / FPS
    centre = np.radians([10, -90, 80, -80, -90, 5]) + 0.05 * number
    joints = centre + 0.4 * np.sin(0.9 * t[:, None] + np.arange(6))
    gripper = (np.arange(length + 1) < length // 2).astype(float)
    path = np.column_stack([joints, gripper]).astype(np.float32)
    return path[:-1].copy(), path[1:].copy()  # the arm is one step behind the command


@pytest.fixture(scope="session")
def make_dataset(tmp_path_factory):
    """Writes a small recording with the recorder's own field definitions."""

    def make(edit=lambda state, action: None, lengths=(70, 65, 60, 75), tasks=("pick", "place")):
        size = [
            f"cameras.{c}.{s}" for c in ("overhead", "wrist") for s in ("width=64", "height=48")
        ]
        features = build_features(load_config(overrides=size))
        root = tmp_path_factory.mktemp("recording") / "data"
        dataset = LeRobotDataset.create(
            "local/fr5", FPS, features, root=root, robot_type="fr5",
            rgb_encoder=RGBEncoderConfig(vcodec=VIDEO_CODEC),
        )  # fmt: skip
        for number, length in enumerate(lengths):
            state, action = example_episode(number, length)
            edit(state, action)
            for i in range(length):
                frame = {k: np.zeros(f["shape"], f["dtype"]) for k, f in features.items()
                         if k.startswith("debug.")}  # fmt: skip
                for k in (k for k, f in features.items() if f["dtype"] == "video"):
                    frame[k] = np.full(features[k]["shape"], 30, np.uint8)
                    frame[k][:, : 1 + i % 47] = 200
                frame |= {"observation.state": state[i], "action": action[i]}
                dataset.add_frame({**frame, "task": tasks[number % len(tasks)]})
            dataset.save_episode(parallel_encoding=False)
        dataset.finalize()
        return root

    return make


@pytest.fixture(scope="session")
def recording(make_dataset):
    return make_dataset()


@pytest.fixture
def pi05():
    return load_settings(CONFIGS / "pi05.yaml")


@pytest.fixture
def groot():
    return load_settings(CONFIGS / "groot.yaml")
