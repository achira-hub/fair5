"""Makes a small drawn dataset for testing the training itself, before real recordings exist.

A drawn arm picks up the red or the blue block, wherever it lies. The model can only get it right by
using the pictures and the instruction. It teaches nothing useful for the real robot.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset

from .checks import ACTION, JOINT_NAMES, STATE

FPS = 30
WIDTH, HEIGHT = 640, 480
COLOURS = {"red": (200, 50, 40), "blue": (40, 80, 200)}
_HOME = np.array([320.0, 60.0])  # where the tool rests, in picture coordinates
_LAG = 2  # the measured arm follows the command two steps later


def joints(tool: np.ndarray, lowered: np.ndarray) -> np.ndarray:
    """Made-up but smooth joint angles in radians, unique for every tool position."""
    x, y = (tool[:, 0] - WIDTH / 2) / WIDTH, (tool[:, 1] - HEIGHT / 2) / HEIGHT
    shoulder, elbow = -1.6 + 0.8 * y + 0.2 * lowered, 1.5 - 0.6 * y + 0.2 * lowered
    return np.column_stack(
        [1.2 * x, shoulder, elbow, -1.57 - shoulder - elbow, np.full_like(x, -1.57), 1.2 * x]
    )


def motion(block: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tool position, how far it is lowered (0 to 1) and gripper opening, for every step."""
    phase = np.linspace(0, 5, steps)  # reach, lower, close, lift, return

    def ease(start: float) -> np.ndarray:
        s = np.clip(phase - start, 0, 1)
        return s * s * (3 - 2 * s)

    reach = (ease(0) - ease(4))[:, None]
    return _HOME + reach * (block - _HOME), ease(1) - ease(3), (phase < 2.5).astype(float)


def draw(table: np.ndarray, blocks: dict, tool: np.ndarray, opening: float, held: str | None):
    """The overhead picture, and the wrist picture: the area around the tool, enlarged."""
    image = table.copy()
    for name, centre in blocks.items():
        x, y = (tool if name == held else centre).astype(int)
        cv2.rectangle(image, (x - 22, y - 22), (x + 22, y + 22), COLOURS[name], -1)
    gap = int(12 + 20 * opening)
    x, y = tool.astype(int)
    for side in (-1, 1):
        cv2.rectangle(
            image, (x + side * gap - 5, y - 26), (x + side * gap + 5, y + 26), (240,) * 3, -1
        )
    padded = cv2.copyMakeBorder(image, 120, 120, 160, 160, cv2.BORDER_REPLICATE)
    return image, cv2.resize(padded[y : y + 240, x : x + 320], (WIDTH, HEIGHT))


def make_practice_dataset(out: Path, episodes: int = 12, seconds: float = 8) -> None:
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a new folder")
    random = np.random.default_rng(0)
    vector = {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES}
    video = {
        "dtype": "video",
        "shape": (HEIGHT, WIDTH, 3),
        "names": ["height", "width", "channels"],
    }
    dataset = LeRobotDataset.create(
        "local/practice",
        FPS,
        {
            STATE: vector,
            ACTION: dict(vector),
            "observation.images.overhead": video,
            "observation.images.wrist": dict(video),
        },
        root=out,
        robot_type="practice",
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
        image_writer_threads=4,
    )
    # A grainy table, so that reading the video costs about as much as with a real camera.
    grain = random.normal(110, 12, (HEIGHT, WIDTH, 1)) + random.normal(0, 4, (HEIGHT, WIDTH, 3))
    table = np.clip(grain, 0, 255).astype(np.uint8)
    steps = round(seconds * FPS)
    for number in range(episodes):
        target = list(COLOURS)[number % 2]
        left, right = random.uniform([90, 180], [270, 400]), random.uniform([370, 180], [550, 400])
        names = random.permutation(list(COLOURS))
        blocks = {names[0]: left, names[1]: right}
        tool, lowered, opening = motion(blocks[target], steps)
        action = np.column_stack([joints(tool, lowered), opening]).astype(np.float32)
        behind = np.maximum(np.arange(steps) - _LAG, 0)
        for i, seen in enumerate(behind):
            held = target if opening[seen] < 0.5 else None
            overhead, wrist = draw(table, blocks, tool[seen], opening[seen], held)
            dataset.add_frame(
                {
                    STATE: action[seen],
                    ACTION: action[i],
                    "observation.images.overhead": overhead,
                    "observation.images.wrist": wrist,
                    "task": f"pick up the {target} block",
                }
            )
        dataset.save_episode(parallel_encoding=False)
    dataset.finalize()
