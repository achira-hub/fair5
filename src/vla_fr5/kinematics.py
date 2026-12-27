"""FR5 forward kinematics and the optional workspace limits.

Calculated here because the SDK's GetForwardKin is a network call, too slow and too uncertain to
depend on inside the control loop. The result matches the joint/pose pairs in FAIRINO's own
examples to within 0.03 mm, and with the controllers of both generations (tests/controllers).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import WorkspaceConfig

Array = NDArray[np.float64]

# FR5 link lengths in mm. V6.0 is in FAIRINO's manual. V5.0 was calculated from its controller's own
# answers (firmware 3.7.8); it differs only here. Not valid for the FR5-C or FR5-WML.
D4_MM = {"V5.0": 130.0, "V6.0": 102.0}
DEFAULT_GENERATION = "V6.0"
SAME_MM = 3.0  # a calibrated arm may differ a little from the table; the generations differ by 28

_A = (0.0, -425.0, -395.0, 0.0, 0.0, 0.0)
_COS_ALPHA = (0.0, 1.0, 1.0, 0.0, 0.0, 1.0)
_SIN_ALPHA = (1.0, 0.0, 0.0, 1.0, -1.0, 0.0)


def flange_pose(q_deg: ArrayLike, generation: str = DEFAULT_GENERATION) -> Array:
    """4x4 pose of the FR5 flange in the base frame. Positions in mm."""
    q = np.radians(np.asarray(q_deg, float))
    lengths = (152.0, 0.0, 0.0, D4_MM[generation], 102.0, 100.0)
    pose = np.eye(4)
    for c, s, a, d, ca, sa in zip(
        np.cos(q), np.sin(q), _A, lengths, _COS_ALPHA, _SIN_ALPHA, strict=True
    ):
        pose = pose @ np.array(
            [
                [c, -s * ca, s * sa, a * c],
                [s, c * ca, -c * sa, a * s],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    return pose


def flange_poses(q_deg: ArrayLike, generation: str = DEFAULT_GENERATION) -> Array:
    """`flange_pose` for many poses at once, one per row. Much faster than one after the other."""
    q = np.radians(np.asarray(q_deg, float))
    lengths = (152.0, 0.0, 0.0, D4_MM[generation], 102.0, 100.0)
    step = np.zeros((len(q), 6, 4, 4))
    c, s = np.cos(q), np.sin(q)
    ca, sa, a = np.array(_COS_ALPHA), np.array(_SIN_ALPHA), np.array(_A)
    step[:, :, 0, 0], step[:, :, 0, 1], step[:, :, 0, 2] = c, -s * ca, s * sa
    step[:, :, 1, 0], step[:, :, 1, 1], step[:, :, 1, 2] = s, c * ca, -c * sa
    step[:, :, 0, 3], step[:, :, 1, 3] = a * c, a * s
    step[:, :, 2, 1], step[:, :, 2, 2], step[:, :, 2, 3] = sa, ca, np.array(lengths)
    step[:, :, 3, 3] = 1.0
    pose = step[:, 0]
    for joint in range(1, 6):
        pose = pose @ step[:, joint]
    return pose


def skeleton_mm(q_deg: ArrayLike, generation: str = DEFAULT_GENERATION) -> Array:
    """Points along the arm, from the base to the flange, for drawing it."""
    q = np.radians(np.asarray(q_deg, float))
    lengths = (152.0, 0.0, 0.0, D4_MM[generation], 102.0, 100.0)
    pose = np.eye(4)
    points: list[Array] = [np.zeros(3)]
    for c, s, a, d, ca, sa in zip(
        np.cos(q), np.sin(q), _A, lengths, _COS_ALPHA, _SIN_ALPHA, strict=True
    ):
        points.append(pose[:3, 3] + d * pose[:3, 2])
        pose = pose @ np.array(
            [
                [c, -s * ca, s * sa, a * c],
                [s, c * ca, -c * sa, a * s],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        points.append(pose[:3, 3].copy())
    return np.array(points)


def identify(ask: Callable[[Array], Array | None]) -> str:
    """Which generation of FR5 this is, from what its controller says about a few poses."""
    poses = np.random.default_rng(0).uniform(-150, 80, (8, 6))
    answers = []
    for q in poses:
        answer = ask(q)
        if answer is None:
            return DEFAULT_GENERATION  # a mock
        answers.append(answer)
    errors = {
        name: max(
            np.max(np.abs(flange_pose(q, name)[:3, 3] - answer))
            for q, answer in zip(poses, answers, strict=True)
        )
        for name in D4_MM
    }
    best = min(errors, key=lambda name: errors[name])
    if not errors[best] <= SAME_MM:
        raise ValueError(
            f"the FR5's own kinematics differ from every known FR5 by {errors[best]:.0f} mm. "
            "Select tool 0 and workpiece 0 on its pendant. If they are selected, this is another "
            "model, and the workspace check cannot be trusted."
        )
    return best


@dataclass(frozen=True)
class Workspace:
    """A box for the tool point. It does not check the elbow, the forearm or the gripper body."""

    tool_offset_mm: Array
    low_mm: Array
    high_mm: Array
    generation: str = DEFAULT_GENERATION

    @classmethod
    def from_config(
        cls, config: WorkspaceConfig, generation: str = DEFAULT_GENERATION
    ) -> Workspace | None:
        if not config.enabled:
            return None
        low = np.array(config.min_mm)
        if config.min_tool_height_mm is not None:
            low[2] = max(low[2], config.min_tool_height_mm)
        return cls(np.array(config.tool_offset_mm), low, np.array(config.max_mm), generation)

    def smaller(self, by_mm: float, but_with: Array) -> Workspace:
        """The box without its outermost layer, but never without the point `but_with`."""
        return replace(
            self,
            low_mm=np.minimum(self.low_mm + by_mm, but_with),
            high_mm=np.maximum(self.high_mm - by_mm, but_with),
        )

    def larger(self, by_mm: float) -> Workspace:
        return replace(self, low_mm=self.low_mm - by_mm, high_mm=self.high_mm + by_mm)

    def tool_point(self, q_deg: ArrayLike) -> Array:
        pose = flange_pose(q_deg, self.generation)
        return pose[:3, :3] @ self.tool_offset_mm + pose[:3, 3]

    def tool_points(self, q_deg: ArrayLike) -> Array:
        """For many poses, one per row."""
        poses = flange_poses(q_deg, self.generation)
        return poses[:, :3, :3] @ self.tool_offset_mm + poses[:, :3, 3]

    def contains(self, q_deg: ArrayLike) -> bool:
        return self.holds(self.tool_point(q_deg))

    def holds(self, points_mm: Array) -> bool:
        """Whether a tool point, or every one of many, is inside the box."""
        return bool(np.all(points_mm >= self.low_mm) and np.all(points_mm <= self.high_mm))
