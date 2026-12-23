"""UR3 joint angles to FR5 joint angles, and the FR5 joint limits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import LimitsConfig, MappingConfig

Array = NDArray[np.float64]


@dataclass(frozen=True)
class JointMapping:
    """fr5_deg = sign * degrees(ur3_rad) + offset_deg.

    Angles are never wrapped. A UR3 joint at 350 degrees maps to 350, not to -10, because the FR5
    would have to turn almost a full circle to follow a wrapped angle.
    """

    sign: Array
    offset_deg: Array

    @classmethod
    def from_config(cls, config: MappingConfig) -> JointMapping:
        return cls(np.array(config.sign, float), np.array(config.offset_deg, float))

    def to_follower_deg(self, leader_rad: ArrayLike) -> Array:
        return self.sign * np.degrees(np.asarray(leader_rad, float)) + self.offset_deg


@dataclass(frozen=True)
class JointLimits:
    """Allowed FR5 range in degrees, with the safety margin already taken off."""

    low: Array
    high: Array

    @classmethod
    def from_config(cls, config: LimitsConfig) -> JointLimits:
        return cls(
            np.array(config.low_deg) + config.margin_deg,
            np.array(config.high_deg) - config.margin_deg,
        )

    def tightened(self, low: ArrayLike, high: ArrayLike, margin_deg: float) -> JointLimits:
        """Use whichever is stricter: these limits, or the ones read from the controller."""
        new = JointLimits(
            np.maximum(self.low, np.asarray(low, float) + margin_deg),
            np.minimum(self.high, np.asarray(high, float) - margin_deg),
        )
        if np.any(new.low >= new.high):
            raise ValueError("the config and controller joint limits leave no usable range")
        return new

    def outside(self, q_deg: ArrayLike) -> NDArray[np.bool_]:
        """True for each joint that is outside. A value that is not a number counts as outside."""
        q = np.asarray(q_deg, float)
        return ~((q >= self.low) & (q <= self.high))

    def clamp(self, q_deg: ArrayLike) -> Array:
        return np.clip(np.asarray(q_deg, float), self.low, self.high)
