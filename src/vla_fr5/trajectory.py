"""Smoothing, and the speed and acceleration limiter.

FAIRINO documents ServoJ's own vel and acc arguments as "not open", so these limits are the only
ones between the operator's hand and the FR5.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


class LowPass:
    """First-order filter that takes the shake out of hand motion. 0 Hz passes values through."""

    def __init__(self, cutoff_hz: float, period_s: float) -> None:
        self._gain = 1.0 if cutoff_hz == 0 else 1.0 - math.exp(-2 * math.pi * cutoff_hz * period_s)
        self._value: Array | None = None

    def reset(self, value: ArrayLike) -> None:
        self._value = np.array(value, float)

    def update(self, value: ArrayLike) -> Array:
        new = np.array(value, float)
        if self._value is not None:
            new = self._value + self._gain * (new - self._value)
        self._value = new
        return new.copy()


class MotionLimiter:
    """Moves a position towards a target without exceeding a speed or an acceleration.

    At every step the speed is also kept low enough to stop exactly at the target. So if every
    target is inside the joint limits, the position stays inside them too, even when braking.

    While braking, all joints slow down in proportion, so that they stop together. Otherwise the
    tool would leave its path, and could even become faster while single joints already stand still.
    """

    def __init__(
        self,
        max_speed: float,
        max_accel: float,
        period_s: float,
        low: ArrayLike = -np.inf,
        high: ArrayLike = np.inf,
    ) -> None:
        """`low` and `high`: where the targets must stay. Braking stays inside them too."""
        self._low, self._high = np.asarray(low, float), np.asarray(high, float)
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.period_s = period_s
        self.position: Array = np.zeros(6)
        self.velocity: Array = np.zeros(6)

    def reset(self, position: ArrayLike) -> None:
        self.position = np.array(position, float)
        self.velocity = np.zeros_like(self.position)

    @property
    def stopped(self) -> bool:
        return not np.any(self.velocity)

    def follow(self, target: ArrayLike, share: float = 1.0) -> Array:
        """One step towards the target. With a `share` below 1, only that part of the speed that
        this step would have had, as far as the acceleration limit allows."""
        error = np.asarray(target, float) - self.position
        wanted = np.sign(error) * np.minimum(self.max_speed, self._stoppable_speed(np.abs(error)))
        if share < 1:
            change = self.max_accel * self.period_s
            wanted = share * (self.velocity + np.clip(wanted - self.velocity, -change, change))
        return self._advance(wanted, self.max_accel)

    def brake(self, decel: float) -> Array:
        """One step of slowing down, with `decel` for the fastest joint. Repeat until `stopped`."""
        self.position, self.velocity = self._braked(self.position, self.velocity, decel)
        return self.position.copy()

    def halt(self) -> None:
        """The arm stands still already, because it got no new position for too long."""
        self.velocity = np.zeros_like(self.velocity)

    def braking_path(self, decel: float) -> Array:
        """Every position that repeated `brake` calls would give, one per row, from here to rest."""
        fastest, step = float(np.max(np.abs(self.velocity))), decel * self.period_s
        speeds = np.arange(fastest - step, 0, -step)
        if not len(speeds):
            return self.position[None, :].copy()
        moved = np.cumsum(speeds)[:, None] * self.period_s * (self.velocity / fastest)
        path = self.position + moved
        if np.all(path[-1] >= self._low) and np.all(path[-1] <= self._high):
            return np.vstack([self.position, path])
        # A joint near its limit has to brake harder than the others. That has no short formula.
        path, position, velocity = [self.position], self.position, self.velocity
        while np.any(velocity):
            position, velocity = self._braked(position, velocity, decel)
            path.append(position)
        return np.array(path)

    def _braked(self, position: Array, velocity: Array, decel: float) -> tuple[Array, Array]:
        fastest = float(np.max(np.abs(velocity)))
        share = max(0.0, 1 - decel * self.period_s / fastest) if fastest else 0.0
        room = np.where(velocity > 0, self._high - position, position - self._low)
        speed = np.minimum(share * np.abs(velocity), self._stoppable_speed(np.maximum(room, 0)))
        velocity = np.sign(velocity) * speed
        return position + velocity * self.period_s, velocity

    def _stoppable_speed(self, distance: Array) -> Array:
        """Largest speed for this step from which braking ends at or before `distance`.

        Exact for discrete steps. The usual sqrt(2 a d) formula is for continuous time and
        overshoots slightly.
        """
        unit = self.max_accel * self.period_s**2
        d = np.minimum(distance / unit, 1e9)  # no limit at all is as good as very far away
        n = np.floor((np.sqrt(1 + 8 * d) - 1) / 2)
        return (d / (n + 1) + n / 2) * self.max_accel * self.period_s

    def _advance(self, wanted: Array, accel: float) -> Array:
        change = accel * self.period_s
        self.velocity = self.velocity + np.clip(wanted - self.velocity, -change, change)
        self.position = self.position + self.velocity * self.period_s
        return self.position.copy()
