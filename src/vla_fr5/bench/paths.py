"""Small movements made by the program itself, in the same form as a recorded episode."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..episodes import GRIPPER, Episode
from ..interfaces import Array

FPS = 50.0
PEAK_SPEED, PEAK_ACCEL = 1.875, 5.774
"""Of a minimum-jerk movement over distance 1 in time 1."""


@dataclass(frozen=True)
class Path:
    episode: Episode
    rests: list[tuple[str, float, float]]
    """Name of the pose, then from and until when it is held, in seconds."""


def travel_s(distance_deg: float, speed_deg_s: float, accel_deg_s2: float) -> float:
    """How long one movement takes that never exceeds this speed and half this acceleration."""
    by_speed = PEAK_SPEED * distance_deg / speed_deg_s
    by_accel = np.sqrt(PEAK_ACCEL * distance_deg / (0.5 * accel_deg_s2))
    return float(max(by_speed, by_accel, 0.2))


def back_and_forth(
    start_deg: Array, away_deg: Array, speed_deg_s: float, accel_deg_s2: float, times: int,
    rest_s: float = 0.6,
) -> Path:  # fmt: skip
    """From the start (A) to `away_deg` from it (B) and back, so many times."""
    start, away = np.asarray(start_deg, float), np.asarray(away_deg, float)
    seconds = travel_s(float(np.abs(away).max()), speed_deg_s, accel_deg_s2)
    u = np.arange(1, round(seconds * FPS) + 1) / round(seconds * FPS)
    ease = 10 * u**3 - 15 * u**4 + 6 * u**5
    rest = round(rest_s * FPS)
    share, rests = [np.zeros(rest)], [("A", 0.0, (rest - 1) / FPS)]
    count = rest
    for _ in range(times):
        for name, part in (("B", ease), ("A", 1 - ease)):
            share += [part, np.full(rest, part[-1])]
            count += len(part) + rest
            rests.append((name, (count - rest) / FPS, (count - 1) / FPS))
    joints = start + np.concatenate(share)[:, None] * away
    return Path(as_episode(joints, FPS), rests)


def swinging(
    start_deg: Array, away_deg: Array, speed_deg_s: float, accel_deg_s2: float, times: int
) -> Path:
    """Like `back_and_forth`, but at an even speed most of the way, with this acceleration."""
    start, away = np.asarray(start_deg, float), np.asarray(away_deg, float)
    distance = float(np.abs(away).max())
    rise = speed_deg_s / accel_deg_s2
    even = distance / speed_deg_s - rise
    if even < 0:
        raise ValueError("this swing is too short for this speed")
    t = np.arange(1, round((2 * rise + even) * FPS) + 1) / FPS
    left = np.maximum(0.0, 2 * rise + even - t)
    gone = np.where(
        t < rise,
        accel_deg_s2 * t**2 / 2,
        np.where(left < rise, distance - accel_deg_s2 * left**2 / 2, speed_deg_s * (t - rise / 2)),
    )
    part = np.clip(gone / distance, 0, 1)
    part[-1] = 1.0
    share = [np.zeros(5)]
    for _ in range(times):
        share += [part, np.ones(5), 1 - part, np.zeros(5)]
    return Path(as_episode(start + np.concatenate(share)[:, None] * away, FPS), [])


def backwards(episode: Episode) -> Episode:
    """The same way back. The gripper must be left as it is."""
    return as_episode(episode.action[::-1, :GRIPPER], episode.fps)


def as_episode(joints_deg: Array, fps: float) -> Episode:
    rows = np.column_stack([joints_deg, np.ones(len(joints_deg))])
    return Episode(0, "a test movement", fps, rows, rows, np.arange(len(rows)) / fps)
