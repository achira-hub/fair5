"""Targets that the main process gives to the control process, in place of a UR3.

A model answers about 30 times a second, and never exactly on time. The control loop needs a smooth
target 125 times a second. So the control process glides from one target to the next by itself.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .interfaces import Leader, LeaderSample
from .shared import SharedRecord

TARGET = np.dtype([("t", "f8"), ("q_rad", "f8", 6), ("ok", "i8"), ("go", "i8")])


class TargetLeader(Leader):
    """The newest target, reached evenly over `period_s`.

    Its age is that of the target. So if the main process stops sending, the same rule stops the FR5
    as when a UR3 falls silent.
    """

    is_an_arm = False

    def __init__(
        self, record: SharedRecord, period_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._record, self._period_s, self._clock = record, period_s, clock
        self._newest_t = float("-inf")
        self._began = 0.0
        self._start = self._goal = np.full(6, np.nan)
        self._ok, self._go = True, False

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def read(self) -> LeaderSample:
        now = self._clock()
        target = self._record.read()
        if target is not None and target["t"] != self._newest_t:
            here = self._at(now)
            self._goal = target["q_rad"].copy()
            self._start = here if np.isfinite(here).all() else self._goal
            self._newest_t, self._began = float(target["t"]), now
            self._ok, self._go = bool(target["ok"]), bool(target["go"])
        return LeaderSample(self._at(now), self._newest_t, self._ok, wanted=self._go)

    def _at(self, now: float) -> np.ndarray:
        share = min(max((now - self._began) / self._period_s, 0.0), 1.0)
        return self._start + (self._goal - self._start) * share
