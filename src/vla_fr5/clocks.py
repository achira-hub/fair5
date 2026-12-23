"""Notices that the computer was asleep. The usual clock stands still then, so nothing looks old."""

from __future__ import annotations

import time

# The clock that goes on during sleep has another name on Linux than on a Mac.
_ALWAYS = getattr(time, "CLOCK_BOOTTIME", None) or time.CLOCK_MONOTONIC


class SleepWatch:
    def __init__(self) -> None:
        self._most = self._difference()[1]

    def slept(self) -> float:
        """For how many seconds the computer slept since the last call."""
        least, most = self._difference()
        asleep, self._most = least - self._most, most
        return max(0.0, asleep)

    def _difference(self) -> tuple[float, float]:
        """Between the two clocks. The true value lies between these two, also when the program is
        interrupted between reading them."""
        before = time.monotonic()
        always = time.clock_gettime(_ALWAYS)
        return always - time.monotonic(), always - before
