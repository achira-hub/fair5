"""The only way in which this program asks a pedal. It does not trust the pedal's driver."""

from __future__ import annotations

import time

from .interfaces import Button, ButtonSample, DriverError


def read_pedal(button: Button) -> ButtonSample:
    """The state of the pedal. Raises DriverError for every kind of failure.

    A time in the future would make a silent pedal look pressed for as long as the time lies ahead.
    That happens to a driver that uses `time.time()`.
    """
    try:
        sample = button.read()
    except DriverError:
        raise
    except Exception as e:
        raise DriverError(f"the pedal does not answer: {type(e).__name__}: {e}") from e
    if not sample.t <= time.monotonic():
        raise DriverError(
            "the driver of the pedal gives a time that is no number or lies in the future. "
            "It has to come from time.monotonic()"
        )
    return sample
