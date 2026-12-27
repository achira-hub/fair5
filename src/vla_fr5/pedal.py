"""The only way in which this program asks a pedal or a button. It does not trust the driver."""

from __future__ import annotations

import time

import numpy as np

from .interfaces import Button, ButtonSample, DriverError


def read_pedal(button: Button, name: str = "pedal") -> ButtonSample:
    """The state of the pedal. Raises DriverError for every kind of failure.

    A time in the future would make a silent pedal look pressed for as long as the time lies ahead.
    That happens to a driver that uses `time.time()`.
    """
    try:
        sample = button.read()
        pressed, t = sample.pressed, float(sample.t)
    except DriverError:
        raise
    except Exception as e:
        raise DriverError(f"the {name} does not answer: {type(e).__name__}: {e}") from e
    if not isinstance(pressed, (bool, np.bool_)):  # "0", -1 and NaN would all count as pressed
        raise DriverError(
            f"the driver of the {name} gives {pressed!r}, and not True or False. So nobody knows "
            "whether it is pressed"
        )
    if not t <= time.monotonic():
        raise DriverError(
            f"the driver of the {name} gives a time that is no number or lies in the future. "
            "It has to come from time.monotonic()"
        )
    return ButtonSample(bool(pressed), t)
