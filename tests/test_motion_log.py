"""The motion report of `teleop`, on made-up readings with known answers."""

import re

import numpy as np

from vla_fr5.config import load_config
from vla_fr5.controller import State
from vla_fr5.loop import SNAPSHOT
from vla_fr5.motion_log import MotionLog

DT = 0.008


def rows(command, first_cycle=0, lag_s=0.04, stray=None, **values):
    """Snapshots of an FR5 that is `lag_s` behind `command(t)`, a function that gives six joints."""
    out = np.zeros(500, SNAPSHOT)
    for k, row in enumerate(out):
        t = 100 + (first_cycle + k) * DT
        row["t"] = row["command_t"] = row["follower_t"] = t
        row["cycle"], row["state"], row["servo_on"] = first_cycle + k, State.FOLLOWING, 1
        row["command_deg"] = command(k * DT)
        row["follower_deg"] = command(k * DT - lag_s) + (0 if stray is None else stray(k * DT))
        for name, value in values.items():
            row[name] = value
    return out


def report(*parts, joints="[6]"):
    log = MotionLog(load_config(None, [f"motion.joints={joints}"]))
    for part in parts:
        for row in part:
            log.add(row)
            log.add(row)  # the program looks more often than the control loop runs
    return log.report()


def swing(size, base=0.0):
    return lambda t: np.array([base] * 5 + [size * np.sin(2 * np.pi * t / 4)])


def numbers(text, pattern):
    found = re.search(pattern, text)
    assert found, text
    return [float(x) for x in found.groups()]


def test_the_numbers_are_right():
    text = report(rows(swing(5), missed=0, queue_len=1))
    moved, fastest, error = numbers(text, r"J6\s+([\d.]+) deg\s+([\d.]+) deg/s\s+([\d.]+) deg")
    assert abs(moved - 10) < 0.1
    assert abs(fastest - 5 * 2 * np.pi / 4) < 0.1
    assert abs(error - 5 * 2 * np.pi / 4 * 0.04) < 0.02
    assert numbers(text, r"after (\d+) ms") == [40]
    assert "waiting in the FR5: at most 1" in text
    assert "J5" not in text


def test_a_joint_that_should_have_held_still_is_reported():
    text = report(rows(swing(5), stray=lambda t: np.array([0, 0, 0.5 * (t > 2), 0, 0, 0])))
    assert "The other joints moved by at most 0.50 deg" in text


def test_moving_the_fr5_with_its_pendant_between_presses_is_not_counted():
    text = report(rows(swing(5)), rows(swing(5, base=30), first_cycle=2000))
    assert "The other joints moved by at most 0.00 deg" in text
    moved, fastest = numbers(text, r"J6\s+([\d.]+) deg\s+([\d.]+) deg/s")
    assert moved < 10.1 and fastest < 8
    assert numbers(text, r"after (\d+) ms") == [40]


def test_no_motion_and_too_little_motion_are_said_plainly():
    assert report() == "The FR5 was never in motion."
    assert report(rows(swing(5), servo_on=0)) == "The FR5 was never in motion."
    assert "Too little motion" in report(rows(swing(0.01)))
    assert "The other joints" not in report(rows(swing(5)), joints="[1,2,3,4,5,6]")
