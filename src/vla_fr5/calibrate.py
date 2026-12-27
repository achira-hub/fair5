"""`vla-fr5 calibrate`: finds sign and offset by comparing both arms in two poses. Only reads.

You bring both arms into the same pose by hand, twice. The direction in which each joint moved
between the poses gives its sign, and the remaining difference gives its offset.
"""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from . import drivers
from .config import Config
from .interfaces import Array, DriverError, Follower, Leader

ASKED_MOVE_DEG, MIN_MOVE_DEG = 30.0, 15.0
"""A smaller movement between the poses could be a mistake of the eye."""
SAME_MOVE_DEG = 10.0
"""Both arms must have moved equally far, within this."""
ROUND_TO_DEG, ROUND_WITHIN_DEG = 90.0, 10.0
STILL_DEG = 0.3
READ_FOR_S = 0.5

INSTRUCTIONS = """\
This compares the arms in two poses. The program only reads: you move both arms yourself.
  UR3: hold the freedrive button on the back of its pendant.
  FR5: use its drag button or its pendant, at low speed.
Bring both arms into the same pose, as it looks from behind each base. By eye is enough."""


class CalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Calibration:
    sign: tuple[int, ...]
    offset_deg: tuple[float, ...]
    leftover_deg: Array
    """How far apart the arms were after correction, at worst, per joint: your eye's accuracy."""


def compare(ur3_deg: Array, fr5_deg: Array, exact: bool = False) -> Calibration:
    """Sign and offset from two poses. Both arguments have one row per pose."""
    ur3_move, fr5_move = np.diff(ur3_deg, axis=0)[0], np.diff(fr5_deg, axis=0)[0]
    problems = []
    for i, (a, b) in enumerate(zip(ur3_move, fr5_move, strict=True), 1):
        if min(abs(a), abs(b)) < MIN_MOVE_DEG:
            problems.append(
                f"J{i} moved too little: UR3 {a:+.1f}, FR5 {b:+.1f}. Move it about "
                f"{ASKED_MOVE_DEG:g} degrees on both arms."
            )
        elif abs(abs(a) - abs(b)) > SAME_MOVE_DEG:
            problems.append(f"J{i} did not move equally far: UR3 {a:+.1f}, FR5 {b:+.1f}.")
    if problems:
        raise CalibrationError("\n".join(problems))

    sign = np.where(ur3_move * fr5_move > 0, 1, -1)
    differences = fr5_deg - sign * ur3_deg
    offset = differences.mean(axis=0)
    rounded = np.round(offset / ROUND_TO_DEG) * ROUND_TO_DEG
    if exact:
        # A turned base changes only joint 1. In every other joint, the rest is a mistake of the
        # eye, and must not be saved as if it were real.
        rounded[0] = offset[0]
    for i in np.flatnonzero(np.abs(offset - rounded) > ROUND_WITHIN_DEG):
        problems.append(
            f"J{i + 1} has an offset of {offset[i]:.1f} degrees, which is not close to a multiple "
            f"of {ROUND_TO_DEG:g}. Compare the poses again."
            + (
                " If the bases are mounted at different angles, tick that on the page, or use "
                "--exact."
                if i == 0
                else ""
            )
        )
    offset = rounded
    for i in np.flatnonzero(np.abs(offset) > 270):
        problems.append(
            f"J{i + 1} of the UR3 is a full turn away. Turn it back by one turn and start again."
        )
    if problems:
        raise CalibrationError("\n".join(problems))
    leftover = np.abs(differences - offset).max(axis=0)
    # Adding 0.0 turns -0.0 into 0.0.
    offsets = tuple(float(x) + 0.0 for x in offset.round(2))
    return Calibration(tuple(int(s) for s in sign), offsets, leftover)


def unusual(found: Calibration) -> str:
    """Joints that are not simply the same on both arms. Mostly this is a mistake of the eye."""
    texts = []
    for i, (sign, offset) in enumerate(zip(found.sign, found.offset_deg, strict=True), 1):
        what = ["turns the OTHER WAY round"] if sign < 0 else []
        what += [f"is {offset:+g} degrees away"] if offset else []
        if what:
            texts.append(f"J{i} of the FR5 {' and '.join(what)}.")
    return " ".join(texts)


def read_still(leader: Leader, follower: Follower, config: Config) -> tuple[Array, Array]:
    """The mean of both arms' joints over half a second, in degrees."""
    ur3, fr5 = [], []
    end = time.monotonic() + READ_FOR_S
    while time.monotonic() < end:
        a, b = leader.read(), follower.read()
        now = time.monotonic()
        if now - a.t > config.safety.leader_max_age_s or not a.ok:
            raise DriverError("the UR3 sends no new data, or is not running")
        if now - b.t > config.safety.follower_max_age_s:
            raise DriverError("the FR5 sends no new data")
        ur3.append(np.degrees(a.q_rad))
        fr5.append(b.q_deg)
        time.sleep(0.004)
    for name, rows in (("UR3", ur3), ("FR5", fr5)):
        if np.ptp(rows, axis=0).max() > STILL_DEG:
            raise CalibrationError(f"The {name} was still moving. Hold it still and try again.")
    return np.mean(ur3, axis=0), np.mean(fr5, axis=0)


def run_calibrate(
    config: Config,
    file: Path,
    exact: bool = False,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> bool:
    """True if a calibration was saved."""
    with ExitStack() as stack:
        leader = drivers.make_leader(config)
        follower = drivers.make_follower(config, enable_motion=False)
        for device in (leader, follower):
            stack.callback(device.close)
            device.connect()
        show(INSTRUCTIONS)
        poses = []
        for text in (
            "\nPose 1: any comfortable pose. Press Enter when both arms are still. ",
            f"\nPose 2: turn every joint by about {ASKED_MOVE_DEG:g} degrees, the same way on both "
            "arms. Press Enter when both are still. ",
        ):
            while True:
                ask(text)
                try:
                    poses.append(read_still(leader, follower, config))
                    break
                except CalibrationError as e:
                    show(str(e))
        ur3, fr5 = (np.array(x) for x in zip(*poses, strict=True))
        result = compare(ur3, fr5, exact)

    show("\nJoint  sign   offset   arms differed by at most")
    for i in range(6):
        show(
            f"J{i + 1}      {result.sign[i]:+d}  {result.offset_deg[i]:7.2f}   "
            f"{result.leftover_deg[i]:.1f} degrees"
        )
    if odd := unusual(result):
        # A wrong sign here makes this joint of the FR5 run away from the hand.
        show(f"\nTHIS IS UNUSUAL: {odd}")
        show("Turn each of these joints on both arms, and watch from behind each base.")
        if ask('Type "checked" if it is really so: ').strip().lower() != "checked":
            show("Not saved.")
            return False
    if ask(f"\nSave this to {file}? [y/N] ").strip().lower() not in ("y", "yes"):
        show("Not saved.")
        return False
    save(result, file)
    show("Saved. It is used from now on. The real FR5 also needs the test Calibration on the page,")
    show("which checks it with a third pose.")
    return True


def save(result: Calibration, file: Path) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    mapping = {
        "sign": list(result.sign),
        "offset_deg": list(result.offset_deg),
        "calibrated": now,
    }
    text = "# Written by `vla-fr5 calibrate`. Loaded automatically after default.yaml.\n"
    text += yaml.safe_dump({"mapping": mapping}, sort_keys=False, default_flow_style=None)
    # Written beside the old file and then swapped, so a crash cannot leave half a file.
    new = file.with_suffix(".new")
    new.write_text(text, encoding="utf-8")
    new.chmod(0o644)  # others may read it, but not change it
    new.replace(file)
