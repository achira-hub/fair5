"""`vla-fr5 check`: tests every connection and measures how well it works. Nothing moves.

The FR5 is opened as in a dry run, so no motion call can reach it. Freedrive is not touched, because
switching it on ends any program that runs on the UR3.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np

from . import drivers
from .camera import read_picture
from .config import Config
from .dry_run import DryRunGripper
from .interfaces import (
    Array,
    Axis,
    Button,
    Camera,
    Device,
    DriverError,
    Follower,
    FollowerSample,
    Leader,
    LeaderSample,
)
from .kinematics import identify
from .mapping import JointLimits, JointMapping
from .pedal import read_pedal
from .ur3 import NOT_RUNNING

OK, WARNING, FAILED = " ok ", "warn", "FAIL"
CAMERA_TEST_S = 2.0
CALLS = 100
NORMAL_HZ, SLOW_HZ = 125, 90
"""Both arms send 125 readings a second. The FR5's SDK has a setting for its rate."""


@dataclass
class Report:
    show: Callable[[str], None] = print
    failed: bool = False

    def add(self, name: str, status: str, text: str) -> None:
        self.failed |= status == FAILED
        self.show(f"[{status}] {name}: {text}")


@dataclass
class Watched:
    """What one arm sent during the measurement."""

    last: LeaderSample | FollowerSample | None = None
    times: list[float] = field(default_factory=list)
    problem: str = ""

    def update(self, read: Callable[[], LeaderSample | FollowerSample]) -> None:
        if self.problem:
            return
        try:
            sample = read()
        except DriverError as e:
            self.problem = str(e)
            return
        if self.last is None or sample.t != self.last.t:
            self.times.append(sample.t)
        self.last = sample

    def rate(self, max_age_s: float, ended: float, fps: int) -> tuple[str, str]:
        """Status and text. The end of the measurement counts too, or a line that died is missed."""
        if self.problem:
            return FAILED, self.problem
        times = [t for t in self.times if np.isfinite(t)]
        if len(times) < 2:
            return FAILED, "it is connected but sends no new data"
        gap = np.diff([*times, ended]).max()
        rate = (len(times) - 1) / (times[-1] - times[0])
        text = (
            f"{rate:.0f} readings/s, "
            f"longest gap {gap * 1000:.0f} ms (limit {max_age_s * 1000:g} ms)"
        )
        if gap > max_age_s:
            return FAILED, text
        if rate < fps:
            return FAILED, f"{text}. Recording {fps} steps/s would repeat old positions"
        if rate < SLOW_HZ:
            return WARNING, f"{text}. It should be about {NORMAL_HZ}"
        return OK, text


def run_check(
    config: Config,
    seconds: float = 5.0,
    show: Callable[[str], None] = print,
    report: Report | None = None,
) -> bool:
    """True if nothing failed."""
    report = report or Report(show)
    with ExitStack() as stack:

        def connect[T: Device](name: str, make: Callable[[], T]) -> T | None:
            try:
                device = make()
                stack.callback(device.close)
                device.connect()
            except DriverError as e:
                report.add(name, FAILED, str(e))
                return None
            try:
                report.add(name, OK, device.details() or "connected")
            except DriverError as e:
                report.add(name, WARNING, f"connected, but {e}")
            return device

        c, inputs = config, config.inputs
        leader = connect(_named("UR3", c.leader), lambda: drivers.make_leader(c))
        follower = connect(_named("FR5", c.follower), lambda: drivers.make_follower(c, False))
        hold = connect(_named("hold-to-run", inputs.hold), lambda: drivers.make_hold_button(c))
        squeeze = connect(
            _named("gripper input", inputs.gripper), lambda: drivers.make_gripper_input(c)
        )
        gripper = connect(_named("gripper", c.gripper), lambda: drivers.make_gripper(c, False))

        show(f"\nMeasuring for {seconds:g} s. Use the hold-to-run and gripper inputs once now.")
        ur3, fr5 = Watched(), Watched()
        watched = {"hold-to-run": (hold, set()), "gripper input": (squeeze, set())}
        end = time.monotonic() + seconds
        while (now := time.monotonic()) < end:
            if leader:
                ur3.update(leader.read)
            if follower:
                fr5.update(follower.read)
            for name, (source, seen) in watched.items():
                _watch_input(report, name, source, seen)
            time.sleep(0.001)

        safety = config.safety
        if leader:
            report.add("UR3 data", *ur3.rate(safety.leader_max_age_s, now, c.dataset.fps))
        if follower:
            report.add("FR5 data", *fr5.rate(safety.follower_max_age_s, now, c.dataset.fps))
        for name, (source, seen) in watched.items():
            if source and None not in seen:
                _input_range(report, name, source, seen)
        if gripper:
            try:
                opening = gripper.measured() if isinstance(gripper, DryRunGripper) else None
                known = opening is not None
                text = f"{opening:.2f} (0 closed, 1 open)" if known else "no position sensor"
                report.add("gripper position", OK, text)
            except DriverError as e:
                report.add("gripper position", FAILED, str(e))

        limits = JointLimits.from_config(config.limits)
        if isinstance(ur3.last, LeaderSample):
            _leader_state(report, ur3.last)
        if leader and not drivers.is_mock(config.leader.driver):
            _leader_weight(report, leader, config)
        if follower and isinstance(fr5.last, FollowerSample):
            _follower_state(report, fr5.last)
            limits = _fr5_details(report, follower, config, limits)
        for name, camera in _cameras(config):
            if camera := connect(_named(f"camera {name}", config.cameras[name]), camera):
                _camera(report, name, camera, config)
        if isinstance(ur3.last, LeaderSample) and isinstance(fr5.last, FollowerSample):
            show("\n" + joint_table(config, limits, ur3.last.q_rad, fr5.last.q_deg))
    show("\nSomething failed: see above." if report.failed else "\nEverything answered.")
    if missing := drivers.stand_ins(config):
        show(f"Only stand-ins, so not tested at all: {', '.join(missing)}.")
    return not report.failed


_NAMES = {True: "pressed", False: "released"}


def _named(name: str, setting: object) -> str:
    return f"{name} (mock)" if getattr(setting, "driver", "") == "mock" else name


def _cameras(config: Config) -> Iterator[tuple[str, Callable[[], Camera]]]:
    for name in config.cameras:
        yield name, lambda name=name: drivers.make_cameras(config)[name]


def _watch_input(report: Report, name: str, source: Button | Axis | None, seen: set) -> None:
    if source is None or None in seen:  # None: it failed
        return
    try:
        if isinstance(source, Axis):
            seen.add(round(source.position(), 2))
        else:
            seen.add(read_pedal(source).pressed)
    except Exception as e:  # also a fault in the driver: its report must not end the whole check
        report.add(name, FAILED, str(e))
        seen.add(None)


def _input_range(report: Report, name: str, source: Button | Axis, seen: set) -> None:
    if isinstance(source, Axis):
        low, high = min(seen), max(seen)
        text = f"moved from {low:.2f} to {high:.2f}"
        if low < 0 or high > 1:
            report.add(name, FAILED, f"{text}. It must stay between 0 and 1")
        elif low > 0.02 or high < 0.98:
            report.add(name, WARNING, f"{text}. Move it all the way, both ends, during the test")
        else:
            report.add(name, OK, text)
    else:
        states = " and ".join(_NAMES[x] for x in sorted(seen))
        advice = "" if len(seen) == 2 else ". Press and release it while this test runs"
        report.add(name, OK if len(seen) == 2 else WARNING, f"seen {states}{advice}")


def _leader_state(report: Report, sample: LeaderSample) -> None:
    if sample.ok:
        report.add("UR3 state", OK, "running")
    else:
        report.add("UR3 state", FAILED, NOT_RUNNING)


def _leader_weight(report: Report, leader: Leader, config: Config) -> None:
    """With a wrong weight, the UR3 sinks or rises as soon as it is loose. The program tells it the
    weight in the settings then, so that one has to be right."""
    ours = config.leader.payload_kg
    try:
        own = leader.payload_kg()
    except DriverError as e:
        report.add("UR3 weight", FAILED, str(e))
        return
    if ours is None:
        text = "leader.payload_kg is not set. Without it, the UR3 cannot be made loose"
        report.add("UR3 weight", WARNING, text)
    elif own is None:
        text = f"it does not tell the weight that it expects. The settings say {ours:g} kg"
        report.add("UR3 weight", WARNING, f"{text}. Compare that with its pendant")
    elif problem := drivers.weight_problem(own, ours):
        report.add("UR3 weight", FAILED, problem)
    else:
        report.add("UR3 weight", OK, f"{own:g} kg, as in the settings")


def _follower_state(report: Report, s: FollowerSample) -> None:
    if s.has_fault:
        stop = ", emergency stop" * s.emergency_stop + ", collision" * s.collision
        stop += ", stop at a safety input" * s.safety_stop
        text = f"fault {s.fault_main}/{s.fault_sub}{stop}. Clear it on the pendant."
        report.add("FR5 state", FAILED, text)
    elif s.queue_len > 0:
        report.add("FR5 state", FAILED, f"{s.queue_len} old motion commands are waiting in it")
    elif not s.ready:
        text = "no faults, but not enabled, or in drag mode. Reading works. Moving would not."
        report.add("FR5 state", WARNING, text)
    elif s.busy:
        text = "it is moving, or a program runs on it. Reading works. Moving would be refused."
        report.add("FR5 state", WARNING, text)
    else:
        report.add("FR5 state", OK, "enabled, standing still, no faults")


def _fr5_details(
    report: Report, follower: Follower, config: Config, limits: JointLimits
) -> JointLimits:
    try:
        if own := follower.joint_limits_deg():
            limits = limits.tightened(*own, config.limits.margin_deg)
            report.add("FR5 joint limits", OK, "read from the FR5. The stricter ones are used")
        pose = np.array([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
        if follower.flange_mm(pose) is None:
            return limits
        took = []
        for _ in range(CALLS):
            began = time.perf_counter()
            follower.flange_mm(pose)
            took.append((time.perf_counter() - began) * 1000)
        period_ms = config.motion.period_s * 1000
        report.add(
            "FR5 call time",
            OK if max(took) < period_ms / 2 else WARNING,
            f"median {np.median(took):.1f} ms, longest {max(took):.1f} ms of {CALLS} calls "
            f"(a control cycle has {period_ms:g} ms)",
        )
        report.add("FR5 link lengths", OK, f"hardware {identify(follower.flange_mm)}")
    except (DriverError, ValueError) as e:
        report.add("FR5 details", FAILED, str(e))
    return limits


def _camera(report: Report, name: str, camera: Camera, config: Config) -> None:
    wanted = config.cameras[name]
    try:
        first = read_picture(camera)
        frames, same = [first], 0
        while frames[-1].t - first.t < CAMERA_TEST_S:
            frames.append(read_picture(camera))
            # A live sensor is never without noise.
            same += np.array_equal(frames[-1].image, frames[-2].image)
    except DriverError as e:
        report.add(f"camera {name}", FAILED, str(e))
        return
    if same >= (len(frames) - 1) / 2:
        text = f"it repeats the same picture: {same} of {len(frames) - 1} were not new. Unplug it, "
        report.add(f"camera {name}", FAILED, f"{text}and plug it in again")
        return
    height, width = first.image.shape[:2]
    rate = (len(frames) - 1) / (frames[-1].t - first.t)
    good = (width, height) == (wanted.width, wanted.height) and rate >= 0.95 * wanted.fps
    text = f"{width}x{height} at {rate:.1f} fps"
    if not good:
        text += f", but the settings ask for {wanted.width}x{wanted.height} at {wanted.fps}"
    report.add(f"camera {name}", OK if good else FAILED, text)


def joint_table(config: Config, limits: JointLimits, ur3_rad: Array, fr5_deg: Array) -> str:
    """Both arms side by side, in degrees."""
    target = JointMapping.from_config(config.mapping).to_follower_deg(ur3_rad)
    tolerance = config.safety.align_tolerance_deg
    lines = ["Joint     UR3    wanted       FR5  difference   allowed range"]
    for i, ur3 in enumerate(np.degrees(ur3_rad)):
        difference = target[i] - fr5_deg[i]
        notes = []
        if limits.outside(target)[i]:
            notes.append("UR3 is outside the FR5's range")
        if limits.outside(fr5_deg)[i]:
            notes.append("FR5 is outside the range")
        if abs(difference) > tolerance:
            notes.append(f"differs by more than {tolerance:g}")
        lines.append(
            f"J{i + 1}   {ur3:8.2f}  {target[i]:8.2f}  {fr5_deg[i]:8.2f}    {difference:+8.2f}"
            f"   {limits.low[i]:5.0f} to {limits.high[i]:<4.0f} {', '.join(notes)}".rstrip()
        )
    return "\n".join(lines)
