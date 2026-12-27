"""Every safety rule, checked with exact made-up times."""

from dataclasses import replace

import numpy as np
import pytest

from vla_fr5.config import load_config
from vla_fr5.controller import REST_INSIDE_DEG, FollowController, Reason, State
from vla_fr5.interfaces import FollowerSample, LeaderSample
from vla_fr5.mapping import JointLimits
from vla_fr5.messages import _TEXT, explain
from vla_fr5.mocks import READY_POSE_DEG

READY = np.array(READY_POSE_DEG)


class Rig:
    """A leader, a perfect follower and a clock, stepped by hand."""

    def __init__(self, *overrides: str) -> None:
        self.config = load_config(overrides=overrides)
        self.controller = FollowController(self.config)
        self.dt = self.config.motion.period_s
        self.now = 100.0
        self.leader_deg = READY.copy()
        self.follower_deg = READY.copy()
        self.leader_extra: dict = {}
        self.follower_extra: dict = {}
        self.out = None
        self.commands: list[np.ndarray] = []

    def step(self, hold: bool, lateness: float = 0.0, shutdown: bool = False):
        self.now += self.dt
        leader = LeaderSample(np.radians(self.leader_deg), self.now)
        follower = FollowerSample(self.follower_deg, self.now)
        self.out = self.controller.step(
            self.now,
            replace(leader, **self.leader_extra),
            replace(follower, **self.follower_extra),
            hold,
            lateness,
            shutdown,
        )
        if self.out.servo_on:
            self.commands.append(self.out.command_deg)
            self.follower_deg = self.out.command_deg
        return self.out

    def run(self, seconds: float, hold: bool = True, leader_speed: float = 0.0):
        for _ in range(round(seconds / self.dt)):
            self.leader_deg = self.leader_deg + leader_speed * self.dt
            self.step(hold)
        return self.out

    def check_smooth(self):
        """The commands kept to the speed and acceleration limits, right to the end."""
        q = np.array(self.commands)
        v = np.diff(q, axis=0) / self.dt
        assert np.abs(v).max() <= self.config.motion.max_speed_deg_s + 1e-6
        limit = self.config.motion.fault_decel_deg_s2
        assert np.abs(np.diff(v, axis=0)).max() / self.dt <= limit + 1e-3


def following(*overrides: str) -> Rig:
    rig = Rig(*overrides)
    rig.step(False)
    assert rig.step(True).state is State.FOLLOWING
    return rig


# --- starting -----------------------------------------------------------------------------------


def test_does_nothing_until_held():
    rig = Rig()
    assert rig.run(1, hold=False).state is State.IDLE
    assert rig.commands == []


def test_first_command_is_the_measured_pose_almost():
    rig = Rig()
    rig.leader_deg = READY + 2.9
    start = rig.follower_deg.copy()
    rig.step(True)
    accel = rig.config.motion.max_accel_deg_s2
    assert np.abs(rig.commands[0] - start).max() <= accel * rig.dt**2 + 1e-9
    rig.run(3)
    np.testing.assert_allclose(rig.commands[-1], READY + 2.9, atol=1e-3)
    rig.check_smooth()


def test_misaligned_start_is_refused_and_names_the_joints():
    rig = Rig()
    rig.leader_deg = READY + [0, 0, 3.1, 0, -20, 2.9]
    out = rig.step(True)
    assert (out.state, out.reason) == (State.IDLE, Reason.MISALIGNED)
    text = explain(out.reason, out.target_deg, rig.follower_deg, rig.controller.limits, 3)
    assert "J3" in text and "J5" in text
    assert not any(f"J{i}" in text for i in (1, 2, 4, 6))
    assert rig.run(2).state is State.IDLE  # still held: must not start by itself
    assert rig.commands == []


# --- one joint at a time ------------------------------------------------------------------------


@pytest.mark.parametrize("joint", range(1, 7))
def test_only_the_chosen_joint_follows(joint):
    rig = Rig(f"motion.joints=[{joint}]")
    this = np.arange(1, 7) == joint
    # The other UR3 joints may be anywhere, even where the FR5 cannot go, and may move as they like.
    rig.leader_deg = np.where(this, READY + 2, 300.0)
    rig.step(False)
    assert rig.step(True).state is State.FOLLOWING
    for k in range(400):
        rig.leader_deg = np.where(this, READY + 2 + 8 * k / 400, 300 * np.sin(k / 20))
        assert rig.step(True).state is State.FOLLOWING
    assert rig.run(2).state is State.FOLLOWING
    sent = np.array(rig.commands)
    np.testing.assert_allclose(sent[-1][this], READY[this] + 9.98, atol=0.05)
    assert (sent[:, ~this] == READY[~this]).all()
    rig.check_smooth()


def test_the_other_joints_hold_where_the_fr5_stands_at_each_press():
    rig = following("motion.joints=[6]")
    rig.run(1)
    assert rig.run(1, hold=False).state is State.IDLE
    moved = READY + [5, -4, 3, 6, -7, 0]  # somebody moves the FR5 with its pendant
    rig.follower_deg = moved.copy()
    rig.commands.clear()
    assert rig.run(1).state is State.FOLLOWING
    assert (np.array(rig.commands)[:, :5] == moved[:5]).all()


def test_an_arm_that_sags_does_not_drag_the_command_of_its_still_joints_along():
    rig = following("motion.joints=[6]")
    for _ in range(300):
        rig.follower_deg = rig.follower_deg - [0, 0.4, 0.2, 0, 0, 0]  # below what was commanded
        assert rig.step(True).state is State.FOLLOWING
    assert (np.array(rig.commands)[:, :5] == READY[:5]).all()


def test_a_still_joint_outside_its_range_is_blamed_on_the_fr5_and_not_on_the_ur3():
    rig = Rig("motion.joints=[6]")
    rig.follower_deg = READY + [172, 0, 0, 0, 0, 0]
    assert rig.step(True).reason is Reason.FOLLOWER_OUTSIDE


def test_the_chosen_joint_must_be_lined_up_and_only_that_one_is_named():
    rig = Rig("motion.joints=[4]")
    rig.leader_deg = READY + [50, 50, 50, 3.1, 50, 50]
    out = rig.step(True)
    assert out.reason is Reason.MISALIGNED
    text = explain(out.reason, out.target_deg, rig.follower_deg, rig.controller.limits, 3)
    assert "J4" in text and not any(f"J{i}" in text for i in (1, 2, 3, 5, 6))


def test_an_invalid_reading_of_a_joint_that_does_not_take_part_still_stops():
    rig = following("motion.joints=[6]")
    rig.leader_deg = READY + [0, np.nan, 0, 0, 0, 0]
    assert rig.run(2).state is State.FAULT
    assert rig.out.reason is Reason.LEADER_FAULT
    rig.check_smooth()


def test_the_last_check_refuses_a_command_that_moves_another_joint():
    rig = following("motion.joints=[6]")
    rig.run(0.2)
    follow = rig.controller._limiter.follow
    rig.controller._limiter.follow = lambda goal: follow(goal) + np.array([1e-4, 0, 0, 0, 0, 0])
    rig.step(True)
    assert rig.out.abort and rig.out.reason is Reason.INTERNAL


# --- starting, continued ------------------------------------------------------------------------


def test_alignment_limit_is_exactly_3_degrees():
    rig = Rig()
    rig.leader_deg = READY + [0, 0, 0, 3.01, 0, 0]
    assert rig.step(True).reason is Reason.MISALIGNED
    rig = Rig()
    rig.leader_deg = READY + [0, 0, 0, -2.99, 0, 0]
    assert rig.step(True).state is State.FOLLOWING


def test_joint_outside_the_limits_is_refused_with_advice_about_full_turns():
    rig = Rig()
    rig.leader_deg = READY + [360, 0, 0, 0, 0, 0]
    out = rig.step(True)
    assert (out.state, out.reason) == (State.IDLE, Reason.TARGET_OUTSIDE)
    text = explain(out.reason, out.target_deg, rig.follower_deg, rig.controller.limits, 3)
    assert "J1: 360.0" in text and "one full turn" in text


@pytest.mark.parametrize(
    ("who", "extra", "reason"),
    [
        ("leader", {"t": 0.0}, Reason.LEADER_STALE),
        ("leader", {"t": float("nan")}, Reason.LEADER_STALE),
        ("leader", {"ok": False}, Reason.LEADER_FAULT),
        ("leader", {"q_rad": np.full(6, np.nan)}, Reason.LEADER_FAULT),
        ("follower", {"t": 0.0}, Reason.FOLLOWER_STALE),
        ("follower", {"ready": False}, Reason.FOLLOWER_NOT_READY),
        ("follower", {"fault_main": 1}, Reason.FOLLOWER_FAULT),
        ("follower", {"q_deg": np.full(6, np.nan)}, Reason.FOLLOWER_FAULT),
        ("follower", {"q_deg": READY + [0, 171, 0, 0, 0, 0]}, Reason.FOLLOWER_OUTSIDE),
        ("follower", {"queue_len": 1}, Reason.QUEUE),  # left over from a crashed program
        ("follower", {"busy": True}, Reason.FOLLOWER_BUSY),
        ("leader", {"t": 1e6}, Reason.LEADER_STALE),  # a clock that is wrong
        ("follower", {"t": 1e6}, Reason.FOLLOWER_STALE),
    ],
)
def test_start_is_refused_when_something_is_wrong(who, extra, reason):
    rig = Rig()
    setattr(rig, f"{who}_extra", extra)
    out = rig.step(True)
    assert (out.state, out.reason, out.servo_on) == (State.IDLE, reason, False)


def test_start_outside_the_workspace_is_refused():
    rig = Rig("workspace.enabled=true", "workspace.min_mm=[-900,-900,800]")
    assert rig.step(True).reason is Reason.WORKSPACE_OUTSIDE


# --- following ----------------------------------------------------------------------------------


def test_follows_a_slow_leader():
    rig = following()
    rig.run(3, leader_speed=5)
    assert np.abs(rig.leader_deg - rig.follower_deg).max() < 1
    rig.check_smooth()


def test_stops_inside_the_joint_limit():
    rig = Rig("motion.max_speed_deg_s=60", "motion.max_accel_deg_s2=300",
              "motion.fault_decel_deg_s2=300")  # fmt: skip
    rig.leader_deg[0] = rig.follower_deg[0] = 160.0
    rig.step(True)
    for _ in range(400):
        rig.leader_deg[0] = min(rig.leader_deg[0] + 50 * rig.dt, 178)
        rig.step(True)
    j1 = np.array(rig.commands)[:, 0]
    assert rig.out.state is State.FOLLOWING
    assert j1.max() <= 170 and j1[-1] == pytest.approx(170 - REST_INSIDE_DEG, abs=1e-3)
    rig.check_smooth()


# --- stops where the FR5 is healthy: slow down smoothly ------------------------------------------


def moving(*overrides: str) -> Rig:
    rig = following(*overrides)
    rig.run(1, leader_speed=8)
    assert np.abs(rig.commands[-1] - rig.commands[-2]).max() / rig.dt > 5
    return rig


def test_release_slows_down_holds_then_leaves_servo_mode():
    rig = moving()
    assert rig.step(False).state is State.STOPPING
    out = rig.run(1, hold=False)
    assert (out.state, out.reason, out.abort) == (State.IDLE, Reason.RELEASED, False)
    rig.check_smooth()
    still = round(rig.config.motion.settle_s / rig.dt)
    np.testing.assert_array_equal(np.ptp(rig.commands[-still:], axis=0), 0)


def test_pressing_again_repeats_the_alignment_check():
    rig = moving()
    rig.run(1, hold=False)
    rig.leader_deg = rig.leader_deg + 10
    assert rig.step(True).reason is Reason.MISALIGNED
    rig.step(False)
    rig.leader_deg = rig.follower_deg.copy()
    assert rig.step(True).state is State.FOLLOWING


def test_pressing_again_while_stopping_does_not_restart():
    rig = moving()
    rig.step(False)
    assert rig.run(1, hold=True).state is State.IDLE


def test_leader_too_far_ahead_stops_and_needs_a_new_press():
    rig = following()
    rig.run(1, leader_speed=60)
    assert rig.controller.reason is Reason.LEADER_GAP
    assert rig.run(1).state is State.IDLE
    rig.check_smooth()


def tool_speeds(rig) -> np.ndarray:
    points = np.array([rig.controller._tool.tool_point(q) for q in rig.commands])
    return np.linalg.norm(np.diff(points, axis=0), axis=1) / rig.dt


@pytest.mark.parametrize("limit", [100, 250])
def test_the_tool_never_moves_faster_than_its_limit(limit):
    """Shoulder and elbow together move the tool much faster than each one alone."""
    fast = ("motion.max_speed_deg_s=40", "motion.max_accel_deg_s2=100")
    rig = following(*fast, f"motion.max_tool_speed_mm_s={limit}",
                    "workspace.tool_offset_mm=[0,0,200]")  # fmt: skip
    for cycle in range(400):
        rig.leader_deg = READY + np.array([1, -1, 1, 0, 0, 0]) * min(12, 30 * cycle * rig.dt)
        assert rig.step(True).state is State.FOLLOWING
    speeds = tool_speeds(rig)
    assert limit * 0.9 < speeds.max() <= limit
    assert np.allclose(rig.commands[-1], rig.leader_deg, atol=0.2)  # only later, not elsewhere
    rig.check_smooth()


@pytest.mark.parametrize("move", [[1, -1, 1, 0, 0, 0], [0, 1, -1, 0, 0, 0], [1, 1, 1, 1, 1, 1]])
@pytest.mark.parametrize("end", ["release", "fault"])
def test_the_tool_limit_and_the_table_hold_while_braking_too(move, end):
    """At raised speeds, the tool once reached 289 mm/s, and went 23 mm too low."""
    tool = "workspace.tool_offset_mm=[0,0,200]"
    table = Rig(tool).controller._tool.tool_point(READY)[2] - 45
    for cycles in range(20, 110, 6):
        rig = following("motion.max_speed_deg_s=60", "motion.max_accel_deg_s2=150",
                        "motion.fault_decel_deg_s2=300", tool, "workspace.enabled=true",
                        "workspace.min_mm=[-900,-900,-900]",
                        f"workspace.min_tool_height_mm={table}")  # fmt: skip
        for cycle in range(cycles):
            rig.leader_deg = READY + np.array(move) * min(14, 40 * cycle * rig.dt)
            rig.step(True)
        if end == "fault":
            rig.leader_extra = {"ok": False}
        rig.run(1, hold=False)
        assert not rig.out.servo_on and rig.out.reason is not Reason.INTERNAL
        assert tool_speeds(rig).max() <= 250.1
        heights = [rig.controller._tool.tool_point(q)[2] for q in rig.commands]
        assert min(heights) >= table
        rig.check_smooth()


def test_workspace_edge_is_never_crossed():
    rig = following("workspace.enabled=true", "workspace.min_tool_height_mm=400")
    space = rig.controller.workspace
    start = space.tool_point(READY)[2]
    rig.leader_deg = rig.leader_deg.copy()
    for _ in range(2500):  # lower the arm with the shoulder
        rig.leader_deg[1] += 5 * rig.dt
        rig.step(True)
        if rig.out.state is State.IDLE:
            break
    heights = [space.tool_point(q)[2] for q in rig.commands]
    assert rig.out.reason is Reason.WORKSPACE
    assert start > 410 and 400 <= min(heights) < 402
    rig.check_smooth()


@pytest.mark.parametrize(("lower", "stops"), [(4.0, False), (6.0, True)])
def test_the_measured_tool_counts_too_and_not_only_the_command(lower, stops):
    """An FR5 that is pressed down may still be within 5 degrees of every joint's command."""
    rig = following("workspace.enabled=true", "workspace.min_tool_height_mm=400")
    space = rig.controller.workspace
    q = READY.copy()
    while space.tool_point(q)[2] > 400 - lower:
        q[1] += 0.001
    # The command stands just above the table, so the joints alone find nothing wrong.
    rig.controller._command = q - [0, 2.0, 0, 0, 0, 0]
    rig.controller._limiter.position = rig.controller._command.copy()
    rig.leader_deg, rig.follower_deg = rig.controller._command.copy(), q
    rig.controller._smooth.reset(rig.leader_deg)
    assert space.tool_point(rig.leader_deg)[2] > 405
    out = rig.step(True)
    assert (out.state is State.FAULT, out.abort) == (stops, stops)
    assert (out.reason is Reason.TOOL_OUTSIDE) is stops


def test_without_a_wish_the_fr5_brakes_and_needs_a_new_press():
    """As at the end of a trial, while the pedal is still held."""
    rig = following()
    rig.run(1.0, leader_speed=5)
    rig.leader_deg = rig.follower_deg + 5
    before = rig.follower_deg.copy()
    rig.leader_extra = {"wanted": False}
    out = rig.run(1.0)
    assert out.state is State.IDLE and out.reason is Reason.NOT_WANTED
    assert np.abs(rig.follower_deg - before).max() < 0.6  # only the way of braking
    rig.check_smooth()
    rig.leader_extra = {}
    rig.leader_deg = rig.follower_deg.copy()
    assert rig.run(0.5).state is State.IDLE  # still the same press
    rig.leader_extra = {"wanted": False}
    rig.step(False)
    assert rig.step(True).state is State.IDLE  # a new one, but nobody wants to move
    rig.leader_extra = {}
    rig.step(False)
    assert rig.step(True).state is State.FOLLOWING


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"t": 0.0}, Reason.LEADER_STALE),
        ({"ok": False}, Reason.LEADER_FAULT),
        ({"q_rad": np.full(6, np.nan)}, Reason.LEADER_FAULT),
    ],
)
def test_leader_failure_slows_down_then_latches(extra, reason):
    rig = moving()
    rig.leader_extra = extra
    assert rig.step(True).state is State.STOPPING
    out = rig.run(1)
    assert (out.state, out.reason, out.abort) == (State.FAULT, reason, False)
    rig.check_smooth()
    rig.leader_extra = {}
    assert rig.run(1).state is State.FAULT  # healthy again, but still latched


def test_leader_age_limit_is_50_ms():
    rig = moving()
    rig.leader_extra = {"t": rig.now + rig.dt - 0.049}
    assert rig.step(True).state is State.FOLLOWING
    rig.leader_extra = {"t": rig.now + rig.dt - 0.051}
    assert rig.step(True).reason is Reason.LEADER_STALE


def test_missed_deadlines():
    rig = moving()
    for _ in range(5):
        assert rig.step(True, lateness=0.005).state is State.FOLLOWING
    rig.run(1.1)  # more than a second later, the old misses no longer count
    for _ in range(5):
        assert rig.step(True, lateness=0.005).state is State.FOLLOWING
    assert rig.step(True, lateness=0.005).reason is Reason.DEADLINE


@pytest.mark.parametrize("hold", [True, False])
def test_after_a_long_stall_no_position_is_sent_any_more(hold):
    """The FR5 has stopped by itself. Braking from the old speed would make it start again."""
    rig = moving("motion.max_speed_deg_s=60", "motion.max_accel_deg_s2=300",
                 "motion.fault_decel_deg_s2=300")  # fmt: skip
    if not hold:
        rig.step(False)
    out = rig.step(hold, lateness=0.06)
    assert (out.state, out.reason, out.abort) == (State.FAULT, Reason.DEADLINE, True)
    assert not out.servo_on


def test_a_press_while_the_computer_hangs_starts_nothing():
    rig = Rig()
    rig.step(False)
    out = rig.step(True, lateness=0.2)
    assert (out.state, out.reason) == (State.IDLE, Reason.DEADLINE)
    assert rig.run(1).state is State.IDLE and rig.commands == []  # still held: no start by itself
    rig.step(False)
    assert rig.step(True).state is State.FOLLOWING


@pytest.mark.parametrize("hold", [True, False])
def test_after_a_short_stall_it_starts_from_a_standstill(hold):
    rig = moving()
    out = rig.step(hold, lateness=0.02)
    assert out.servo_on and rig.controller.state is not State.FAULT
    moved = np.abs(rig.commands[-1] - rig.commands[-2]).max()
    assert moved <= rig.config.motion.max_accel_deg_s2 * rig.dt**2 + 1e-9
    if not hold:
        assert moved == 0 and rig.run(1, hold=False).state is State.IDLE


def test_shutdown_slows_down_first():
    rig = moving()
    assert rig.step(True, shutdown=True).state is State.STOPPING
    for _ in range(125):
        rig.step(True, shutdown=True)
    assert (rig.out.state, rig.out.reason) == (State.IDLE, Reason.SHUTDOWN)
    rig.check_smooth()
    rig.step(False, shutdown=True)
    assert rig.step(True, shutdown=True).state is State.IDLE


# --- stops where the FR5 is in doubt: leave servo mode at once -----------------------------------


@pytest.mark.parametrize("while_stopping", [False, True])
@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"t": 0.0}, Reason.FOLLOWER_STALE),
        ({"fault_main": 3, "fault_sub": 7}, Reason.FOLLOWER_FAULT),
        ({"emergency_stop": True}, Reason.FOLLOWER_FAULT),
        ({"collision": True}, Reason.FOLLOWER_FAULT),
        ({"ready": False}, Reason.FOLLOWER_NOT_READY),
        ({"q_deg": np.full(6, np.nan)}, Reason.FOLLOWER_FAULT),
        ({"q_deg": READY - 5}, Reason.TRACKING),
        ({"queue_len": 11}, Reason.QUEUE),
    ],
)
def test_follower_failure_aborts_at_once(extra, reason, while_stopping):
    rig = moving()
    if while_stopping:
        rig.step(False)
    rig.follower_extra = extra
    out = rig.step(not while_stopping)
    assert (out.state, out.reason, out.abort) == (State.FAULT, reason, True)
    assert not out.servo_on


def test_final_check_catches_a_broken_limiter(monkeypatch):
    for bad in (5.0, np.nan):
        rig = moving()
        limiter = rig.controller._limiter
        monkeypatch.setattr(limiter, "follow", lambda _, b=bad, x=limiter: x.position + b)
        out = rig.step(True)
        assert (out.reason, out.abort, out.servo_on) == (Reason.INTERNAL, True, False)


def test_fault_is_reset_only_with_the_pedal_released():
    rig = moving()
    rig.follower_extra = {"collision": True}
    rig.step(True)
    rig.follower_extra = {}
    assert not rig.controller.reset()
    rig.step(False)
    assert rig.step(True).state is State.FAULT
    rig.step(False)
    assert rig.controller.reset()
    assert rig.step(False).state is State.IDLE


def test_a_tool_that_would_be_too_fast_stops_even_without_slowing_down_before(monkeypatch):
    """The second rule about the speed of the tool, for the case that the first one fails."""
    monkeypatch.setattr("vla_fr5.controller.TOOL_SPEED_AIM", 100.0)
    fast = ("motion.max_speed_deg_s=60", "motion.max_accel_deg_s2=300",
            "motion.fault_decel_deg_s2=300", "motion.max_tool_speed_mm_s=100")  # fmt: skip
    rig = following(*fast)
    for i in range(200):
        rig.leader_deg = READY + np.array([1, 0, 0, 0, 0, 0]) * min(12, 0.4 * i)
        rig.step(True)
        if rig.controller.state is not State.FOLLOWING:
            break
    assert rig.controller.reason is Reason.TOOL_SPEED
    assert tool_speeds(rig).max() <= 100.1


def test_the_last_check_knows_the_table_the_joint_limits_and_all_speeds():
    """Each rule alone must be enough, because it is the last one before the FR5."""
    space = ("workspace.enabled=true", "workspace.min_tool_height_mm=400")
    for rule in ("table", "limit", "low limit", "joint speed", "tool speed", "acceleration"):
        fast = ("motion.max_speed_deg_s=60", "motion.max_accel_deg_s2=300",
                "motion.fault_decel_deg_s2=300")  # fmt: skip
        rig = following(*(space if rule == "table" else ()), *(fast if "speed" in rule else ()))
        c = rig.controller
        assert c._command_is_safe()
        move = np.zeros(6)
        if rule == "table":
            c._tool = replace(c._tool, low_mm=np.array([-900, -900, 900.0]))
        elif rule == "limit":
            c.limits = replace(c.limits, high=READY - 1)
        elif rule == "low limit":
            c.limits = replace(c.limits, low=READY + 1)
        elif rule == "joint speed":
            move = np.array([0, 0, 0, 0, 0, 61]) * rig.dt
        elif rule == "tool speed":
            move = np.array([20, 20, 0, 0, 0, 0]) * rig.dt
        else:
            move = np.array([0, 0, 0, 0, 0, 101]) * rig.dt**2
        c._command = c._command + move
        c._last_move = c._move_before = move
        if rule == "acceleration":
            c._move_before = np.zeros(6)
        assert not c._command_is_safe(), rule


def test_a_message_names_the_joint_and_the_loose_ur3():
    limits = JointLimits.from_config(load_config().limits)
    apart = READY + [0, 0, 7, -2, 0, 0]

    def said(reason, target=apart, source="UR3"):
        return explain(reason, target, READY, limits, 3, source)

    assert "J3: 7.0 degrees" in said(Reason.LEADER_GAP) and "J3" in said(Reason.TRACKING)
    # Someone moved the arm a little after the refusal. A joint is still named.
    assert "J4" in said(Reason.MISALIGNED, READY + [0, 0, 1, -2.5, 0, 0])
    for reason in (Reason.FOLLOWER_FAULT, Reason.TRACKING, Reason.DEADLINE):
        assert "UR3 is still loose" in said(reason)
        assert "UR3" not in said(reason, source="model")
    assert "loose" not in said(Reason.LEADER_FAULT)  # it has stopped by itself


def test_every_reason_has_an_explanation():
    assert set(_TEXT) == set(Reason)


# --- at rest near a limit -----------------------------------------------------------------------


def test_after_a_joint_limit_every_press_works_again():
    """The reading of a standing FR5 trembles by a few thousandths of a degree."""
    rig = following("motion.max_speed_deg_s=60", "motion.max_accel_deg_s2=300",
                    "motion.fault_decel_deg_s2=300")  # fmt: skip
    limit = rig.controller.limits.low[4]
    for _ in range(600):
        rig.leader_deg[4] = max(rig.leader_deg[4] - 30 * rig.dt, limit + 0.01)
        rig.step(True)
    rest = rig.follower_deg.copy()
    noise = np.random.default_rng(1)
    for _ in range(30):
        for _ in range(60):
            rig.step(False)
        rig.follower_deg = rest + noise.normal(0, 0.01, 6)
        rig.leader_deg = rest.copy()
        rig.leader_deg[4] = limit + 0.01
        assert rig.step(True).state is State.FOLLOWING, rig.out.reason
    assert np.array(rig.commands)[:, 4].min() >= limit


def test_after_the_edge_of_the_box_every_press_works_again():
    rig = following("workspace.enabled=true", "workspace.tool_offset_mm=[0,0,0]",
                    "workspace.min_tool_height_mm=300")  # fmt: skip
    for _ in range(1500):
        rig.leader_deg = rig.leader_deg + [0, 0, 5 * rig.dt, 0, 0, 0]
        if rig.step(True).reason is Reason.WORKSPACE and rig.out.state is State.IDLE:
            break
    assert rig.out.reason is Reason.WORKSPACE
    rest, noise = rig.follower_deg.copy(), np.random.default_rng(1)
    for _ in range(30):
        for _ in range(60):
            rig.step(False)
        rig.leader_deg = rig.follower_deg = rest + noise.normal(0, 0.01, 6)
        assert rig.step(True).state is State.FOLLOWING, rig.out.reason


def test_an_fr5_that_stands_closer_to_its_limit_does_not_move_away_by_itself():
    rig = Rig()
    rig.follower_deg[4] = rig.leader_deg[4] = rig.controller.limits.low[4] + 0.01
    rig.step(False)
    rig.run(1.0)
    assert np.ptp(np.array(rig.commands), axis=0).max() < 1e-9


# --- a computer that hangs ----------------------------------------------------------------------


@pytest.mark.parametrize("old", ["leader_extra", "follower_extra"])
def test_a_computer_that_hung_is_not_blamed_on_a_robot(old):
    rig = following()
    setattr(rig, old, {"t": rig.now - 0.15})
    assert rig.step(True, lateness=0.3).reason is Reason.DEADLINE
    assert rig.out.abort


def test_a_real_fault_of_the_fr5_is_named_also_when_the_computer_hung():
    rig = following()
    rig.follower_extra = {"emergency_stop": True}
    assert rig.step(True, lateness=0.3).reason is Reason.FOLLOWER_FAULT
