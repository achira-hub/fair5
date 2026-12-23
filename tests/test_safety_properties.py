"""Random situations, thousands of them, against the rules that must hold in every one.

Hypothesis searches for a sequence of events that breaks a rule, and then shortens it.
"""

from dataclasses import replace

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vla_fr5.config import load_config
from vla_fr5.controller import FollowController, State
from vla_fr5.interfaces import FollowerSample, LeaderSample
from vla_fr5.mocks import READY_POSE_DEG

TOOL = "workspace.tool_offset_mm=[0,0,180]"
PACES = [
    load_config(None, ["motion.max_speed_deg_s=30", "motion.max_accel_deg_s2=100", TOOL]),
    # The fastest that the caps allow, and the gentlest braking that they allow.
    load_config(None, ["motion.max_speed_deg_s=60", "motion.max_accel_deg_s2=300",
                       "motion.fault_decel_deg_s2=300", TOOL]),
    load_config(None, ["motion.max_speed_deg_s=60", "motion.max_accel_deg_s2=150",
                       "motion.fault_decel_deg_s2=300", TOOL]),
]  # fmt: skip
DT = PACES[0].motion.period_s
START_MM = FollowController(PACES[0])._tool.tool_point(READY_POSE_DEG)

angle = st.floats(-400, 400) | st.sampled_from([float("nan"), float("inf")])


def mostly(good, *bad):
    return st.sampled_from([good] * 12 + list(bad))


event = st.fixed_dictionaries(
    {
        "cycles": st.integers(1, 80),
        # Where the hand goes: a small move, or anything at all, also what no arm can do.
        "nudge": st.lists(st.floats(-12, 12), min_size=6, max_size=6),
        "leap": st.one_of(*[st.none()] * 12, st.lists(angle, min_size=6, max_size=6)),
        "hold": st.sampled_from([True] * 5 + [False]),
        "leader_age": mostly(0.004, 0.2),
        "leader_ok": mostly(True, False),
        "follower_age": mostly(0.004, 0.3),
        "push_deg": mostly(0.0, 9.0),
        "queue": mostly(0, 50),
        "fault": mostly(0, 1),
        "busy": mostly(False, True),
        "late": mostly(0.0, 0.005, 0.02, 0.2),
        "reset": st.booleans(),
    }
)
FINE = {
    "cycles": 20, "nudge": [2.0] * 6, "leap": None, "hold": True, "leader_age": 0.004,
    "leader_ok": True, "follower_age": 0.004, "push_deg": 0.0, "queue": 0, "fault": 0,
    "busy": False, "late": 0.0, "reset": False,
}  # fmt: skip


@settings(max_examples=400, deadline=None, suppress_health_check=list(HealthCheck))
@given(
    st.lists(event, min_size=1, max_size=12),
    st.one_of(st.just({1, 2, 3, 4, 5, 6}), st.sets(st.integers(1, 6), min_size=1)),
    st.sampled_from(PACES),
    st.none() | st.floats(1, 80),
)
def test_no_situation_breaks_a_limit(events, joints, pace, room_mm):
    """`room_mm`: the walls of the workspace stand this close to the tool, on every side."""
    config = replace(pace, motion=replace(pace.motion, joints=tuple(joints)))
    if room_mm:
        low, high = tuple(START_MM - room_mm), tuple(START_MM + room_mm)
        space = replace(pace.workspace, enabled=True, min_mm=low, max_mm=high)
        config = replace(config, workspace=space)
    others = ~np.isin(np.arange(1, 7), list(joints))
    controller = FollowController(config)
    limits, motion = controller.limits, config.motion
    robot = np.array(READY_POSE_DEG)
    hand = robot.copy()
    now, velocity, was_on, was_held = 0.0, np.zeros(6), False, False
    for e in [FINE, *events]:
        if e["reset"]:
            before = controller.state
            assert not (controller.reset() and was_held)
            if was_held:
                assert controller.state is before
        goal = np.array(e["leap"]) if e["leap"] else hand + e["nudge"]
        if not e["hold"]:
            goal = robot.copy()  # the operator lines the arms up again before the next press
        start = hand
        for k in range(e["cycles"]):
            now += DT
            hand = goal if e["leap"] else start + (goal - start) * (k + 1) / e["cycles"]
            out = controller.step(
                now,
                LeaderSample(np.radians(hand), now - e["leader_age"], e["leader_ok"]),
                FollowerSample(
                    robot + e["push_deg"],
                    now - e["follower_age"],
                    queue_len=e["queue"],
                    fault_main=e["fault"],
                    busy=e["busy"],
                ),
                e["hold"],
                e["late"],
            )
            if e["late"] > DT:
                velocity = np.zeros(6)  # without new positions, the FR5 has stopped by itself
            if out.servo_on:
                sent = out.command_deg
                assert np.isfinite(sent).all()
                assert not limits.outside(sent).any()
                new_velocity = (sent - robot) / DT
                assert np.abs(new_velocity).max() <= motion.max_speed_deg_s + 1e-6
                tool = controller._tool.tool_point
                tool_speed = np.linalg.norm(tool(sent) - tool(robot)) / DT
                assert tool_speed <= motion.max_tool_speed_mm_s + 0.1
                assert not room_mm or np.abs(tool(sent) - START_MM).max() <= room_mm + 1e-6
                change = np.abs(new_velocity - velocity).max() / DT
                assert change <= motion.fault_decel_deg_s2 + 1e-3
                # A joint that does not take part holds still.
                assert (sent[others] == robot[others]).all()
                # It never starts by itself: only a new press of the pedal can do that.
                assert was_on or (e["hold"] and not was_held and not e["busy"])
                # It never goes on when the robot is in trouble.
                assert not e["fault"] and e["follower_age"] < 0.3 and not e["queue"]
                # After a long stall, it gets no more positions at all.
                assert e["late"] <= config.safety.deadline_hard_s
                robot, velocity = sent, new_velocity
            else:
                velocity = np.zeros(6)
            if controller.state is State.FAULT:
                assert controller.reason
            was_on, was_held = out.servo_on, e["hold"]
        if not np.isfinite(hand).all() or np.abs(hand - robot).max() > 60:
            hand = robot.copy()
