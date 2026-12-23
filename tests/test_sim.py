"""The unchanged control loop in the 3D physics simulation, with both arms.

`tests/controllers` holds the same kind of test against the makers' own controller software.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

import mujoco

from vla_fr5.config import load_config
from vla_fr5.controller import Reason, State
from vla_fr5.interfaces import DriverError
from vla_fr5.kinematics import flange_pose
from vla_fr5.loop import ControlLoop
from vla_fr5.sim import model as scene
from vla_fr5.sim.pick import SETTINGS, perform, plan, reach
from vla_fr5.sim.world import READY_DEG, HandPath, SimFollower, SimLeader, World

pytestmark = pytest.mark.skipif(
    not scene.assets_present(), reason="needs the robot models: run sim/fetch.sh once"
)

# Joint angles, and the tool position that URControl 3.15.8 reported for them, in metres.
UR3_CONTROLLER_PAIRS = [
    ([0, -90, 90, -90, -90, 0], [-0.29860, -0.11235, 0.31365]),
    ([30, -70, 60, -110, -60, 40], [-0.27212, -0.33412, 0.39914]),
    ([-50, -120, 100, -40, 70, -90], [-0.23027, 0.05606, 0.45982]),
    ([90, -45, -80, -150, 100, 170], [0.09813, 0.02802, 0.41108]),
]


class Run:
    """One session. The pedal is held from 0.3 s unless `hold` says otherwise."""

    def __init__(self, hand: HandPath, *settings: str, start_deg=READY_DEG, hold=None) -> None:
        self.world = World(hand, start_deg)
        self.config = load_config(None, list(settings))
        self.follower = SimFollower(self.world)
        self.rows: list[dict] = []
        self.fr5: list[np.ndarray] = []
        self.ur3: list[np.ndarray] = []
        self.loop = ControlLoop(
            self.config,
            SimLeader(self.world),
            self.follower,
            hold or (lambda now: now >= 0.3),
            self._note,
            dry_run=False,
            clock=self.world.clock,
            wait=self.world.wait,
        )

    def _note(self, **row) -> None:
        self.rows.append(row)
        self.fr5.append(self.world.fr5_deg)
        self.ur3.append(self.world.ur3_deg)

    def until(self, seconds: float) -> Run:
        self.loop.run(lambda: self.world.clock() >= seconds)
        return self

    def reasons(self) -> list[Reason]:
        """Every reason that came up, in order, without repeats."""
        found = [Reason(int(r["reason"])) for r in self.rows]
        return [r for k, r in enumerate(found) if r and (k == 0 or found[k - 1] != r)]

    def speed(self) -> np.ndarray:
        """How fast the FR5 really moved, in degrees per second."""
        return np.gradient(np.array(self.fr5), 0.008, axis=0)


def still(pose=READY_DEG) -> HandPath:
    return HandPath([0, 1], [pose, pose], tremor_deg=0)


def at(run: Run, seconds: float, action) -> None:
    """Do something to the world once, at a given moment."""
    done = False

    def step() -> None:
        nonlocal done
        if not done and run.world.clock() >= seconds:
            done = True
            action()

    run.world.on_step = step


# --- are the 3D models right? -------------------------------------------------------------------


def test_fr5_model_agrees_with_the_real_controllers_kinematics():
    """`flange_pose` itself was compared with GetForwardKin, in tests/controllers."""
    m = scene.build()
    d = mujoco.MjData(m)
    joints = [m.joint(n).qposadr[0] for n in scene.FR5_JOINTS]
    for q in np.random.default_rng(0).uniform(-170, 80, (50, 6)):
        d.qpos[joints] = np.radians(q)
        mujoco.mj_kinematics(m, d)
        wanted = flange_pose(q)
        np.testing.assert_allclose(d.site("fr5_flange").xpos * 1000, wanted[:3, 3], atol=0.2)


@pytest.mark.parametrize(("q_deg", "tool_m"), UR3_CONTROLLER_PAIRS)
def test_ur3_model_agrees_with_the_real_controllers_kinematics(q_deg, tool_m):
    m = scene.build()
    d = mujoco.MjData(m)
    d.qpos[[m.joint(n).qposadr[0] for n in scene.UR3_JOINTS]] = np.radians(q_deg)
    mujoco.mj_kinematics(m, d)
    np.testing.assert_allclose(d.site("ur3_tool").xpos - scene.UR3_POSITION, tool_m, atol=1e-4)


# --- does the simulated FR5 behave like FAIRINO's controller? -----------------------------------


@pytest.mark.parametrize(("jump_deg", "accepted"), [(5.0, True), (6.0, False)])
def test_jumps_are_treated_as_measured(jump_deg, accepted):
    world = World(still())
    robot = SimFollower(world)
    robot.servo_start(0.008)
    goal = READY_DEG + [jump_deg, 0, 0, 0, 0, 0]
    if accepted:
        robot.servo_send(goal)
        world.wait(1.0)
        assert world.fr5_deg[0] == pytest.approx(jump_deg, abs=0.05)
    else:
        with pytest.raises(DriverError, match="14"):
            robot.servo_send(goal)
        world.wait(0.1)
        assert robot.read().fault_sub == 23
        assert abs(world.fr5_deg[0]) < 0.01


def test_commands_sent_too_fast_pile_up_and_only_stop_clears_them():
    world = World(still())
    robot = SimFollower(world)
    robot.servo_start(0.008)
    for k in range(200):
        robot.servo_send(READY_DEG + [0.02 * k, 0, 0, 0, 0, 0])
        world.wait(0.004 * k)
    assert robot.read().queue_len > 80
    with pytest.raises(DriverError):
        robot.servo_end()
    robot.stop()
    robot.servo_end()
    before = world.fr5_deg[0]
    world.wait(world.clock() + 0.5)
    assert world.fr5_deg[0] - before < 0.2


# --- normal use ---------------------------------------------------------------------------------


def swing(deg: float) -> HandPath:
    a = READY_DEG + deg * np.array([1.0, -0.7, 0.8, 0.7, -0.6, 1.0])
    b = READY_DEG - deg * np.array([0.7, -0.4, 0.8, 0.7, -0.6, 1.0])
    return HandPath([0, 0.8, 3, 6, 8.5, 10], [READY_DEG, READY_DEG, a, b, READY_DEG, READY_DEG])


def test_follows_the_hand_within_all_limits():
    run = Run(swing(15), *SETTINGS).until(10)
    assert run.rows[-1]["reason"] == Reason.SHUTDOWN
    assert Reason.SHUTDOWN in run.reasons() and len(run.reasons()) == 1
    fr5, ur3 = np.array(run.fr5), np.array(run.ur3)
    assert np.ptp(fr5, axis=0).min() > 10
    assert np.abs(run.speed()).max() < 30 * 1.05
    assert np.abs(fr5[-60] - ur3[-60]).max() < 0.2  # they agree once the hand is at rest
    assert not run.world.touched
    lag = min(range(0, 60), key=lambda k: np.abs(fr5[100 + k : 1000] - ur3[100 : 1000 - k]).mean())
    assert lag * 8 < 180  # milliseconds, from the operator's hand to the FR5


def test_delay_from_command_to_motion_is_the_measured_one():
    run = Run(swing(15), *SETTINGS).until(10)
    sent = np.array([r["command_deg"] for r in run.rows])
    fr5 = np.array(run.fr5)
    lag = min(range(0, 20), key=lambda k: np.abs(fr5[100 + k : 1000] - sent[100 : 1000 - k]).mean())
    assert 36 <= lag * 8 <= 44  # FAIRINO's controller: 38 to 42 ms


def test_a_shaking_hand_is_smoothed():
    shaky = HandPath([0, 1], [READY_DEG, READY_DEG], tremor_deg=0.3)
    run = Run(shaky, *SETTINGS).until(4)
    ur3, fr5 = np.array(run.ur3)[200:], np.array(run.fr5)[200:]
    assert np.ptp(fr5, axis=0).max() < 0.6 * np.ptp(ur3, axis=0).max()


def test_picks_up_the_cube_and_puts_it_in_the_bowl():
    world = World(plan())
    rows = perform(load_config(None, SETTINGS), world)
    assert {r["reason"] for r in rows} == {Reason.NONE, Reason.RELEASED}
    assert np.linalg.norm((world.position("cube") - scene.BOWL_POSITION)[:2]) < 0.03
    assert world.position("cube")[2] > scene.CUBE_M / 2 + 0.003  # on the bowl's floor
    assert world.touched == {("cube", "left_finger"), ("cube", "right_finger")}


@pytest.mark.parametrize("joint", range(6))
def test_both_tools_turn_the_same_way(joint):
    """Equal signs for every joint, checked in space rather than in numbers."""
    fr5, ur3 = turns(joint)
    assert np.linalg.norm(ur3) > np.radians(5)
    np.testing.assert_allclose(fr5, ur3, atol=0.004)


def test_the_start_check_cannot_see_a_wrong_sign_on_a_joint_at_zero():
    """Why `calibrate` compares two poses: here the FR5 follows, but turns the wrong way."""
    fr5, ur3 = turns(0, "mapping.sign=[-1,1,1,1,1,1]", pose=READY_DEG)
    assert fr5 @ ur3 < -0.95 * np.linalg.norm(fr5) * np.linalg.norm(ur3)


def turns(joint: int, *settings: str, pose=READY_DEG + [20, 10, -10, 15, 10, 25]):
    """How the tools of FR5 and UR3 turn in space when the hand turns one joint by 6 degrees."""
    moved = np.array(pose)
    moved[joint] += 6
    run = Run(
        HandPath([0, 0.8, 2, 3], [pose, pose, moved, moved], 0),
        *SETTINGS,
        *settings,
        start_deg=pose,
    )
    data = run.world.data

    def frames() -> list[np.ndarray]:
        return [data.site(n).xmat.reshape(3, 3).copy() for n in ("fr5_flange", "ur3_tool")]

    before = frames()
    run.until(3)
    return [_rotation_vector(b @ a.T) for a, b in zip(before, frames(), strict=True)]


def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
    skew = (matrix - matrix.T) / 2
    axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    size = np.linalg.norm(axis)
    return axis / size * np.arcsin(size) if size else axis


def test_a_wrong_sign_is_refused_wherever_the_joint_is_not_near_zero():
    pose = READY_DEG + [20, 0, 0, 0, 0, 0]
    run = Run(still(pose), "mapping.sign=[-1,1,1,1,1,1]", start_deg=pose).until(1)
    assert run.reasons()[0] == Reason.MISALIGNED
    assert not run.follower.calls


# --- trouble ------------------------------------------------------------------------------------


def stops_smoothly(run: Run, reason: Reason, further_deg: float) -> None:
    """It stopped for this reason, without a jerk, within `further_deg` of where it was."""
    assert reason in run.reasons()
    index = next(k for k, r in enumerate(run.rows) if r["reason"] == reason)
    fr5 = np.array(run.fr5)
    assert np.abs(fr5[-1] - fr5[index]).max() < further_deg
    assert np.abs(run.speed()[-20:]).max() < 0.05
    slowing = np.abs(np.diff(run.speed()[index:], axis=0)).max() / 0.008
    assert slowing < 1.5 * run.config.motion.fault_decel_deg_s2


def test_ur3_cable_pulled_out_in_mid_motion():
    run = Run(swing(15), *SETTINGS)
    at(run, 2.0, lambda: setattr(run.world, "ur3_silent", True))
    run.until(4)
    stops_smoothly(run, Reason.LEADER_STALE, further_deg=4)
    assert run.loop.controller.state is State.FAULT
    assert run.follower.calls == ["servo_start", "servo_end"]


def test_ur3_protective_stop_in_mid_motion():
    run = Run(swing(15), *SETTINGS)
    at(run, 2.0, lambda: setattr(run.world, "ur3_ok", False))
    stops_smoothly(run.until(4), Reason.LEADER_FAULT, further_deg=4)


def test_pedal_released_in_mid_motion():
    run = Run(swing(15), *SETTINGS, hold=lambda now: 0.3 <= now < 2.0).until(4)
    stops_smoothly(run, Reason.RELEASED, further_deg=5)
    assert run.loop.controller.state is State.IDLE


def test_fr5_status_lost_in_mid_motion():
    run = Run(swing(15), *SETTINGS)
    at(run, 2.0, lambda: setattr(run.world, "fr5_silent", True))
    run.until(4)
    assert run.reasons()[-1] == Reason.FOLLOWER_STALE
    assert run.follower.calls == ["servo_start", "stop", "servo_end"]
    assert np.abs(run.speed()[-20:]).max() < 0.05


def test_fr5_disabled_on_the_pendant_in_mid_motion():
    run = Run(swing(15), *SETTINGS)
    at(run, 2.0, lambda: setattr(run.world.fr5, "enabled", False))
    run.until(3)
    assert run.reasons()[-1] in (Reason.FOLLOWER_NOT_READY, Reason.FOLLOWER_ERROR)
    assert not run.loop.controller.servo_on


@pytest.mark.parametrize(("stall_s", "stops"), [(0.02, False), (0.06, True)])
def test_control_computer_stalls_once(stall_s, stops):
    run = Run(swing(15), *SETTINGS)
    stalls = iter([stall_s])
    run.world.late = lambda: next(stalls, 0.0) if run.world.clock() > 2 else 0.0
    run.until(4)
    assert (Reason.DEADLINE in run.reasons()) == stops
    assert np.abs(run.speed()).max() < 60  # catching up never becomes a leap


def test_a_yank_on_the_ur3_does_not_reach_the_fr5():
    yank = READY_DEG + [40, 0, 0, 0, 0, 0]
    run = Run(HandPath([0, 1, 1.4, 3], [READY_DEG, READY_DEG, yank, yank]), *SETTINGS).until(3)
    assert np.abs(np.gradient(np.array(run.ur3)[:, 0], 0.008)).max() > 90  # the hand was fast
    stops_smoothly(run, Reason.LEADER_GAP, further_deg=6)
    assert np.abs(run.speed()).max() < 30 * 1.05


def into_the_table() -> HandPath:
    model = scene.build()
    above = reach(model, READY_DEG, np.array([-0.5, -0.3, 0.10]))
    below = reach(model, above, np.array([-0.5, -0.3, -0.10]))
    return HandPath([0, 0.8, 3, 5, 6], [READY_DEG, READY_DEG, above, below, below])


def test_pushing_into_the_table_is_caught():
    run = Run(into_the_table(), *SETTINGS).until(6)
    assert any("world" in pair for pair in run.world.touched)
    assert run.reasons()[0] in (Reason.FOLLOWER_FAULT, Reason.TRACKING, Reason.FOLLOWER_ERROR)
    assert not run.loop.controller.servo_on


def test_a_lowest_tool_height_prevents_the_crash():
    height = [
        "workspace.enabled=true",
        f"workspace.tool_offset_mm=[0, 0, {scene.TOOL_LENGTH_M * 1000:g}]",
        "workspace.min_mm=[-900, -900, 0]",
        "workspace.min_tool_height_mm=15",
    ]
    run = Run(into_the_table(), *SETTINGS, *height)
    lowest = [1.0]
    tool = run.world.data.site("fr5_tool")
    run.world.on_step = lambda: lowest.append(tool.xpos[2])
    run.until(6)
    assert run.reasons()[0] == Reason.WORKSPACE
    assert not run.world.touched
    assert 0.0145 < min(lowest) < 0.03
