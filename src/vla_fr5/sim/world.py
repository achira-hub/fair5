"""The physics world, and drivers that connect it to the unchanged control loop.

Time is simulated time, so runs repeat exactly and do not depend on the computer's speed. The FR5
part copies what was measured on FAIRINO's own controller software, firmware 3.8.3 (see
docs/SIMULATION.md). Where nothing could be measured, the constants say "estimate".
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import ArrayLike

from ..interfaces import (
    Array,
    Camera,
    DriverError,
    Follower,
    FollowerSample,
    Frame,
    Gripper,
    Leader,
    LeaderSample,
)
from .model import FR5_JOINTS, TIMESTEP_S, UR3_JOINTS, build

READY_DEG = np.array([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
CONTROLLER_PERIOD_S = 0.008  # both controllers send a new status every 8 ms

# Measured on FAIRINO's controller.
SERVO_DELAY_S = 0.032  # with one 8 ms command in progress, this gives the measured 40 ms
MAX_JUMP_DEG = 5.0  # a larger jump between commands is refused with error 14 and fault 1/23
QUEUE_SIZE = 255
FAULT_JUMP, FAULT_LIMIT = (1, 23), (1, 17)
ERROR_IN_FAULT, ERROR_DISABLED = 14, 101

# Estimates: FAIRINO does not publish them.
COLLISION_NM = np.array([40.0, 40.0, 40.0, 12.0, 12.0, 12.0])
UR3_ENCODER_STEP_RAD = 2e-5
STATUS_TRAVEL_S = (0.0005, 0.0020)  # network and SDK, shortest and longest


@dataclass
class HandPath:
    """Where the hand guides the UR3: joint poses at given times, joined by smooth moves."""

    times: Sequence[float]
    poses_deg: Sequence[ArrayLike]
    tremor_deg: float = 0.03

    def at(self, t: float) -> Array:
        times, poses = np.asarray(self.times, float), np.asarray(self.poses_deg, float)
        k = int(np.clip(np.searchsorted(times, t, side="right"), 1, len(times) - 1))
        x = np.clip((t - times[k - 1]) / (times[k] - times[k - 1]), 0, 1)
        x = 10 * x**3 - 15 * x**4 + 6 * x**5  # minimum jerk, the usual model of a human reach
        shake = np.sin(2 * np.pi * 9.0 * t + np.arange(6)) * self.tremor_deg
        return poses[k - 1] + x * (poses[k] - poses[k - 1]) + shake


@dataclass
class _Fr5Controller:
    """What the FR5's own controller does with the commands it receives."""

    position: Array
    enabled: bool = True
    fault: tuple[int, int] = (0, 0)
    collision: bool = False
    period_s: float = CONTROLLER_PERIOD_S
    queue: deque[Array] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self._start = self._goal = self.position.copy()
        self._progress = 1.0
        self._delay = deque([self.position.copy()] * round(SERVO_DELAY_S / TIMESTEP_S))

    @property
    def last_command(self) -> Array:
        return self.queue[-1] if self.queue else self._goal

    def advance(self) -> Array:
        """One physics step. Commands are carried out one after another, each over `period_s`."""
        if self._progress >= 1.0 - 1e-9 and self.queue:
            self._start, self._goal, self._progress = self._goal, self.queue.popleft(), 0.0
        if self._progress < 1.0:
            self._progress = min(1.0, self._progress + TIMESTEP_S / self.period_s)
            self.position = self._start + self._progress * (self._goal - self._start)
        self._delay.append(self.position.copy())
        return self._delay.popleft()

    def halt(self) -> None:
        self.queue.clear()
        self._start = self._goal = self.position.copy()
        self._progress = 1.0

    def fail(self, fault: tuple[int, int]) -> None:
        self.halt()
        self.fault = fault


class World:
    def __init__(self, hand: HandPath, start_deg: ArrayLike = READY_DEG, seed: int = 0) -> None:
        self.model = build()
        self.data = mujoco.MjData(self.model)
        self.hand = hand
        self.random = np.random.default_rng(seed)
        self.late: Callable[[], float] = lambda: 0.0
        """Extra delay of the control computer, asked once per cycle."""
        self.on_step: Callable[[], None] = lambda: None
        self.touched: set[tuple[str, str]] = set()
        """Every pair of parts that touched, except the resting objects."""

        def joints(names: list[str]) -> tuple[Array, Array]:
            ids = [self.model.joint(n) for n in names]
            return np.array([j.qposadr[0] for j in ids]), np.array([j.dofadr[0] for j in ids])

        self._fr5_q, self._fr5_v = joints(FR5_JOINTS)
        self._ur3_q, self._ur3_v = joints(UR3_JOINTS)
        self._scratch = mujoco.MjData(self.model)
        self.fr5 = _Fr5Controller(np.asarray(start_deg, float))
        self.gripper_goal = 1.0
        self.data.qpos[self._fr5_q] = np.radians(self.fr5.position)
        self.data.qpos[self._ur3_q] = np.radians(hand.at(0.0))
        self._move_hand()
        self._drive_fr5()
        mujoco.mj_forward(self.model, self.data)
        self._ur3_status: deque[tuple[float, float, Array]] = deque()
        self._fr5_status: deque[tuple[float, float, FollowerSample]] = deque()
        self._next_status = 0.0
        self.ur3_silent = self.fr5_silent = False
        self.ur3_ok = True
        for _ in range(100):  # let everything settle, before time zero of the hand's path
            self._advance()
        self._origin = self.data.time

    # --- time -----------------------------------------------------------------------------------

    def clock(self) -> float:
        return self.data.time - self._origin

    def wait(self, due: float) -> None:
        """Stands in for sleeping until `due`: the physics runs on meanwhile."""
        due += self.late()
        while self.clock() < due - TIMESTEP_S / 2:
            self._advance()
            self.on_step()

    def _advance(self) -> None:
        self._move_hand()
        self._drive_fr5()
        mujoco.mj_step(self.model, self.data)
        self._note_contacts()
        if self.data.time >= self._next_status:
            self._next_status += CONTROLLER_PERIOD_S
            self._send_status()

    # --- UR3 ------------------------------------------------------------------------------------

    def _move_hand(self) -> None:
        t = self.data.time - getattr(self, "_origin", self.data.time)
        self._scratch.qpos[self._ur3_q] = np.radians(self.hand.at(t))
        mujoco.mj_kinematics(self.model, self._scratch)
        tool = self.model.body("ur3_link6").id
        self.data.mocap_pos[0] = self._scratch.xpos[tool]
        self.data.mocap_quat[0] = self._scratch.xquat[tool]

    @property
    def ur3_deg(self) -> Array:
        return np.degrees(self.data.qpos[self._ur3_q])

    # --- FR5 ------------------------------------------------------------------------------------

    def _drive_fr5(self) -> None:
        goal = np.radians(self.fr5.advance())
        gain = self.model.actuator_gainprm[:6, 0]
        damping = -self.model.actuator_biasprm[:6, 2]
        before = getattr(self, "_fr5_goal", goal)
        speed = (goal - before) / TIMESTEP_S
        self._fr5_goal = goal
        passive = self.model.dof_damping[self._fr5_v]
        self.data.ctrl[:6] = goal + (damping + passive) / gain * speed
        self.data.ctrl[6:8] = -0.028 * (1.0 - self.gripper_goal)
        push = np.abs(self.data.qfrc_constraint[self._fr5_v])
        if (push > COLLISION_NM).any() and not self.fr5.collision:
            self.fr5.collision = True
            self.fr5.halt()

    @property
    def fr5_deg(self) -> Array:
        return np.degrees(self.data.qpos[self._fr5_q])

    # --- what the outside sees ------------------------------------------------------------------

    def _send_status(self) -> None:
        arrives = self.data.time + self.random.uniform(*STATUS_TRAVEL_S)
        q = np.round(self.data.qpos[self._ur3_q] / UR3_ENCODER_STEP_RAD) * UR3_ENCODER_STEP_RAD
        if not self.ur3_silent:
            self._ur3_status.append((arrives, self.data.time, q))
        if not self.fr5_silent:
            c = self.fr5
            sample = FollowerSample(
                self.fr5_deg.copy(),
                0.0,
                ready=c.enabled,
                fault_main=c.fault[0],
                fault_sub=c.fault[1],
                collision=c.collision,
                queue_len=len(c.queue),
            )
            self._fr5_status.append((arrives, self.data.time, sample))

    @staticmethod
    def _newest[T](messages: deque[tuple[float, float, T]], now: float) -> tuple[float, T]:
        while len(messages) > 1 and messages[1][0] <= now:
            messages.popleft()
        arrived, _, value = messages[0]
        return arrived, value

    def ur3_status(self) -> tuple[float, Array]:
        arrived, q = self._newest(self._ur3_status, self.data.time)
        return arrived - self._origin, q

    def fr5_status(self) -> tuple[float, FollowerSample]:
        arrived, sample = self._newest(self._fr5_status, self.data.time)
        return arrived - self._origin, sample

    def _note_contacts(self) -> None:
        for contact in self.data.contact:
            bodies = (self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2])
            pair = tuple(sorted(self.model.body(b).name for b in bodies))
            if any(name.startswith(("fr5", "ur3", "gripper", "left", "right")) for name in pair):
                self.touched.add(pair)

    def position(self, body: str) -> Array:
        return self.data.body(body).xpos.copy()


class SimLeader(Leader):
    def __init__(self, world: World) -> None:
        self._world = world

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def read(self) -> LeaderSample:
        t, q = self._world.ur3_status()
        return LeaderSample(q.copy(), t, self._world.ur3_ok)


class SimFollower(Follower):
    def __init__(self, world: World) -> None:
        self._world = world
        self.calls: list[str] = []
        self.sent: list[tuple[float, Array]] = []
        self.unreachable = False

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def joint_limits_deg(self) -> tuple[Array, Array]:
        limits = np.degrees(self._world.model.jnt_range[self._joint_ids()])
        return limits[:, 0], limits[:, 1]

    def _joint_ids(self) -> list[int]:
        return [self._world.model.joint(n).id for n in FR5_JOINTS]

    def read(self) -> FollowerSample:
        t, sample = self._world.fr5_status()
        return FollowerSample(**{**sample.__dict__, "t": t})

    def servo_start(self, period_s: float) -> None:
        self._reach("servo_start")
        self._world.fr5.period_s = period_s

    def servo_send(self, q_deg: Array) -> None:
        self._reach(None)
        robot = self._world.fr5
        if not robot.enabled:
            raise DriverError(f"error {ERROR_DISABLED}")
        low, high = self.joint_limits_deg()
        if robot.fault == (0, 0) and not robot.collision:
            if np.max(np.abs(q_deg - robot.last_command)) > MAX_JUMP_DEG:
                robot.fail(FAULT_JUMP)
            elif np.any(q_deg < low) or np.any(q_deg > high):
                robot.fail(FAULT_LIMIT)
        if robot.fault != (0, 0) or robot.collision:
            raise DriverError(f"error {ERROR_IN_FAULT}")
        if len(robot.queue) >= QUEUE_SIZE:
            raise DriverError("the command queue is full")
        robot.queue.append(q_deg.copy())
        self.sent.append((self._world.clock(), q_deg.copy()))

    def servo_end(self) -> None:
        self._reach("servo_end")
        if len(self._world.fr5.queue) > 1:
            raise DriverError("no answer: the controller waits until its queue is empty")

    def stop(self) -> None:
        self._reach("stop")
        self._world.fr5.halt()

    def _reach(self, call: str | None) -> None:
        if self.unreachable:
            raise DriverError("no answer from the FR5")
        if call:
            self.calls.append(call)


class SimGripper(Gripper):
    def __init__(self, world: World) -> None:
        self._world = world

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def command(self, opening: float) -> None:
        self._world.gripper_goal = float(np.clip(opening, 0, 1))

    def opening(self) -> float:
        q = self._world.data.qpos[self._world.model.joint("left").qposadr[0]]
        return float(np.clip(1 + q / 0.028, 0, 1))


class SimCamera(Camera):
    """Renders "overhead", "wrist" or "room" at the current moment."""

    def __init__(self, world: World, name: str, width: int = 640, height: int = 480) -> None:
        self._world, self._name = world, name
        self._size = height, width
        self._renderer: mujoco.Renderer | None = None
        self._index = 0

    def connect(self) -> None:
        self._renderer = mujoco.Renderer(self._world.model, *self._size)

    def read(self) -> Frame:
        if self._renderer is None:
            raise DriverError("the camera is not connected")
        self._renderer.update_scene(self._world.data, self._name)
        self._index += 1
        return Frame(self._renderer.render(), self._world.clock(), self._index)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
