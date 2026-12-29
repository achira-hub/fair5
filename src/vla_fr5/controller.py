"""The safety logic: decides, once per cycle, what the FR5 may do.

This file does no input or output and never looks at a clock. Everything it needs is passed to
`step`, so every rule can be tested exactly.

    IDLE       Not in servo mode. The FR5 holds its position by itself.
    FOLLOWING  Copying the leader, while hold-to-run is held.
    STOPPING   Slowing down, then holding still for a moment before leaving servo mode.
    FAULT      Something went wrong. Stays here until `reset`.

Two kinds of stop:

  * The FR5 is healthy, but the operator or the UR3 is not: slow down smoothly.
  * The FR5 itself is in doubt (fault, lost data, not following), or this computer stood still for
    so long that the FR5 has stopped by itself: leave servo mode at once, without another position.

Before every step, the whole way of braking from there is checked, for both kinds of braking. A step
is taken only if the FR5 could stop from it inside the workspace and below the speed limit of the
tool. So wherever it is, it can always stop within the limits.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np

from .config import Config
from .interfaces import Array, FollowerSample, LeaderSample
from .kinematics import DEFAULT_GENERATION, Workspace
from .mapping import JointLimits, JointMapping
from .trajectory import LowPass, MotionLimiter

TOOL_SPEED_AIM = 0.93
"""The FR5 follows with at most this share of the tool's speed limit. The rest is for the small
changes of speed along a curve, so that the limit itself is never passed."""
STILL_THERE_DEG = 0.5
"""So far the FR5 may be from the first command. More than its readings tremble at rest."""
REST_INSIDE_DEG = 0.1
REST_INSIDE_MM = 0.5
"""The FR5 comes to rest this far inside its limits. Its reading trembles a little, and exactly at a
limit every second press would be refused."""
MEASURED_OUTSIDE_MM = 5.0
"""So far the measured tool may be outside the workspace. Every command is inside, and an arm that
follows is close to one of them. More than this means that it is pressed, sags or is held."""


class State(IntEnum):
    IDLE = 0
    FOLLOWING = 1
    STOPPING = 2
    FAULT = 3


class Reason(IntEnum):
    """Why the FR5 is not following, or refused to start."""

    NONE = 0
    # Normal stops: press again to continue.
    RELEASED = 1
    SHUTDOWN = 2
    LEADER_GAP = 3
    WORKSPACE = 4
    TOOL_SPEED = 5
    NOT_WANTED = 6
    NOT_WATCHED = 7
    # Refused to start.
    MISALIGNED = 10
    TARGET_OUTSIDE = 11
    FOLLOWER_OUTSIDE = 12
    WORKSPACE_OUTSIDE = 13
    FOLLOWER_NOT_READY = 14
    HELD_TOO_EARLY = 15
    FOLLOWER_BUSY = 16
    # Faults where the FR5 is healthy.
    LEADER_STALE = 20
    LEADER_FAULT = 21
    DEADLINE = 22
    # Faults where the FR5 is in doubt.
    FOLLOWER_STALE = 30
    FOLLOWER_FAULT = 31
    FOLLOWER_ERROR = 32
    TRACKING = 33
    QUEUE = 34
    INTERNAL = 35
    SLEPT = 36
    TOOL_OUTSIDE = 37


@dataclass(frozen=True)
class Output:
    state: State
    reason: Reason
    servo_on: bool
    """True when `command_deg` must be sent to the FR5 this cycle."""
    abort: bool
    """True when servo mode must be left at once, with a stop command."""
    command_deg: Array
    target_deg: Array
    """The mapped leader pose, before smoothing and limits."""


class FollowController:
    def __init__(
        self,
        config: Config,
        limits: JointLimits | None = None,
        generation: str = DEFAULT_GENERATION,
    ) -> None:
        self._motion = config.motion
        self._safety = config.safety
        self.mapping = JointMapping.from_config(config.mapping)
        self.limits = limits or JointLimits.from_config(config.limits)
        self.workspace = Workspace.from_config(config.workspace, generation)
        self._tool = self.workspace or Workspace(
            np.array(config.workspace.tool_offset_mm), np.full(3, -np.inf), np.full(3, np.inf),
            generation,
        )  # fmt: skip
        dt = config.motion.period_s
        self._smooth = LowPass(config.motion.smoothing_cutoff_hz, dt)
        self._limiter = MotionLimiter(
            config.motion.max_speed_deg_s,
            config.motion.max_accel_deg_s2,
            dt,
            self.limits.low,
            self.limits.high,
        )
        self._settle_cycles = round(config.motion.settle_s / dt)
        self.state = State.IDLE
        self.reason = Reason.NONE
        self._active = np.isin(np.arange(1, 7), config.motion.joints)
        self._start_deg = np.full(6, np.nan)
        self._command = np.full(6, np.nan)
        self._last_move = np.zeros(6)
        self._move_before = np.zeros(6)
        self._was_held = False
        self._stop_decel = config.motion.max_accel_deg_s2
        self._after_stop = State.IDLE
        self._settled = 0
        self._late: deque[float] = deque()
        self._goal_low, self._goal_high = self.limits.low, self.limits.high
        self._box = self._tool
        self._fence = self.workspace and self.workspace.larger(MEASURED_OUTSIDE_MM)

    def reset(self) -> bool:
        """Leave FAULT. Only while hold-to-run is released, so that a reset cannot start motion."""
        if self.state is State.FAULT and not self._was_held:
            self.state, self.reason = State.IDLE, Reason.NONE
            return True
        return False

    def fail(self, reason: Reason) -> None:
        """Report a failure seen outside `step`, such as an error from the FR5's SDK."""
        self.state, self.reason = State.FAULT, reason

    def never_mind(self, reason: Reason) -> None:
        """The start is called off before the first command. A new press may try again."""
        self.state, self.reason = State.IDLE, reason

    def step(
        self,
        now: float,
        leader: LeaderSample,
        follower: FollowerSample,
        hold: bool,
        lateness_s: float = 0.0,
        shutdown: bool = False,
        watched: bool = True,
    ) -> Output:
        """`watched`: the program that would end the session still looks at the FR5."""
        newly_pressed = hold and not self._was_held
        self._was_held = hold
        target = self._target(leader, follower)

        if self.state is State.IDLE and newly_pressed and not shutdown:
            refusal = self._why_not_start(now, leader, follower, target)
            if self._computer_hung(refusal, lateness_s):
                refusal = Reason.DEADLINE  # a computer that hangs just now is no time to begin
            if refusal is Reason.NONE and not watched:
                refusal = Reason.NOT_WATCHED
            self.reason = refusal
            if refusal is Reason.NONE:
                self._start(follower.q_deg, target)
        elif self.state in (State.FOLLOWING, State.STOPPING):
            doubt = self._follower_problem(now, follower, moving=True)
            if self._computer_hung(doubt, lateness_s):
                doubt = Reason.DEADLINE
            if doubt is not Reason.NONE:
                return self._abort(doubt, target)
            if lateness_s > self._motion.period_s:
                # The FR5 got no position for a whole period, so it has braked by itself, even when
                # only one command was 9 ms late. Both ways to go on give about the same jerk (see
                # "late" in docs/SIMULATION.md). Beginning again from a standstill is the careful
                # one: nobody knows how fast the arm still is, and the pedal may be released.
                self._limiter.halt()
                self._last_move = np.zeros(6)
            if self.state is State.FOLLOWING:
                self._follow(now, leader, target, hold, lateness_s, shutdown, watched)
            else:
                self._keep_stopping()
            if self.servo_on and not self._command_is_safe():
                return self._abort(Reason.INTERNAL, target)
        return self._output(target)

    def _computer_hung(self, found: Reason, lateness_s: float) -> bool:
        """Then this computer is to blame, also for data that has become old in the meantime."""
        innocent = found in (Reason.NONE, Reason.LEADER_STALE, Reason.FOLLOWER_STALE)
        return innocent and lateness_s > self._safety.deadline_hard_s

    def _target(self, leader: LeaderSample, follower: FollowerSample) -> Array:
        """The mapped leader pose. A joint that does not take part stays where the FR5 started."""
        held = self._start_deg if self.servo_on else follower.q_deg
        return np.where(self._active, self.mapping.to_follower_deg(leader.q_rad), held)

    @property
    def servo_on(self) -> bool:
        return self.state in (State.FOLLOWING, State.STOPPING)

    # --- starting -------------------------------------------------------------------------------

    def _why_not_start(
        self, now: float, leader: LeaderSample, follower: FollowerSample, target: Array
    ) -> Reason:
        problem = self._follower_problem(now, follower, moving=False)
        if problem is Reason.NONE:
            problem = self._leader_problem(now, leader)
        if problem is not Reason.NONE:
            return problem
        if not leader.wanted:
            return Reason.NOT_WANTED
        return self._why_not_from_here(follower, target)

    def _why_not_from_here(self, follower: FollowerSample, target: Array) -> Reason:
        """What depends only on where both arms stand."""
        if (self.limits.outside(target) & self._active).any():
            return Reason.TARGET_OUTSIDE
        if self.limits.outside(follower.q_deg).any():
            return Reason.FOLLOWER_OUTSIDE
        if np.max(np.abs(target - follower.q_deg)) > self._safety.align_tolerance_deg:
            return Reason.MISALIGNED
        if self.workspace and not self.workspace.contains(follower.q_deg):
            return Reason.WORKSPACE_OUTSIDE
        return Reason.NONE

    def _start(self, measured: Array, target: Array) -> None:
        # The first command is where the FR5 already is, so entering servo mode cannot make it
        # jump. The limiter then closes the remaining few degrees.
        self._limiter.reset(measured)
        self._smooth.reset(target)
        self._start_deg = measured.copy()
        self._command = measured.copy()
        self._last_move = np.zeros(6)
        # Not further inside than the FR5 stands already: it must not move by itself.
        self._goal_low = np.minimum(self.limits.low + REST_INSIDE_DEG, measured)
        self._goal_high = np.maximum(self.limits.high - REST_INSIDE_DEG, measured)
        self._box = self._tool.smaller(REST_INSIDE_MM, self._tool.tool_point(measured))
        self._late.clear()
        self.state = State.FOLLOWING

    # --- following ------------------------------------------------------------------------------

    def _follow(
        self,
        now: float,
        leader: LeaderSample,
        target: Array,
        hold: bool,
        lateness_s: float,
        shutdown: bool,
        watched: bool,
    ) -> None:
        fault = self._leader_problem(now, leader)
        if fault is Reason.NONE and self._deadlines_missed(now, lateness_s):
            fault = Reason.DEADLINE
        if fault is not Reason.NONE:
            self._begin_stop(fault, State.FAULT, self._motion.fault_decel_deg_s2)
        elif shutdown:
            self._begin_stop(Reason.SHUTDOWN)
        elif not hold:
            self._begin_stop(Reason.RELEASED)
        elif not leader.wanted:
            self._begin_stop(Reason.NOT_WANTED)
        elif not watched:
            self._begin_stop(Reason.NOT_WATCHED)
        elif np.max(np.abs(target - self._command)) > self._safety.max_leader_gap_deg:
            self._begin_stop(Reason.LEADER_GAP)
        else:
            # The target is clamped before the limiter, not only after it. The arm then slows down
            # as it nears a joint limit instead of stopping dead there.
            goal = np.clip(self._smooth.update(target), self._goal_low, self._goal_high)
            before = self._limiter.position, self._limiter.velocity
            self._set_command(self._limiter.follow(goal))
            # The joints together can move the tool much faster than each one alone. Then all of
            # them slow down alike, and the FR5 falls behind the hand, as at the joint speed limit.
            aim = TOOL_SPEED_AIM * self._motion.max_tool_speed_mm_s
            if (speed := self._tool_speed()) > aim:
                self._undo_command(before)
                self._set_command(self._limiter.follow(goal, aim / speed))
            problem = self._problem_on_the_way_to_rest()
            if problem is not Reason.NONE:
                # Undo this step and brake instead. The previous step was only taken because the
                # whole way of braking from it was checked.
                self._undo_command(before)
                self._begin_stop(problem)

    def _tool_speed(self) -> float:
        """In mm/s, of the step that `_command` has just made."""
        here, there = (
            self._tool.tool_point(q) for q in (self._command - self._last_move, self._command)
        )
        return float(np.linalg.norm(there - here)) / self._motion.period_s

    def _problem_on_the_way_to_rest(self) -> Reason:
        """Looks at this step and at every step of braking after it, gentle and hard."""
        before = self._command - self._last_move
        most = self._motion.max_tool_speed_mm_s * self._motion.period_s
        for decel in {self._motion.max_accel_deg_s2, self._motion.fault_decel_deg_s2}:
            path = np.vstack([before, self._limiter.braking_path(decel)])
            points = self._tool.tool_points(path)
            if not self._box.holds(points[1:]):
                return Reason.WORKSPACE
            if np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) > most:
                return Reason.TOOL_SPEED
        return Reason.NONE

    # --- stopping -------------------------------------------------------------------------------

    def _begin_stop(
        self, reason: Reason, after: State = State.IDLE, decel: float | None = None
    ) -> None:
        self.state, self.reason = State.STOPPING, reason
        self._after_stop = after
        self._stop_decel = decel or self._motion.max_accel_deg_s2
        self._settled = 0
        self._keep_stopping()

    def _keep_stopping(self) -> None:
        if self._limiter.stopped:
            self._settled += 1
            if self._settled > self._settle_cycles:
                self.state = self._after_stop
                return
        self._set_command(self._limiter.brake(self._stop_decel))

    def _abort(self, reason: Reason, target: Array) -> Output:
        self.fail(reason)
        return self._output(target, abort=True)

    # --- checks ---------------------------------------------------------------------------------

    def _leader_problem(self, now: float, leader: LeaderSample) -> Reason:
        # Written as "not (good)" so that a NaN age or angle counts as a problem, and so does a time
        # in the future: with that, old data would look new for as long as it lies ahead. All joints
        # count, also those that do not take part: a reading that is partly wrong is not trusted.
        if not leader.ok or not np.isfinite(leader.q_rad).all():
            return Reason.LEADER_FAULT
        if not (0 <= now - leader.t <= self._safety.leader_max_age_s):
            return Reason.LEADER_STALE
        return Reason.NONE

    def _follower_problem(self, now: float, follower: FollowerSample, moving: bool) -> Reason:
        if follower.has_fault or not np.isfinite(follower.q_deg).all():
            return Reason.FOLLOWER_FAULT
        if not follower.ready:
            return Reason.FOLLOWER_NOT_READY
        if not (0 <= now - follower.t <= self._safety.follower_max_age_s):
            return Reason.FOLLOWER_STALE
        # Commands left over from a crashed program would run first, so none at all may wait then.
        if follower.queue_len > (self._safety.max_servo_queue if moving else 0):
            return Reason.QUEUE
        # Servo mode itself looks like a running program to the FR5, so only before it.
        if follower.busy and not moving:
            return Reason.FOLLOWER_BUSY
        if moving:
            error = np.max(np.abs(self._command - follower.q_deg))
            if not (error <= self._safety.max_tracking_error_deg):
                return Reason.TRACKING
            # The tolerance of the joints is wide. With the arm stretched out, 5 degrees are 80 mm.
            if self._fence and not self._fence.contains(follower.q_deg):
                return Reason.TOOL_OUTSIDE
        return Reason.NONE

    def problem_before_the_first_command(
        self, now: float, leader: LeaderSample, follower: FollowerSample
    ) -> Reason:
        """The FR5 has just entered servo mode, which can take long. It must still stand where the
        first command is, and what it will follow must still be there."""
        problem = self._follower_problem(now, follower, moving=True)
        if problem is Reason.NONE:
            problem = self._leader_problem(now, leader)
        if problem is not Reason.NONE:
            return problem
        if follower.queue_len > 0:  # this program has not sent any yet
            return Reason.QUEUE
        if not np.max(np.abs(follower.q_deg - self._command)) <= STILL_THERE_DEG:
            return Reason.TRACKING
        return Reason.NONE

    def may_still_start(
        self, out: Output, leader: LeaderSample, follower: FollowerSample
    ) -> tuple[Output, Reason]:
        """The same questions as at the press, asked again right before the first command, and the
        output with where the leader points now."""
        target = self._target(leader, follower)
        return replace(out, target_deg=target), self._why_not_from_here(follower, target)

    def _deadlines_missed(self, now: float, lateness_s: float) -> bool:
        if lateness_s > self._safety.deadline_miss_s:
            self._late.append(now)
        while self._late and now - self._late[0] > 1.0:
            self._late.popleft()
        return len(self._late) > self._safety.deadline_max_misses

    def _command_is_safe(self) -> bool:
        """Last check before sending. It repeats the limits on purpose, without using the limiter's
        own numbers, so that one mistake there cannot reach the robot."""
        dt, slack = self._motion.period_s, 1e-6
        change = np.abs(self._last_move - self._move_before)
        tool = self._tool.tool_point(self._command)
        return bool(
            np.isfinite(self._command).all()
            and np.all(self._command >= self.limits.low - slack)
            and np.all(self._command <= self.limits.high + slack)
            and np.all(np.abs(self._last_move) <= self._motion.max_speed_deg_s * dt + slack)
            and np.all(change <= self._motion.fault_decel_deg_s2 * dt**2 + slack)
            and np.all(self._active | (np.abs(self._command - self._start_deg) <= slack))
            and self._tool.holds(tool)
            and self._tool_speed() <= self._motion.max_tool_speed_mm_s + 0.1
        )

    # --- small helpers --------------------------------------------------------------------------

    def _set_command(self, command: Array) -> None:
        self._move_before = self._last_move
        self._last_move = command - self._command
        self._command = command

    def _undo_command(self, before: tuple[Array, Array]) -> None:
        self._command = self._command - self._last_move
        self._last_move = self._move_before
        self._limiter.position, self._limiter.velocity = before

    def _output(self, target: Array, abort: bool = False) -> Output:
        return Output(
            state=self.state,
            reason=self.reason,
            servo_on=self.servo_on,
            abort=abort,
            command_deg=self._command.copy(),
            target_deg=target,
        )
