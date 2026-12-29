"""The 125 Hz loop: read both arms, ask the controller, send to the FR5, publish a snapshot."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .clocks import SleepWatch
from .config import Config
from .controller import FollowController, Output, Reason, State
from .interfaces import Follower, FollowerSample, Leader, LeaderSample
from .kinematics import DEFAULT_GENERATION
from .mapping import JointLimits

log = logging.getLogger(__name__)

SNAPSHOT = np.dtype(
    [
        ("t", "f8"),
        ("cycle", "i8"),
        ("state", "i8"),
        ("reason", "i8"),
        ("dry_run", "i8"),
        ("hold", "i8"),
        ("servo_on", "i8"),
        ("command_valid", "i8"),  # 0 until the first command of the session has been sent
        ("command_t", "f8"),
        ("command_deg", "f8", 6),  # the last one really sent
        ("target_deg", "f8", 6),
        ("leader_t", "f8"),
        ("leader_rad", "f8", 6),
        ("progress_s", "f8"),  # of a replayed recording
        ("follower_t", "f8"),
        ("follower_deg", "f8", 6),
        ("actual_deg", "f8", 6),  # the same, except in a dry run: there the FR5 stands still
        ("emergency_stop", "i8"),  # the FR5 says that it was this kind of stop
        ("fault_main", "i8"),
        ("fault_sub", "i8"),
        ("queue_len", "i8"),
        ("lateness_s", "f8"),
        ("work_s", "f8"),
        ("missed", "i8"),
    ]
)


TRY_AGAIN_S = 0.5
"""How often to repeat the way out of servo mode, if the FR5 did not confirm it."""
LAST_TRIES_S = 4.0


def wait_until(due: float) -> None:
    """Sleep for most of the wait, then spin for the last half millisecond.

    ServoJ needs evenly spaced commands, and sleep alone can wake up late.
    """
    remaining = due - time.monotonic()
    if remaining > 0.0005:
        time.sleep(remaining - 0.0005)
    while time.monotonic() < due:
        pass


class ControlLoop:
    def __init__(
        self,
        config: Config,
        leader: Leader,
        follower: Follower,
        read_hold: Callable[[float], bool],
        publish: Callable[..., None] = lambda **_: None,
        dry_run: bool = True,
        clock: Callable[[], float] = time.monotonic,
        wait: Callable[[float], None] = wait_until,
        limits: JointLimits | None = None,
        generation: str = DEFAULT_GENERATION,
        held_too_early: Callable[[float], bool] = lambda _: False,
        watched: Callable[[float], bool] = lambda _: True,
        slept: Callable[[], float] | None = None,
    ) -> None:
        self.controller = FollowController(config, limits, generation)
        self._period = config.motion.period_s
        self._miss_s = config.safety.deadline_miss_s
        self._hard_s = config.safety.deadline_hard_s
        self._slept = slept or SleepWatch().slept
        self._leader, self._follower = leader, follower
        self._read_hold, self._publish = read_hold, publish
        self._held_too_early, self._watched = held_too_early, watched
        self._dry_run, self._clock, self._wait = dry_run, clock, wait
        self._in_servo = False
        self.leaving = False
        """The FR5 was told to leave servo mode, but has not confirmed it."""
        self._next_try = 0.0
        self._notes: list[tuple[str, Exception]] = []
        self._sent_deg = np.full(6, np.nan)
        self._command_t = 0.0
        self._missed = 0

    def run(
        self,
        should_stop: Callable[[], bool],
        should_reset: Callable[[], bool] = lambda: False,
    ) -> None:
        """Run until `should_stop`, then slow down, leave servo mode and return."""
        leader = self._leader.read()
        follower = self._follower.read()
        due = self._clock()
        cycle = 0
        try:
            while True:
                self._wait(due)
                started = self._clock()
                lateness = max(0.0, started - due)
                stop = should_stop()

                leader = self._read_leader(leader)
                follower = self._read_follower(follower)
                asked = should_reset()
                if self.leaving and (asked or self._clock() >= self._next_try):
                    self._leave_servo(abort=True)
                if asked and not self.leaving:
                    self.controller.reset()
                if self._slept() > self._hard_s:
                    # Nobody knows what the FR5 did meanwhile. So this is a fault also at rest.
                    self.controller.fail(Reason.SLEPT)
                now = self._clock()
                if now - started > self._hard_s:  # it hung while it read the robots
                    lateness = max(lateness, now - started)
                hold, watched = self._hold(now), self._watched(now)
                out = self.controller.step(now, leader, follower, hold, lateness, stop, watched)
                entering = out.servo_on and not self._in_servo
                out = self._carry_out(out, now, leader, should_stop)
                self._leader.set_following(self.controller.state is State.FOLLOWING)

                cycle += 1
                self._missed += lateness > self._miss_s
                self._report(cycle, now, out, leader, follower, hold, lateness, started)
                self._write_notes()
                if stop and not out.servo_on:
                    return
                # After a delay, carry on from now. Never send a burst of commands to catch up.
                # Entering servo mode waits for the robot, but nothing is moving yet at that point.
                # The FR5 counts from its first command, and not from when this line is reached.
                if entering:
                    sent = self._command_t >= started  # not if it refused
                    due = (self._command_t if sent else self._clock()) + self._period
                elif lateness > self._period:
                    due = started + self._period
                else:
                    due += self._period
        finally:
            # Reached with servo mode still on only after an unexpected error.
            if self._in_servo:
                self._leave_servo(abort=True)
            end = self._clock() + LAST_TRIES_S
            while self.leaving and self._clock() < end:
                self._wait(self._clock() + 0.2)
                self._leave_servo(abort=True)
            self._write_notes()

    def _note(self, what: str, error: Exception) -> None:
        """Errors are written down only after the FR5 got its stop command. Writing can take long,
        for example when the terminal is paused."""
        self._notes.append((what, error))

    def _write_notes(self) -> None:
        notes, self._notes = self._notes, []
        for what, error in notes:
            log.error(what, exc_info=error)

    def _read_leader(self, last: LeaderSample) -> LeaderSample:
        try:
            return self._leader.read()
        except Exception as e:
            if last.ok:
                self._note("reading the leader failed", e)
            return replace(last, ok=False)

    def _read_follower(self, last: FollowerSample) -> FollowerSample:
        try:
            return self._follower.read()
        except Exception as e:
            if np.isfinite(last.t):  # note the first failure, not 125 a second
                self._note("reading the follower failed", e)
            if self._in_servo:
                self.controller.fail(Reason.FOLLOWER_ERROR)
            return replace(last, t=float("-inf"))

    def _hold(self, now: float) -> bool:
        try:
            return self._read_hold(now)
        except Exception:  # cannot tell, so treat it as released
            return False

    def _carry_out(
        self, out: Output, now: float, leader: LeaderSample, should_stop: Callable[[], bool]
    ) -> Output:
        if not out.servo_on:
            if self._in_servo:
                self._leave_servo(abort=out.abort or out.reason >= Reason.FOLLOWER_STALE)
            return out
        try:
            if not self._in_servo:
                # Set first: if the call fails halfway, the robot may already be in servo mode.
                self._in_servo = True
                self._follower.servo_start(self._period)
                # Entering servo mode can take long. Everything must still be as it was.
                leader, follower = self._read_leader(leader), self._follower.read()
                problem = self.controller.problem_before_the_first_command(
                    self._clock(), leader, follower
                )
                if problem is not Reason.NONE:
                    return self._give_up(out, problem)
                # The foot comes last, right before the command.
                if should_stop():
                    return self._never_mind(out, Reason.SHUTDOWN)
                if not leader.wanted:
                    return self._never_mind(out, Reason.NOT_WANTED)
                if not self._hold(self._clock()):
                    return self._never_mind(out, Reason.RELEASED)
                if not self._watched(self._clock()):
                    return self._never_mind(out, Reason.NOT_WATCHED)
                # The hand may have gone on. What was allowed to start may be far away by now.
                out, refusal = self.controller.may_still_start(out, leader, follower)
                if refusal is not Reason.NONE:
                    return self._never_mind(out, refusal)
            elif self._clock() - now > self._hard_s:
                # It hung after it had looked at the clock. This position is old, and the FR5 may
                # stand somewhere else by now.
                return self._give_up(out, Reason.DEADLINE)
            if self._slept() > self._hard_s:
                return self._give_up(out, Reason.SLEPT)
            self._follower.servo_send(out.command_deg)
            self._sent_deg = out.command_deg
            self._command_t = self._clock()
            return out
        except Exception as e:
            self._note("sending to the follower failed", e)
            return self._give_up(out, Reason.FOLLOWER_ERROR)

    def _give_up(self, out: Output, reason: Reason) -> Output:
        self.controller.fail(reason)
        self._leave_servo(abort=True)
        return replace(
            out, state=self.controller.state, reason=self.controller.reason, servo_on=False
        )

    def _never_mind(self, out: Output, reason: Reason) -> Output:
        """Nobody wants the motion any more, and nothing was sent yet. This is no fault."""
        self.controller.never_mind(reason)
        self._leave_servo(abort=False)  # makes it a fault if the FR5 does not confirm
        return replace(
            out, state=self.controller.state, reason=self.controller.reason, servo_on=False
        )

    def _leave_servo(self, abort: bool) -> None:
        """Leave servo mode. After a fault, stop the arm first.

        The FR5 keeps carrying out queued commands, and refuses to leave servo mode until the queue
        is empty. Only the stop command clears the queue.

        If the FR5 does not confirm it, `run` calls this again until it does.
        """
        again, self.leaving = self.leaving, True
        self._in_servo = False
        stopped = not abort or self._try("the stop command", self._follower.stop, again)
        # On a dead line every call waits for its time limit, so a repeated one asks only once.
        if stopped or not again:
            self.leaving = not self._try("leaving servo mode", self._follower.servo_end, again)
        if self.leaving:
            self.controller.fail(Reason.FOLLOWER_ERROR)
            if not abort:
                self._try("the stop command", self._follower.stop, again)
        self._next_try = self._clock() + TRY_AGAIN_S

    def _try(self, what: str, action: Callable[[], None], quietly: bool) -> bool:
        try:
            action()
            return True
        except Exception as e:
            if not quietly:
                self._note(f"{what} failed: IF THE FR5 STILL MOVES, USE THE EMERGENCY STOP", e)
            return False

    def _report(
        self,
        cycle: int,
        now: float,
        out: Output,
        leader: LeaderSample,
        follower: FollowerSample,
        hold: bool,
        lateness: float,
        started: float,
    ) -> None:
        # Only told, never acted on: the controller sees such a pedal as released.
        ignored = self.controller.state is State.IDLE and self._held_too_early(now)
        self._publish(
            t=now,
            cycle=cycle,
            state=self.controller.state,
            reason=Reason.HELD_TOO_EARLY if ignored else self.controller.reason,
            dry_run=self._dry_run,
            hold=hold,
            servo_on=out.servo_on,
            command_valid=self._command_t > 0,
            command_t=self._command_t,
            command_deg=self._sent_deg,
            target_deg=out.target_deg,
            leader_t=leader.t,
            leader_rad=leader.q_rad,
            progress_s=leader.progress_s,
            follower_t=follower.t,
            follower_deg=follower.q_deg,
            actual_deg=follower.q_deg if follower.actual_deg is None else follower.actual_deg,
            emergency_stop=follower.emergency_stop,
            fault_main=follower.fault_main,
            fault_sub=follower.fault_sub,
            queue_len=follower.queue_len,
            lateness_s=lateness,
            work_s=self._clock() - started,
            missed=self._missed,
        )
