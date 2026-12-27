"""Runs the control loop in its own process, so that nothing else can delay it.

The hold-to-run pedal is read here too. A busy or frozen main process can then neither stop the FR5
by accident nor keep it moving after the pedal is released. The UR3's freedrive lives here for the
same reason: it needs a sign of life every 0.2 seconds, or the UR3 brakes with a protective stop.
"""

from __future__ import annotations

import gc
import logging
import logging.handlers
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

import numpy as np

from . import drivers
from .config import Config, ConfigError
from .interfaces import Array, Button, Device, DriverError, Follower, Leader
from .kinematics import DEFAULT_GENERATION, identify
from .loop import SNAPSHOT, ControlLoop
from .mapping import JointLimits
from .pedal import read_pedal
from .shared import SharedRecord
from .targets import TARGET, TargetLeader
from .worker import Worker

halt: Any = None
"""A shared number, or None. If another process sets it to 1, every control process that was started
from here stops in order, also while this process itself hangs. See web/jobs.py."""


class ControlProcess:
    """Use as a context manager. Leaving it always ends servo mode."""

    def __init__(
        self, config: Config, enable_motion: bool, guide_period_s: float | None = None
    ) -> None:
        """With `guide_period_s`, this process gives the targets with `send_target`, instead of a
        UR3. The FR5 glides to each new one in that time."""
        if enable_motion:  # the last door, also for a script that does not use the commands
            drivers.check_motion_lock(config, True)
            drivers.check_motion_setup(config)
        tested = None
        if enable_motion and not drivers.is_mock(config.follower.driver):
            from . import gate  # it knows the tests, and those use this module

            tested = gate.tested_robots()
        # "spawn" starts clean. "fork" would copy camera and encoder threads in a broken state.
        ctx = mp.get_context("spawn")
        self._snapshot = SharedRecord(ctx, SNAPSHOT)
        self._targets = SharedRecord(ctx, TARGET) if guide_period_s else None
        # Plain shared numbers. An Event has a lock inside, which a crashed process could keep.
        self._stop = ctx.RawValue("b", 0)
        self._resets = ctx.RawValue("i", 0)
        self._errors = ctx.SimpleQueue()
        self._details = ctx.SimpleQueue()
        self._error: str | None = None
        self.details: dict[str, str] = {}
        """Models and versions of both arms, and the generation of the FR5 (V5.0 or V6.0), whose
        links differ in length. Known once connected."""
        self._process = ctx.Process(
            target=_run,
            name="control",
            daemon=True,
            args=(
                config,
                enable_motion,
                tested,
                self._snapshot,
                self._targets,
                guide_period_s,
                self._stop,
                halt,
                self._resets,
                self._errors,
                self._details,
            ),
        )

    def __enter__(self) -> ControlProcess:
        self._process.start()
        deadline = time.monotonic() + 15
        try:
            while self.snapshot() is None:
                if not self._process.is_alive() or time.monotonic() > deadline:
                    self._process.join(timeout=0.5)  # its message may arrive a little later
                    raise DriverError(self.error() or "the control process did not start")
                time.sleep(0.01)
            self.details = self._details.get()
        except BaseException:  # includes Ctrl+C during start-up
            self.close()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def alive(self) -> bool:
        return self._process.is_alive()

    def snapshot(self) -> np.void | None:
        return self._snapshot.read()

    def send_target(self, q_rad: Array, go: bool, ok: bool = True) -> None:
        """Where the FR5 should go. Must be repeated at least every 0.1 s, or the FR5 stops. Without
        `go` it brakes, and then moves only after a new press."""
        if self._targets is None:
            raise RuntimeError("this control process follows a UR3")
        self._targets.write(t=time.monotonic(), q_rad=q_rad, ok=ok, go=go)

    def reset_fault(self) -> None:
        self._resets.value += 1

    def error(self) -> str | None:
        """What went wrong in the control process, if it ended with an error."""
        if self._error is None and not self._errors.empty():
            self._error = self._errors.get()
        return self._error

    def close(self) -> None:
        self._stop.value = 1
        self._process.join(timeout=10)
        if self._process.is_alive():
            # SIGTERM is handled below and still ends servo mode. Kill is the last resort.
            self._process.terminate()
            self._process.join(timeout=3)
        if self._process.is_alive():
            self._process.kill()
            logging.error("the control process had to be killed: CHECK THE FR5 BEFORE GOING NEAR")
        elif self.details and self._error is None and (error := self.error()):
            logging.error("the control process: %s", error)


class HoldInput:
    """The pedal, read in a thread so that a slow driver cannot delay the control loop.

    A press counts only after the pedal was seen released. So a pedal that is stuck, or has
    something lying on it, cannot start motion when the program starts, nor when its signal comes
    back after an interruption.

    What counts is when the pedal itself last gave a sign of life. So a driver that hangs, or keeps
    giving its last value, looks like a released pedal after `max_age_s`.
    """

    def __init__(self, button: Button, max_age_s: float) -> None:
        self._button, self._max_age_s = button, max_age_s
        self._latest = (float("-inf"), False)
        self._was_released = False
        self.worker = Worker("hold input", 0.005, self._read)

    def _read(self) -> None:
        asked = time.monotonic()  # before the call, so that a slow answer counts as old
        sample = read_pedal(self._button)
        t = min(asked, sample.t)
        self._latest = (t, sample.pressed)
        if not sample.pressed and asked - t <= self._max_age_s:
            self._was_released = True

    def held(self, now: float) -> bool:
        t, pressed = self._latest
        if not now - t <= self._max_age_s:
            # Not only for later: `_read` may see a released pedal between this line and the next.
            self._was_released = False
            return False
        return pressed and self._was_released

    def too_early(self, now: float) -> bool:
        """The pedal is down, but does not count. The operator has to be told."""
        t, pressed = self._latest
        return pressed and not self._was_released and now - t <= self._max_age_s


def _details(device: Device) -> str:
    try:
        return device.details()
    except DriverError as e:
        return f"unknown: {e}"


def _check_robot(name: str, device: Leader | Follower, tested: dict[str, str]) -> None:
    """Somebody may have connected another robot since the tests, or changed its firmware."""
    version, before = device.version(), tested.get(name)
    if not version or version != before:
        raise DriverError(
            f"this {name} is not the one that was tested. Tested: {before or 'none'}. Connected: "
            f'{version or "unknown"}. Nothing has moved. Test again, from "Connections" on'
        )


def _log_without_waiting() -> Callable[[], None]:
    """Messages go to a thread that writes them. If the terminal is paused, writing waits for it,
    and the control loop must never do that. Returns how to finish."""
    messages: queue.SimpleQueue = queue.SimpleQueue()
    listener = logging.handlers.QueueListener(messages, logging.StreamHandler())
    logging.basicConfig(level=logging.WARNING, handlers=[logging.handlers.QueueHandler(messages)])
    listener.start()

    def finish() -> None:
        thread = threading.Thread(target=listener.stop, daemon=True)
        thread.start()
        thread.join(1)

    return finish


def _run(
    config, enable_motion, tested, snapshot, targets, guide_period_s, stop, halt, resets, errors,
    details,
) -> None:  # fmt: skip
    """`tested`: the robots that may move, by their versions. None if nothing real can move."""
    # Ctrl+C reaches every process in the terminal. The parent turns it into an orderly stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # The others mean "stop" too. Closing the terminal window sends SIGHUP to every process in it.
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(number, lambda *_: setattr(stop, "value", 1))
    # These would freeze this process, with servo mode still on. Ctrl+Z is a stop for the parent.
    for number in (signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU):
        signal.signal(number, signal.SIG_IGN)
    finish_logging = _log_without_waiting()
    # Not os.getppid(): if the parent died while this process was starting, that is already wrong.
    parent = getattr(mp.parent_process(), "pid", None)
    seen_resets = resets.value

    def should_stop() -> bool:
        # Also stop if the parent died, or if the pedal or freedrive was lost.
        lost = any(worker.error for worker in workers)
        halted = halt is not None and halt.value
        return bool(stop.value or halted) or os.getppid() != parent or lost

    def should_reset() -> bool:
        nonlocal seen_resets
        asked, seen_resets = resets.value != seen_resets, resets.value
        return asked

    told = False

    def tell(text: str) -> None:
        """The first reason counts. It goes out before the clean-up, which could hang."""
        nonlocal told
        if not told:
            told = True
            errors.put(text)

    try:
        if targets:
            leader = TargetLeader(targets, guide_period_s)
        else:
            leader = drivers.make_leader(config)
        freedrive = drivers.make_freedrive(config)
        follower = drivers.make_follower(config, enable_motion, lock_checked=True)  # by the parent
        button = drivers.make_hold_button(config)
        hold = HoldInput(button, config.safety.hold_max_age_s)
        workers = [Worker("freedrive", 0.04, freedrive.keep_alive), hold.worker]
        # Clean-up runs in the reverse order, also when a later step fails.
        ended = False

        def end_freedrive() -> None:
            nonlocal ended
            if not ended:
                ended = True
                freedrive.end()

        with ExitStack() as stack:
            # Both UR3 connections first: they freeze every Python thread for a moment, and the FR5
            # drops a client that stops reading.
            leader_details = ""
            for device in (leader, freedrive, button, follower):
                stack.callback(device.close)
                device.connect()
                if device is freedrive:  # connecting already starts a program on the UR3
                    stack.callback(end_freedrive)
                if device is leader:  # now, because this may freeze the threads as well
                    leader_details = _details(leader)
                    if not drivers.is_mock(config.leader.freedrive_driver):
                        kg = config.leader.payload_kg
                        if problem := drivers.weight_problem(leader.payload_kg(), kg):
                            raise DriverError(problem)
                    if tested is not None and leader.is_an_arm:
                        _check_robot("UR3", leader, tested)
            if tested is not None:
                _check_robot("FR5", follower, tested)
            generation, unknown = DEFAULT_GENERATION, ""
            try:
                generation = identify(follower.flange_mm)
            except (DriverError, ValueError) as e:
                if config.workspace.enabled:
                    raise
                unknown = str(e)
            details.put(
                {
                    "leader": leader_details, "follower": _details(follower),
                    "generation": "" if unknown else generation,
                }
            )  # fmt: skip
            limits = JointLimits.from_config(config.limits)
            if own := follower.joint_limits_deg():
                limits = limits.tightened(*own, config.limits.margin_deg)
            stack.callback(end_freedrive)  # before the FR5 is closed, which takes a moment
            freedrive.start()
            for worker in workers:
                stack.callback(worker.stop)
                worker.start()
            # Let the loop have its turn quickly when a thread is busy. Python's default is 5 ms.
            sys.setswitchinterval(0.0005)
            loop = ControlLoop(
                config,
                leader,
                follower,
                hold.held,
                snapshot.write,
                dry_run=not enable_motion,
                limits=limits,
                generation=generation,
                held_too_early=hold.too_early,
            )
            # Garbage collection can pause Python for many milliseconds.
            gc.collect()
            gc.freeze()
            gc.disable()
            loop.run(should_stop, should_reset)
            if loop.leaving:
                raise DriverError(
                    "the FR5 did not confirm that it left servo mode. CHECK IT BEFORE GOING NEAR, "
                    "and switch it off and on before you use it again."
                )
            for worker in workers:
                if worker.error:
                    tell(str(worker.error))
                    raise worker.error
    except (DriverError, ConfigError) as e:  # expected, so the message says all
        tell(str(e))
        sys.exit(1)
    except BaseException:
        tell(traceback.format_exc())
        raise
    finally:
        finish_logging()
