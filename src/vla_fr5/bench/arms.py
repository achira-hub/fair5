"""Both arms, only read, for the tests in which nothing moves by itself."""

from __future__ import annotations

import time
from contextlib import ExitStack
from typing import Any

import numpy as np

from .. import drivers
from ..config import Config
from ..controller import Reason, State
from ..interfaces import Array, DriverError, Follower, Leader
from ..mapping import JointLimits
from ..messages import explain

NAMES = {"ur3": "UR3", "fr5": "FR5"}


OLD_S = 0.4
"""So much older than allowed, a picture is shown as old. Less would only make it flicker."""


class Arms:
    """Use as a context manager. `which`: only these are connected."""

    def __init__(self, config: Config, which: tuple[str, ...] = ("ur3", "fr5")) -> None:
        self.config, self._which = config, which
        self.leader: Leader | None = None
        self.follower: Follower | None = None
        self._times: dict[str, list[float]] = {name: [] for name in which}

    def __enter__(self) -> Arms:
        with ExitStack() as stack:
            if "ur3" in self._which:
                self.leader = drivers.make_leader(self.config)
                stack.callback(self.leader.close)
                self.leader.connect()
            if "fr5" in self._which:
                self.follower = drivers.make_follower(self.config, enable_motion=False)
                stack.callback(self.follower.close)
                self.follower.connect()
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stack.__exit__(*exc)

    def q_deg(self, arm: str) -> Array:
        """Where this arm is. Raises DriverError if that is not known now."""
        now = self.read()
        if why := now[arm]["problem"]:
            raise DriverError(f"the {NAMES[arm]} {why}")
        return now[arm]["q_deg"]

    def read(self) -> dict[str, dict[str, Any]]:
        """For each arm: joints, how old they are, and what is wrong, or an empty text."""
        out: dict[str, dict[str, Any]] = {}
        if self.leader:
            limit = self.config.safety.leader_max_age_s
            try:
                s = self.leader.read()
            except DriverError as e:
                out["ur3"] = _lost(e)
            else:
                bad = "" if s.ok else "is not running: a stop, or its brakes are closed"
                if s.emergency_stop:
                    bad = "is in emergency stop"
                out["ur3"] = self._describe("ur3", np.degrees(s.q_rad), s.t, limit, bad)
                out["ur3"] |= {"stop": s.emergency_stop}
        if self.follower:
            limit = self.config.safety.follower_max_age_s
            try:
                s = self.follower.read()
            except DriverError as e:
                out["fr5"] = _lost(e)
            else:
                bad = ""
                if s.emergency_stop:
                    bad = "is in emergency stop"
                elif s.safety_stop:
                    bad = "is stopped at its safety input"
                elif s.has_fault:
                    bad = f"reports a {'collision' if s.collision else 'fault'} "
                    bad += f"({s.fault_main}/{s.fault_sub})"
                out["fr5"] = self._describe("fr5", s.q_deg, s.t, limit, bad)
                out["fr5"] |= {"ready": s.ready, "stop": s.emergency_stop, "queue": s.queue_len}
        return out

    def _describe(self, arm: str, q: Array, t: float, limit_s: float, bad: str) -> dict[str, Any]:
        now, times = time.monotonic(), self._times[arm]
        if not times or times[-1] != t:
            times.append(t)
            while times and times[0] < now - 1:
                times.pop(0)
        if stale := now - t > limit_s:
            bad = "sends no new data"
        return {
            "q_deg": q.copy(), "age_s": now - t, "stale": stale, "problem": bad,
            "rate": sum(x > now - 1 for x in times),
        }  # fmt: skip

    def live(self, now: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """The same in the form that the page draws."""
        now = now or self.read()
        out: dict[str, Any] = {"arms": {}}
        for arm, values in now.items():
            out["arms"][arm] = {k: v for k, v in values.items() if k != "q_deg"}
            if values["q_deg"] is not None:
                out[arm] = values["q_deg"]
        return out


def _lost(e: DriverError) -> dict[str, Any]:
    return {"q_deg": None, "age_s": None, "stale": True, "problem": str(e), "rate": 0}


def session_live(
    config: Config, s: np.void, gripper: float, source: str = "UR3", limits: Any = None
) -> dict[str, Any]:
    """The state of the control process, in the form that the page draws. In a dry run, `fr5` is
    where the real one stands, and `follow` is where it would be."""
    now = time.monotonic()
    state, reason = State(int(s["state"])), Reason(int(s["reason"]))
    limits = limits or JointLimits.from_config(config.limits)
    hold, apart = bool(s["hold"]), False
    if state is State.FOLLOWING or reason is Reason.RELEASED:
        why = ""
    elif reason is Reason.MISALIGNED:
        # It was so when the pedal was pressed. What counts for the person is how it is now.
        off = np.abs(s["target_deg"] - s["follower_deg"]).max()
        apart = bool(off > config.safety.align_tolerance_deg)
        if source == "UR3":
            why = "The arms are not lined up." if apart else "The arms are lined up now."
        else:
            why = "The FR5 is not at the start yet." if apart else "The FR5 is at the start now."
        why += " The table shows which joints still have to turn." if apart else ""
    else:
        why = explain(
            reason, s["target_deg"], s["follower_deg"], limits, config.safety.align_tolerance_deg,
            source,  # type: ignore[arg-type]
        )  # fmt: skip
    out = {
        "target": s["target_deg"], "follow": s["follower_deg"], "fr5": s["actual_deg"],
        "state": state.name, "hold": hold, "dry": bool(s["dry_run"]),
        # A press that was refused never counts later. The person has to release first.
        "again": hold and state is State.IDLE, "apart": apart,
        "gripper": gripper, "late": int(s["missed"]), "age_ms": (now - s["follower_t"]) * 1000,
        "cycle": int(s["cycle"]), "t": s["t"],
        "why": why,
    }  # fmt: skip
    if source == "UR3":
        out["ur3"] = np.degrees(s["leader_rad"])
    # Without this, an old picture would look like an FR5 that stands still.
    if not now - s["follower_t"] < config.safety.follower_max_age_s + OLD_S:
        out["arms"] = {"fr5": {"problem": "sends no new data", "stale": True}}
    return out
