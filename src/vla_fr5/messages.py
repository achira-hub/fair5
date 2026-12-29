"""Plain-language explanations for the operator."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .controller import Reason
from .interfaces import Array
from .mapping import JointLimits

_TEXT = {
    Reason.NONE: "",
    Reason.RELEASED: "Hold-to-run was released.",
    Reason.SHUTDOWN: "The program is closing.",
    Reason.LEADER_GAP: "The UR3 got too far ahead of the FR5. Release, line the arms up, and move "
    "more slowly.",
    Reason.TOOL_SPEED: "The tool would have moved too fast. Move more slowly.",
    Reason.WORKSPACE: "The tool reached the edge of the workspace.",
    Reason.NOT_WANTED: "Nothing asks for motion now, so the pedal does nothing.",
    Reason.NOT_WATCHED: "This program did not look at the FR5 for a second, so the FR5 stopped. "
    "Was its terminal paused, or is the computer too busy? Release the pedal, then hold it again.",
    Reason.MISALIGNED: "The arms are not lined up.",
    Reason.TARGET_OUTSIDE: "The UR3 pose is outside the FR5 joint limits.",
    Reason.FOLLOWER_OUTSIDE: "The FR5 is outside its allowed joint range. Move it back with its "
    "own pendant.",
    Reason.WORKSPACE_OUTSIDE: "The FR5 tool is outside the workspace box. Move it back with its "
    "own pendant.",
    Reason.FOLLOWER_NOT_READY: "The FR5 is not enabled, or is in the wrong mode. Set this on its "
    "own pendant.",
    Reason.FOLLOWER_BUSY: "The FR5 is moving, runs a program or updates its software. Stop it on "
    "its own pendant, wait until it stands still, then press again.",
    Reason.HELD_TOO_EARLY: "This press does not count, because the program did not see the pedal "
    "released before it. Release the pedal, then hold it again.",
    Reason.LEADER_STALE: "No fresh data from the UR3.",
    Reason.LEADER_FAULT: "The UR3 is stopped, or sent an invalid reading.",
    Reason.DEADLINE: "This computer could not keep up with the control rate.",
    Reason.SLEPT: "This computer was asleep. Switch off its automatic sleep before you go on.",
    Reason.FOLLOWER_STALE: "No fresh data from the FR5.",
    Reason.FOLLOWER_FAULT: "The FR5 reported a fault, a collision or an emergency stop.",
    Reason.FOLLOWER_ERROR: "A call to the FR5 failed.",
    Reason.TRACKING: "The FR5 is not where it was told to be. It may be blocked.",
    Reason.TOOL_OUTSIDE: "The tool is outside the workspace, although every command was inside. Is "
    "the FR5 pushed, or too heavily loaded? Move it back with its own pendant.",
    Reason.QUEUE: "Commands are piling up inside the FR5.",
    Reason.INTERNAL: "The final safety check rejected a command. This is a bug: please report it.",
}


_RECORDING = {
    Reason.LEADER_GAP: "The FR5 fell too far behind the recording. Repeat it more slowly "
    "(--speed).",
    Reason.MISALIGNED: "The FR5 is not where the recording goes on. Move it there with its own "
    "pendant.",
    Reason.TARGET_OUTSIDE: "The recording leaves the FR5 joint limits.",
    Reason.LEADER_STALE: "The recording could not be read in time.",
    Reason.LEADER_FAULT: "The recording holds an invalid value.",
}
_MODEL = {
    Reason.LEADER_GAP: "The model wanted to go too far away from where the FR5 is.",
    Reason.TARGET_OUTSIDE: "The FR5 stands outside its joint limits.",
    Reason.LEADER_STALE: "This program gave no fresh target to the control loop.",
    Reason.LEADER_FAULT: "The model or its connection failed.",
    Reason.NOT_WANTED: "No trial is running, so the pedal does nothing. Start the trial first.",
}
_INSTEAD: dict[str, dict[Reason, str]] = {"UR3": {}, "recording": _RECORDING, "model": _MODEL}


STILL_LOOSE = "The UR3 is still loose. Hold it until the program ends."
_FAULTS_OF_THE_FR5 = (
    Reason.DEADLINE, Reason.FOLLOWER_STALE, Reason.FOLLOWER_FAULT, Reason.FOLLOWER_ERROR,
    Reason.TRACKING, Reason.QUEUE, Reason.INTERNAL, Reason.SLEPT, Reason.TOOL_OUTSIDE,
)  # fmt: skip


def explain(
    reason: Reason,
    target_deg: Array,
    measured_deg: Array,
    limits: JointLimits,
    tolerance_deg: float,
    source: Literal["UR3", "recording", "model"] = "UR3",
) -> str:
    """The reason, followed by the joints concerned. `source` is what the FR5 follows."""
    lines = [_INSTEAD[source].get(reason) or _TEXT[reason]]
    apart = np.abs(target_deg - measured_deg)
    if reason is Reason.MISALIGNED:
        # The arms may have moved a little since the refusal. Then name the one that is worst.
        for i in np.flatnonzero(apart > min(tolerance_deg, apart.max() - 1e-9)):
            lines.append(
                f"  J{i + 1}: {source} gives {target_deg[i]:.1f}, FR5 is at {measured_deg[i]:.1f} "
                f"(difference {target_deg[i] - measured_deg[i]:+.1f}, allowed {tolerance_deg:g})"
            )
    elif reason in (Reason.TARGET_OUTSIDE, Reason.FOLLOWER_OUTSIDE):
        q = target_deg if reason is Reason.TARGET_OUTSIDE else measured_deg
        for i in np.flatnonzero(limits.outside(q)):
            line = f"  J{i + 1}: {q[i]:.1f}, allowed {limits.low[i]:g} to {limits.high[i]:g}"
            if reason is Reason.TARGET_OUTSIDE:
                for turn in (-360, 360):
                    if limits.low[i] <= q[i] + turn <= limits.high[i]:
                        line += ". Turn this UR3 joint back by one full turn"
            lines.append(line)
    elif reason in (Reason.LEADER_GAP, Reason.TRACKING):
        i = int(apart.argmax())
        lines.append(f"  The largest distance is at J{i + 1}: {apart[i]:.1f} degrees")
    if source == "UR3" and reason in _FAULTS_OF_THE_FR5:
        lines.append(STILL_LOOSE)
    return "\n".join(lines)
