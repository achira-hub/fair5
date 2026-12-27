"""LeRobot's real policy server with a made-up model, in a process of its own.

    python tests/scripted_server.py PORT '{"delay_s": 0.1, ...}'

The model is a perfect student of one recorded movement: from the measured pose it finds how far the
arm has come, and answers with what the recording did next.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

JOINT_NAMES = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]
START_DEG = np.array([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
DISTANCE_DEG = 40.0
SPEED_DEG_S = 8.0
RAMP_S = 0.5
FPS = 30


def recorded(t: np.ndarray) -> np.ndarray:
    """The recorded command of J1 after `t` seconds, as an angle from the start: smooth ends."""
    fine = np.arange(0, DISTANCE_DEG / SPEED_DEG_S + 2 * RAMP_S, 0.001)
    end = DISTANCE_DEG / SPEED_DEG_S + RAMP_S
    speed = SPEED_DEG_S * np.clip(np.minimum(fine, end - fine) / RAMP_S, 0, 1)
    return np.interp(t, fine, np.cumsum(speed) * 0.001)


def progress(angle: float) -> float:
    """When the recording passed this angle."""
    fine = np.arange(0, DISTANCE_DEG / SPEED_DEG_S + RAMP_S, 0.001)
    return float(np.interp(angle, recorded(fine) + 1e-9 * fine, fine))


class Student:
    """What LeRobot's server needs from a model."""

    def __init__(
        self,
        delay_s: float = 0.0,
        steps: int = 50,
        lead_s: float = 0.03,
        robot: str = "mock",
        fps: float = FPS,
        cameras: dict[str, list[int]] | None = None,
        offset_deg: float = 0.0,
        gripper: float = 1.4,
        slow_after: int | None = None,
        crash_after: int | None = None,
        bad_after: int | None = None,
        rtc: bool = False,
        log: str | None = None,
    ) -> None:
        """`lead_s`: how far the commands were ahead of the measured pose in the recording."""
        from lerobot.inference import ExecutionMode, FeatureSpec, PolicyCapabilities

        self.delay_s, self.steps, self.lead_s, self.fps = delay_s, steps, lead_s, fps
        self.offset_deg, self.gripper = offset_deg, gripper
        self.slow_after, self.crash_after, self.bad_after = slow_after, crash_after, bad_after
        self.log, self.calls = log, 0
        self.units = f"{robot}-radians-gripper-1-open"
        joints = {"shape": (7,), "dtype": "float32", "names": tuple(JOINT_NAMES)}
        sizes = cameras or {"overhead": [480, 640], "wrist": [480, 640]}
        self.capabilities = PolicyCapabilities(
            modes=(ExecutionMode.CHUNK, *([ExecutionMode.RTC_GUIDED] if rtc else [])),
            rtc_horizon=10 if rtc else 0,
            prediction_steps=steps,
            execution_steps=steps,
            action_interval=1 / fps,
            features=(
                FeatureSpec("observation.state", semantics=self.units, **joints),
                *(
                    FeatureSpec(
                        f"observation.images.{n}", (*s, 3), "uint8", kind="rgb", semantics=n
                    )
                    for n, s in sizes.items()
                ),
            ),
            action_feature=FeatureSpec("action", semantics=self.units, **joints),
        )

    def reset(self, *, full: bool = False) -> None:
        self._note({"reset": full})

    def predict(self, observation, *, mode, canonical_continuation=None, **_):
        import torch
        from lerobot.inference import ActionChunk, ActionProvenance

        self.calls += 1
        state = observation.features["observation.state"]
        angles = np.degrees(state[:6].astype(float))
        pictures = {k: int(v.max()) for k, v in observation.features.items() if v.ndim == 3}
        self._note(
            {
                "mode": str(mode.value),
                "task": observation.task,
                "state": state.tolist(),
                "pictures": pictures,
            }
        )
        time.sleep(self.delay_s)
        if self.slow_after and self.calls > self.slow_after:
            time.sleep(3)
        if self.crash_after and self.calls > self.crash_after:
            raise RuntimeError("out of memory (made up)")
        came = progress(angles[0] - START_DEG[0])
        t = came + self.lead_s + np.arange(self.steps) / self.fps
        answer = np.tile(np.append(np.radians(START_DEG), self.gripper), (self.steps, 1))
        answer[:, 0] = np.radians(START_DEG[0] + recorded(t))
        # With real-time chunking, a model goes on with what is planned already.
        if mode != "chunk" and canonical_continuation is not None:
            planned = np.asarray(canonical_continuation, float)
            t = progress(np.degrees(planned[-1, 0]) - START_DEG[0])
            t += np.arange(1, self.steps - len(planned) + 1) / self.fps
            answer[: len(planned)] = planned
            answer[len(planned) :, 0] = np.radians(START_DEG[0] + recorded(t))
        if self.bad_after and self.calls > self.bad_after:
            answer[:, 2] += np.radians(self.offset_deg)
        actions = torch.from_numpy(answer.astype(np.float32))
        return ActionChunk(
            None if mode == "chunk" else actions.clone(),
            actions,
            ActionProvenance(observation.capture_time, observation.task),
            self.steps,
            {"policy": self.delay_s},
        )

    def _note(self, values: dict) -> None:
        if self.log:
            with open(self.log, "a") as file:
                file.write(json.dumps(values) + "\n")


def main() -> None:
    from lerobot.remote_inference.server import PolicyServer, SessionWorker
    from lerobot.transport.zenoh import ZenohConfig, ZenohTransport

    where, options = sys.argv[1], json.loads(sys.argv[2])
    where = f"tcp/127.0.0.1:{where}" if where.isdigit() else where
    student = Student(**options)
    worker = SessionWorker(
        student,  # type: ignore[arg-type]
        deployment="fr5",
        artifact_identity="student",
        semantics=student.units,
        action_deadline_s=5,
    )
    transport = ZenohTransport(ZenohConfig(listen_endpoints=[where]))
    announce = transport.declare_token

    def and_tell(key):
        token = announce(key)
        print("ready", flush=True)
        return token

    transport.declare_token = and_tell
    PolicyServer(worker, transport).serve()


if __name__ == "__main__":
    main()
