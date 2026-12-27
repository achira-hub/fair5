"""A trained model on another computer, reached through LeRobot's own policy client.

LeRobot's engine asks for the next prediction while the arm still moves, drops the steps that have
passed meanwhile, and refuses anything that is too old. This class only connects it.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .dataset_fields import JOINT_NAMES, units
from .interfaces import Array, DriverError, Model

log = logging.getLogger(__name__)
STATE = "observation.state"
PICTURES = "observation.images."
CONNECT_TIMEOUT_S = 8.0
LONGEST_PREDICTION_S = 5.0
"""pi0.5 and GR00T predict less than 2 s ahead."""
NO_ANSWER = """No model answers at {address}. Look at these, in this order:
  1. The output of `./vla serve` on the GPU computer must say "Policy server ready".
  2. The ssh command that it shows must still be running here, in a second terminal. If it ended
     by itself, look at what it says, and give the whole command again.
  3. The address of the model must be "private" in the settings. That is where the command leads.
Details: {why}"""
PRIVATE, PRIVATE_FOLDER = "private", ".vla-fr5"
"""The same folder as in the command that `./vla serve` gives for the tunnel."""
MODES = {"chunk": "chunk", "rtc": "rtc_guided"}


def endpoint(address: str) -> str:
    """Where to look for the model. A port of this computer can be taken by every user of it, who
    could then answer in place of the model. A file in a folder of your own cannot."""
    if address != PRIVATE:
        if address.startswith("tcp/"):
            log.warning("%s: every user of that computer could answer in its place", address)
        return address
    folder = Path.home() / PRIVATE_FOLDER
    folder.mkdir(mode=0o700, exist_ok=True)
    found = folder.stat()
    if found.st_uid != os.getuid() or found.st_mode & 0o077:
        raise DriverError(
            f"{folder} is open to other users, who could then answer in place of the model. Give: "
            f"chmod 700 {folder}"
        )
    return f"unixsock-stream/{folder / 'model'}"


class LeRobotModel(Model):
    def __init__(
        self,
        address: str,
        robot: str | None,
        fps: float,
        cameras: dict[str, tuple[int, int]],
        slower: int = 1,
        name: str = "fr5",
        mode: str = "chunk",
        look_again_s: float | None = None,
        longest_wait_s: float = 1.0,
        jpeg_quality: int | None = None,
    ) -> None:
        """`cameras` gives height and width. `look_again_s`: ask for the next prediction when this
        much of the last one is left. Without it, half of a prediction. `mode` is "chunk", or "rtc"
        if the server was started with --rtc."""
        if mode not in MODES:
            raise DriverError(f"model.options.mode must be chunk or rtc, not '{mode}'")
        self._address, self._robot, self._fps, self._cameras = address, robot, fps, cameras
        self._name, self._mode, self._look_again_s = name, MODES[mode], look_again_s
        self._slower = slower
        self._longest_wait_s, self._jpeg_quality = longest_wait_s, jpeg_quality
        self._client: Any = None
        self._engine: Any = None
        self._glide: Any = None
        self._wanted: list[str] = []
        self._behind = 0
        self.horizon_s = 0.0
        """How far ahead one prediction reaches."""

    # --- connecting -----------------------------------------------------------------------------

    def connect(self) -> None:
        self._endpoint = endpoint(self._address)
        logging.getLogger("lerobot").setLevel(logging.CRITICAL)  # `problem` tells what matters
        try:
            self._connect()
        except Exception as e:
            self.close()
            raise DriverError(
                NO_ANSWER.format(address=self._address, why=_first_line(e).split(" at /")[0])
                if isinstance(e, (ConnectionError, TimeoutError))
                else f"the model at {self._address} does not fit this robot: {_first_line(e)}"
            ) from e

    def _connect(self) -> None:
        from lerobot.inference import FeatureSpec, RemoteInferenceConfig
        from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
        from lerobot.utils.action_interpolator import ActionInterpolator

        semantics = units(self._robot) if self._robot else "any"
        config = RemoteInferenceConfig(
            endpoint=self._endpoint,
            deployment=self._name,
            mode=self._mode,
            semantics=semantics,
            action_starvation_grace_s=self._longest_wait_s,
            action_timeout_s=max(5.0, self._longest_wait_s),
            startup_timeout_s=max(10.0, self._longest_wait_s),
            handshake_timeout_s=CONNECT_TIMEOUT_S,
            encoding="jpeg" if self._jpeg_quality else "raw",
            jpeg_quality=self._jpeg_quality or 90,
        )
        self._client = client = RemoteClient.connect(config)
        offered = client.capabilities
        self.horizon_s = offered.execution_steps * offered.action_interval
        if not 0 < self.horizon_s <= LONGEST_PREDICTION_S:
            # Pictures may be as old as a prediction is long, so this must not come from outside.
            raise ValueError(
                f"it says that it predicts {self.horizon_s:g} s ahead. More than "
                f"{LONGEST_PREDICTION_S:g} s is not allowed"
            )
        if self._robot is None:
            semantics = client.descriptor["semantics"]
        client.config = replace(
            config,
            semantics=semantics,
            refill_seconds=self._look_again_s or self.horizon_s / 2,
            # A step may be as old as one prediction is long, plus one wait.
            max_observation_age_s=self.horizon_s * self._slower + self._longest_wait_s,
        )

        joints = {"shape": (7,), "dtype": "float32", "names": tuple(JOINT_NAMES)}
        mine = {STATE: FeatureSpec(STATE, semantics=semantics, **joints)}
        for camera, (height, width) in self._cameras.items():
            name = PICTURES + camera
            mine[name] = FeatureSpec(
                name, (height, width, 3), "uint8", kind="rgb", semantics=camera
            )
        self._wanted = [feature.name for feature in offered.features]
        if missing := [name for name in self._wanted if name not in mine]:
            raise ValueError(f"it needs {', '.join(missing)}, which this robot does not have")
        client.admit(
            features=tuple(mine[name] for name in self._wanted),
            action_feature=FeatureSpec("action", semantics=semantics, **joints),
            semantics=semantics,
            action_interval=1 / self._fps,
            mode=self._mode,
        )
        self._engine = RemoteInferenceEngine(client, client.config)
        self._glide = ActionInterpolator(multiplier=1)
        # LeRobot notes with every observation how many steps were played before it, and leaves out
        # the steps that were played after it. Count those that the FR5 has reached.
        note_steps = self._engine.runtime.anchor_observation

        def note_reached_steps(observation: Any) -> Any:
            noted = note_steps(observation)
            return replace(noted, action_cursor=max(0, noted.action_cursor - self._behind))

        self._engine.runtime.anchor_observation = note_reached_steps
        self._engine.start()

    def close(self) -> None:
        if self._engine is not None:
            self._engine.stop()  # closes the client too
        elif self._client is not None:
            self._client.close()
        self._engine = self._client = None

    # --- predicting -----------------------------------------------------------------------------

    def start(self, task: str) -> None:
        if self._engine.failed:
            return  # `problem` says why
        self._engine.reset()
        self._glide.reset()
        self._engine.set_task(task)
        self._engine.resume()

    def pause(self) -> None:
        if self._engine is not None and not self._engine.failed:
            self._engine.pause()

    def step(self, seen: dict[str, NDArray], t: float, behind: int = 0) -> Array | None:
        self._behind = behind
        self._engine.submit_observation({name: seen[name] for name in self._wanted}, t)
        return self._next()

    def _next(self) -> Array | None:
        from lerobot.inference import dispatch_tick

        action = dispatch_tick(self._engine, self._glide, send=lambda _: None, hold=lambda: None)
        return None if action is None else action.double().numpy()

    def predict(self, seen: dict[str, NDArray], task: str, steps: int) -> tuple[Array, float]:
        """One prediction for one moment, and how long it took. For tests without a robot."""
        self.start(task)
        actions: list[Array] = []
        while not actions:
            if problem := self.problem():
                raise DriverError(problem)
            answer = self.step(seen, time.monotonic())
            if answer is not None:
                actions.append(answer)
            time.sleep(0.001)
        took = self.delays_s()[-1]
        while len(actions) < steps and (answer := self._next()) is not None:
            actions.append(answer)
        self.pause()
        return np.array(actions), took

    def problem(self) -> str | None:
        if self._engine is None or not self._engine.failed:
            return None
        reason = self._engine.runtime.failure
        if reason == "Invalid RTC delay":
            reason = "a prediction takes longer than it reaches ahead, which is too slow for rtc"
        return f"the model stopped: {reason}"

    def identity(self) -> str:
        return self._client.artifact_identity if self._client else ""

    def delays_s(self) -> list[float]:
        if self._engine is None:
            return []
        runtime = self._engine.runtime
        first = [runtime.turnaround] if runtime.turnaround else []
        return list(runtime.turnarounds) or first


def describe_delay(delays_s: list[float]) -> str:
    return f"{median(delays_s) * 1000:.0f} ms, at most {max(delays_s) * 1000:.0f} ms"


def _first_line(error: Exception) -> str:
    return str(error).splitlines()[0] if str(error) else type(error).__name__
