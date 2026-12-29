"""Serves one trained model to the robot computer, with LeRobot's own policy server.

The model never sees the robot, and the robot never waits for the model: the robot computer sends
pictures and joint angles, and gets the next actions back.
"""

from __future__ import annotations

import getpass
import json
import os
import shlex
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .checks import ACTION, JOINT_NAMES, STATE
from .scores import read_scores

NOTE = "vla_fr5.json"
"""Saved in every checkpoint: what the robot must be like for this model."""
NAME = "fr5"
CAMERA = "observation.images."
PRIVATE = "unixsock-stream/"
"""How Zenoh names an address that is a file."""


def describe_robot(dataset: Path) -> dict[str, Any]:
    """What a robot must have in common with the recording, so that a model fits it."""
    info = json.loads((dataset / "meta" / "info.json").read_text())
    features = info["features"]
    if features[STATE]["names"] != JOINT_NAMES or features[ACTION]["names"] != JOINT_NAMES:
        raise ValueError(f"{dataset} has other joints than {', '.join(JOINT_NAMES)}")
    return {
        "robot": info.get("robot_type") or "unknown",
        "steps_per_second": info["fps"],
        "cameras": {
            name.removeprefix(CAMERA): list(f["shape"])
            for name, f in sorted(features.items())
            if name.startswith(CAMERA)
        },
    }


def add_note(output: Path, dataset: Path) -> None:
    """Put the description into the newest checkpoint of a run, once it is complete."""
    model = output / "checkpoints" / "last" / "pretrained_model"
    if model.is_dir() and not (model / NOTE).exists():
        (model / NOTE).write_text(json.dumps(describe_robot(dataset), indent=2) + "\n")


def read_note(checkpoint: Path, dataset: Path | None = None) -> dict[str, Any]:
    if (checkpoint / NOTE).is_file():
        return json.loads((checkpoint / NOTE).read_text())
    if dataset is None:
        raise ValueError(
            f"{checkpoint} does not say which robot it is for. Add --dataset and the folder that "
            "it was trained on"
        )
    return describe_robot(dataset)


def semantics(robot: str) -> str:
    """The units, in one name. The robot computer uses the same name, or nothing starts."""
    return f"{robot}-radians-gripper-1-open"


def server_config(
    checkpoint: Path, robot: dict[str, Any], address: str, device: str, rtc: bool, name: str
):
    from lerobot.inference import FeatureSpec
    from lerobot.policies import RTCConfig
    from lerobot.remote_inference import ServerConfig
    from lerobot.remote_inference.configs import ExecutionConfig, ModelConfig
    from lerobot.transport import ZenohConfig

    units = semantics(robot["robot"])
    joints = {"shape": (len(JOINT_NAMES),), "dtype": "float32", "names": tuple(JOINT_NAMES)}
    return ServerConfig(
        deployment=name,
        model=ModelConfig(repo_or_path=str(checkpoint), device=device),
        execution=ExecutionConfig(
            supported_modes=["chunk", "rtc_guided"] if rtc else ["chunk"],
            action_fps=float(robot["steps_per_second"]),
            action_deadline_s=60 if device == "cpu" else 5,  # a processor is only for tests
            rtc=RTCConfig(enabled=rtc),
        ),
        zenoh=ZenohConfig(listen_endpoints=[address]),
        semantics=units,
        robot_type=robot["robot"],
        features=[
            FeatureSpec(STATE, semantics=units, **joints),
            *(
                FeatureSpec(CAMERA + camera, tuple(shape), "uint8", kind="rgb", semantics=camera)
                for camera, shape in sorted(robot["cameras"].items())
            ),
        ],
        action_feature=FeatureSpec(ACTION, semantics=units, **joints),
    )


def leave_out_empty_cameras() -> None:
    """Let pi0.5 run with the two cameras it was trained with.

    pi0.5 has room for three. In training, the missing one is masked, so the model does not look at
    it. LeRobot's server insists on a picture for it, and a black picture would not be masked. For
    SmolVLA, LeRobot leaves such cameras out. This does the same for pi0.5.
    """
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pretrained import PreTrainedPolicy

    def check(self, features) -> None:
        real = {
            name: feature
            for name, feature in (self.config.input_features or {}).items()
            if not name.startswith(f"{CAMERA}empty_camera_")
        }
        only_real: Any = SimpleNamespace(config=SimpleNamespace(input_features=real))
        PreTrainedPolicy.validate_chunk_input_features(only_real, features)

    PI05Policy.validate_chunk_input_features = check


ROBOT_FOLDER = ".vla-fr5"
"""In the home folder of the robot computer. The same as in `vla_fr5/remote_model.py`."""


def private_address(folder: Path) -> str:
    """A file instead of a port. Every user of this computer can reach a port, and could use the
    model, or take its place before it starts. `folder` belongs to you alone, so only you can, and
    SSH checks that it is you."""
    return f"{PRIVATE}{folder / 'model'}"


def tunnel(address: str) -> str:
    """The command for the robot computer. Under Slurm, the way leads through the login computer.

    On the robot computer, too, it ends in a file inside a folder that belongs to one user alone.
    With a port, every other user there could answer in place of the model, and so move the FR5.
    `ssh` replaces the file of an earlier tunnel, and ends at once if it cannot make its own.

    A server at a port of this computer is open to its other users. The tunnel to it ends at a port
    too, and never in that file: the robot computer takes a model from there for private, and would
    let it move the FR5."""
    me, here = getpass.getuser(), os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    login = os.environ.get("SLURM_SUBMIT_HOST")
    through = f"-J {me}@{login} " if login and login != here else ""
    if not address.startswith(PRIVATE):
        port = f"127.0.0.1:{address.rpartition(':')[2]}"
        return f"ssh -N -o ExitOnForwardFailure=yes {through}-L {port}:{port} {me}@{here}"
    there = shlex.quote(address.removeprefix(PRIVATE))
    options = "-o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes"
    end = f'"$HOME/{ROBOT_FOLDER}/model"'
    return (
        f"mkdir -p -m 700 ~/{ROBOT_FOLDER} && "
        f"ssh -N {options} {through}-L {end}:{there} {me}@{here}"
    )


def warn_if_useless(checkpoint: Path) -> None:
    """A model that learned nothing must not reach the robot unnoticed."""
    step = checkpoint.resolve().parent
    score = read_scores(step.parent.parent).get(step.name.lstrip("0") or "0")
    if score and score["joint_deg"] >= score["still_deg"]:
        print(
            "WARNING: NOT USABLE. This model is worse than a robot that never moves. Use it only "
            "to test the connection, and never with --enable-motion.",
            flush=True,
        )


def check_base(checkpoint: Path) -> None:
    """LeRobot builds GR00T from its base model first, also for a finished training."""
    config = json.loads((checkpoint / "config.json").read_text())
    base = config.get("base_model_path") if config.get("type") == "groot" else None
    if base and not (Path(base) / "config.json").is_file():
        raise FileNotFoundError(
            f"GR00T also needs its base model in {base}. Run ./vla download run"
        )


def serve(
    checkpoint: Path,
    address: str | None = None,
    device: str = "cuda",
    rtc: bool = False,
    dataset: Path | None = None,
    name: str = NAME,
) -> int:
    """Runs until Ctrl+C, or until the job ends. Without `address`, only you can reach it."""
    if address is None:
        # Only its owner may look into a folder that is made like this.
        with tempfile.TemporaryDirectory(prefix="vla-") as folder:
            address = private_address(Path(folder))
            return serve(checkpoint, address, device, rtc, dataset, name)
    robot = read_note(checkpoint, dataset)
    check_base(checkpoint)
    warn_if_useless(checkpoint)
    from lerobot.scripts.lerobot_policy_server import serve as run_server

    leave_out_empty_cameras()
    cameras = ", ".join(f"{c} {s[1]}x{s[0]}" for c, s in robot["cameras"].items())
    print(
        f"Model for the robot '{robot['robot']}' with the cameras {cameras}, "
        f"{robot['steps_per_second']} steps per second.\n"
        f"Loading {checkpoint}. Wait for the line 'Policy server ready'.",
        flush=True,
    )
    alone = address.startswith(PRIVATE)
    if alone or "127.0.0.1" in address or "localhost" in address:
        print(
            "Then open a tunnel on the robot computer, and leave it open:\n\n"
            f"  {tunnel(address)}\n\n"
            "If a computer name is not found, use the address that you normally log in with.\n"
            "Next, on the robot computer: uv run vla-fr5 web\n"
            "There, open the test Answers of the model.",
            flush=True,
        )
    if not alone:
        here = "127.0.0.1" in address or "localhost" in address
        where = f"tcp/127.0.0.1:{address.rpartition(':')[2]}" if here else address
        print(
            f"WARNING: every user of {'this computer' if here else 'the network'} can use this "
            "server, or answer in its place. It has no password. It is only for tests without "
            f"motion, with `model.address: {where}` on the robot computer. For the real FR5, start "
            "it again without an address.",
            flush=True,
        )
    run_server(server_config(checkpoint, robot, address, device, rtc, name))
    return 0
