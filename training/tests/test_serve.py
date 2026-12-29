import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from vla_fr5.dataset_fields import JOINT_NAMES as ROBOT_JOINT_NAMES
from vla_fr5.dataset_fields import units
from vla_fr5.remote_model import LeRobotModel

from vla_fr5_train.checks import ACTION, JOINT_NAMES, STATE
from vla_fr5_train.serve import (
    NOTE,
    add_note,
    describe_robot,
    leave_out_empty_cameras,
    read_note,
    semantics,
    server_config,
)

CAMERAS = {"overhead": (48, 64), "wrist": (48, 64)}


def test_robot_and_server_use_the_same_names():
    assert semantics("fr5") == units("fr5")
    assert list(JOINT_NAMES) == list(ROBOT_JOINT_NAMES)


def test_the_note_says_what_the_robot_must_be_like(recording):
    note = describe_robot(recording)
    assert note["steps_per_second"] == 30
    assert note["cameras"] == {"overhead": [48, 64, 3], "wrist": [48, 64, 3]}


def test_the_newest_complete_checkpoint_gets_the_note(tmp_path, recording):
    add_note(tmp_path, recording)  # no checkpoint yet
    assert not list(tmp_path.iterdir())
    model = tmp_path / "checkpoints" / "000010" / "pretrained_model"
    model.mkdir(parents=True)
    add_note(tmp_path, recording)  # not complete yet
    assert not (model / NOTE).exists()
    (tmp_path / "checkpoints" / "last").symlink_to("000010")
    add_note(tmp_path, recording)
    assert read_note(model) == describe_robot(recording)


def test_an_older_checkpoint_needs_the_dataset(tmp_path, recording):
    with pytest.raises(ValueError, match="Add --dataset"):
        read_note(tmp_path)
    assert read_note(tmp_path, recording) == describe_robot(recording)


def test_only_this_computer_can_reach_the_server_by_default(tmp_path, recording):
    from vla_fr5_train import cli, serve

    seen = {}
    model = tmp_path / "last" / "pretrained_model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    save_file({"w": torch.zeros(2)}, model / "model.safetensors")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(serve, "serve", lambda *args: seen.update(args=args) or 0)
        assert cli.main(["serve", str(tmp_path / "last")]) == 0
    assert seen["args"] == (model, None, "cuda", False, None)
    with pytest.MonkeyPatch.context() as patch:
        used = []

        def run_server(config):
            [address] = config.zenoh.listen_endpoints
            folder = Path(address.removeprefix(serve.PRIVATE)).parent
            used.append((folder, folder.stat().st_mode & 0o777))

        patch.setattr("lerobot.scripts.lerobot_policy_server.serve", run_server)
        assert serve.serve(model, device="cpu", dataset=recording) == 0
    [(folder, rights)] = used
    assert rights == 0o700 and not folder.exists()  # nobody else can look into it
    config = server_config(model, describe_robot(recording), "tcp/127.0.0.1:1", "cpu", True, "x")
    assert config.zenoh.listen_endpoints == ["tcp/127.0.0.1:1"]
    assert config.execution.supported_modes == ["chunk", "rtc_guided"]


def test_models_are_never_looked_up_on_the_internet():
    """GPU nodes often have none. The library reads this setting when it is loaded, not later."""
    code = (
        "from vla_fr5_train.cli import main; main(['check', '/nowhere'])\n"
        "from huggingface_hub import constants; print(constants.HF_HUB_OFFLINE)"
    )
    environment = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=environment
    )
    assert done.stdout.strip().endswith("True"), done.stderr[-2000:]


def test_pi05_may_miss_its_empty_camera_but_no_other():
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.inference import FeatureSpec
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    picture = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64))
    names = ["overhead", "wrist", "empty_camera_0"]
    inputs = {f"observation.images.{name}": picture for name in names}
    policy = SimpleNamespace(config=SimpleNamespace(input_features=inputs))

    def given(*cameras):
        return tuple(
            FeatureSpec(f"observation.images.{c}", (48, 64, 3), "uint8", kind="rgb", semantics=c)
            for c in cameras
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(PI05Policy, "validate_chunk_input_features", None)
        leave_out_empty_cameras()
        PI05Policy.validate_chunk_input_features(policy, given("overhead", "wrist"))
        with pytest.raises(ValueError, match="exactly match"):
            PI05Policy.validate_chunk_input_features(policy, given("overhead"))


# --- the real server ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory, recording) -> tuple[Path, Path]:
    """A tiny model that is not random when it predicts, saved like a real one."""
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    from vla_fr5_train.checks import open_dataset

    picture = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64))
    config = ACTConfig(
        input_features={
            STATE: PolicyFeature(type=FeatureType.STATE, shape=(7,)),
            **{f"observation.images.{c}": picture for c in CAMERAS},
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        chunk_size=20, n_action_steps=20, dim_model=32, n_heads=2, dim_feedforward=32,
        n_encoder_layers=1, n_vae_encoder_layers=1, pretrained_backbone_weights=None, device="cpu",
    )  # fmt: skip
    torch.manual_seed(3)
    folder = tmp_path_factory.mktemp("run") / "last" / "pretrained_model"
    ACTPolicy(config).save_pretrained(folder)
    for pipeline in make_pre_post_processors(
        config, dataset_stats=open_dataset(recording).meta.stats
    ):
        pipeline.save_pretrained(folder)
    (folder / NOTE).write_text(json.dumps(describe_robot(recording)))
    return folder, recording


def instead_of_ssh(file: str) -> str:
    """Passes everything on from a port to the server's private file, as `ssh -L` does."""
    door = socket.create_server(("127.0.0.1", 0))

    def pump(a, b):
        with contextlib.suppress(OSError):
            while data := a.recv(1 << 16):
                b.sendall(data)
            b.shutdown(socket.SHUT_WR)

    def run():
        while True:
            here, _ = door.accept()
            there = socket.socket(socket.AF_UNIX)
            there.connect(file)
            for way in ((here, there), (there, here)):
                threading.Thread(target=pump, args=way, daemon=True).start()

    threading.Thread(target=run, daemon=True).start()
    return f"tcp/127.0.0.1:{door.getsockname()[1]}"


@pytest.mark.parametrize("private", [True, False])
def test_the_robot_gets_the_same_answer_as_an_offline_test(checkpoint, private):
    """From the command to the actions: units, colours, picture order and time order."""
    from vla_fr5_train.checks import open_dataset
    from vla_fr5_train.evaluate import load_model

    folder, root = checkpoint
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        address = f"tcp/127.0.0.1:{free.getsockname()[1]}"
    server = subprocess.Popen(
        [Path(sys.executable).parent / "vla-fr5-train", "serve", folder.parent, "--device", "cpu",
         *([] if private else ["--listen", address])],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    said = []
    robot, model = read_note(folder)["robot"], None
    try:
        assert server.stdout
        for line in server.stdout:
            said.append(line)
            if "INFO" in line and "Policy server ready" in line:
                break
        assert server.poll() is None, "".join(said)
        if private:
            [file] = re.findall(r'-L "\$HOME/\.vla-fr5/model":(\S+)', "".join(said))
            address = instead_of_ssh(file)
        assert ("WARNING" in "".join(said)) is not private
        model = LeRobotModel(address, robot, 30, CAMERAS)
        model.connect()
        dataset, predict = open_dataset(root), load_model(folder, "cpu")
        for step in (0, 40):
            item = dataset[step]
            seen = {STATE: item[STATE].numpy()}
            for camera in CAMERAS:
                name = f"observation.images.{camera}"
                seen[name] = (item[name].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
            answer, _ = model.predict(seen, item["task"], 20)
            assert answer == pytest.approx(predict(item), abs=1e-4)
        assert model.horizon_s == pytest.approx(20 / 30)
    finally:
        if model:
            model.close()
        server.terminate()
        server.wait(10)
