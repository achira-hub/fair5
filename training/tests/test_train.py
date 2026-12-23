import json
import subprocess
from types import SimpleNamespace

import pytest
from conftest import CONFIGS

from vla_fr5_train import cli, probe
from vla_fr5_train.prepare import prepare
from vla_fr5_train.train import (
    check_match,
    check_model,
    command,
    drop_old_optimizer_states,
    schedule,
)


@pytest.fixture(scope="module")
def copy(recording, tmp_path_factory):
    from vla_fr5_train.train import load_settings

    out = tmp_path_factory.mktemp("prepared") / "pi05"
    prepare(load_settings(CONFIGS / "pi05.yaml"), recording, out, [])
    return out


def test_steps_count_small_batches_and_the_schedule_matches(pi05, groot):
    # 100 episodes of 40 s. 90% is trained on, 8 times: 864,000 samples.
    options = schedule(pi05, frames=120_000, passes=8)
    assert options["steps"] == 864_000 / 8  # batches of 8
    assert options["policy.scheduler_decay_steps"] == options["steps"]
    assert options["policy.scheduler_warmup_steps"] == 1000 * 4  # 1000 updates of 4 batches
    assert options["save_freq"] == options["steps"] / 10

    options = schedule(groot, frames=120_000, passes=8)
    assert options["steps"] == options["policy.max_steps"] == 864_000 / 32


@pytest.mark.parametrize("frames", [1, 777, 50_001])
def test_a_run_always_ends_with_a_full_update(pi05, frames):
    options = schedule(pi05, frames, passes=3)
    assert options["steps"] % 4 == options["save_freq"] % 4 == 0
    assert 0 < options["policy.scheduler_warmup_steps"] <= options["steps"]


def read_like_lerobot(run, monkeypatch):
    """The settings that lerobot-train would end up with for this command."""
    import lerobot.policies  # noqa: F401  registers the models, as lerobot-train does
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig

    assert run[1:3] == ["-m", "lerobot.scripts.lerobot_train"]
    monkeypatch.setattr("sys.argv", run[2:])

    @parser.wrap()
    def read(cfg: TrainPipelineConfig):
        return cfg

    return read()


@pytest.mark.parametrize("name", ["pi05", "groot"])
def test_lerobot_accepts_the_training_command(name, copy, tmp_path, monkeypatch):
    monkeypatch.setattr("vla_fr5_train.train.check_match", lambda *a: None)
    run = command(CONFIGS / f"{name}.yaml", copy, tmp_path / "run", 8, ["--batch_size=3"])
    cfg = read_like_lerobot(run, monkeypatch)
    assert cfg.policy.type == name
    assert cfg.batch_size == 3  # options on the command line win
    assert cfg.policy.relative_exclude_joints == ["gripper"]
    assert not cfg.policy.push_to_hub and not cfg.trackio.push_to_hub  # nothing is uploaded


@pytest.mark.parametrize("name", ["pi05", "groot"])
def test_lerobot_accepts_the_memory_test_command(name, copy, monkeypatch):
    commands = []

    def run(args, **_):
        commands.append(args)
        return SimpleNamespace(returncode=0, stdout=LINE.format(1, 2.0, 30.0), stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    probe.measure(CONFIGS / f"{name}.yaml", copy, 16, ["--num_workers=2"])
    cfg = read_like_lerobot(commands[0], monkeypatch)
    assert (cfg.policy.type, cfg.batch_size, cfg.num_workers) == (name, 16, 2)
    assert not cfg.save_checkpoint and not cfg.trackio.enable


def test_the_schedule_uses_the_extra_options(copy, tmp_path):
    def steps(*extra):
        run = command(CONFIGS / "pi05.yaml", copy, tmp_path / "run", 100, list(extra))
        return int(next(a for a in run if a.startswith("--steps=")).split("=")[1])

    assert steps("--batch_size=4") == pytest.approx(2 * steps(), rel=0.01)
    smaller = steps("--batch_size=4", "--accelerator.gradient_accumulation.steps=8")
    assert smaller == pytest.approx(2 * steps(), rel=0.01)  # same updates, each of 8 small batches
    with pytest.raises(ValueError, match="does not fit these settings"):
        steps("--policy.chunk_size=30")
    with pytest.raises(ValueError, match="Use --passes"):
        steps("--steps=100")
    with pytest.raises(ValueError, match="--name=value"):
        steps("--batch_size", "4")


def test_a_copy_for_other_settings_is_refused(copy, pi05, groot):
    check_match(pi05, copy)
    with pytest.raises(ValueError, match="prepared for pi05, settings say groot"):
        check_match(groot, copy)
    pi05["policy"]["chunk_size"] = 32
    with pytest.raises(ValueError, match="Prepare it again"):
        check_match(pi05, copy)


def fake_checkpoints(output, *steps):
    for step in steps:
        for part in ("pretrained_model", "training_state"):
            (output / "checkpoints" / step / part).mkdir(parents=True)
        (output / "checkpoints" / step / "pretrained_model" / "train_config.json").touch()
    (output / "checkpoints" / "last").symlink_to(steps[-1])


def test_the_same_command_continues_an_interrupted_run(copy, tmp_path):
    fake_checkpoints(tmp_path, "0100")
    run = command(CONFIGS / "pi05.yaml", copy, tmp_path, 8, [])
    assert "--resume=true" in run
    assert not any(a.startswith("--steps") for a in run)


def test_only_the_newest_checkpoint_keeps_its_optimizer_state(tmp_path):
    fake_checkpoints(tmp_path, "0100", "0200", "0300")
    (tmp_path / "checkpoints" / "0400" / "training_state").mkdir(parents=True)  # being written
    drop_old_optimizer_states(tmp_path)
    kept = sorted(p.parent.name for p in tmp_path.glob("checkpoints/*/training_state"))
    assert kept == ["0300", "0400", "last"]
    assert len(list(tmp_path.glob("checkpoints/0*/pretrained_model"))) == 3
    drop_old_optimizer_states(tmp_path / "no run yet")


LINE = "step:{} smpl:32 ep:0 epch:0.01 loss:0.9 data_s:0.1 step_s:{} smp/s:9 mem_gb:{}\n"


def fake_gpu(monkeypatch, memory):
    def run(args, **_):
        batch = next((int(a.split("=")[1]) for a in args if a.startswith("--batch_size=")), None)
        if batch is None:
            return SimpleNamespace(stdout="test GPU;39.4\n")
        if memory[batch] is None:
            return SimpleNamespace(returncode=1, stdout="", stderr="torch.OutOfMemoryError: CUDA")
        log = LINE.format(1, 9.0, 20.0) + LINE.format(2, 2.0, memory[batch])
        return SimpleNamespace(returncode=0, stdout=log, stderr="")

    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize(
    ("memory", "best"),
    [({4: 30.0, 8: 34.5, 16: None}, 8), ({4: 30.0, 8: 38.0, 16: 39.0}, 4)],
    ids=["out of memory", "too tight"],
)
def test_the_memory_test_picks_the_largest_safe_batch(copy, monkeypatch, capsys, memory, best):
    fake_gpu(monkeypatch, memory)
    monkeypatch.setattr(probe, "check_model", lambda settings: None)
    assert probe.probe(CONFIGS / "pi05.yaml", copy, [4, 8, 16], []).batch == best
    assert f"batch_size: {best}" in capsys.readouterr().out


def test_other_failures_are_not_called_out_of_memory(copy, monkeypatch):
    failed = SimpleNamespace(returncode=1, stdout="", stderr="ImportError: x")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(RuntimeError, match="another reason"):
        probe.measure(CONFIGS / "pi05.yaml", copy, 4, [])


def test_command_line(recording, tmp_path, capsys):
    assert cli.main(["check", str(recording)]) == 0
    out = tmp_path / "copy"
    assert cli.main(["prepare", str(CONFIGS / "groot.yaml"), str(recording), str(out)]) == 0
    assert json.loads((out / "meta" / "vla_fr5_training.json").read_text())["policy"] == "groot"
    assert cli.main(["check", str(tmp_path / "nothing")]) == 1
    assert "error:" in capsys.readouterr().err


def test_groot_gets_nvidias_number_for_new_robots(groot, tmp_path):
    from lerobot.policies.groot.processor_groot import N1_7_EMBODIMENT_MAPPING

    groot["policy"]["base_model_path"] = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="vla download"):
        check_model(groot)
    (tmp_path / "config.json").touch()
    numbers = tmp_path / "embodiment_id.json"
    numbers.write_text('{"xdof": 24}')
    for _ in range(2):
        check_model(groot)
        assert json.loads(numbers.read_text()) == {"xdof": 24, "new_embodiment": 10}
    assert N1_7_EMBODIMENT_MAPPING["new_embodiment"] == 10
