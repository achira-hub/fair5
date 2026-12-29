"""The short commands: names, one-command training, progress, status, and the `./vla` script."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from vla_fr5_train import cli, places, probe, serve, status, train
from vla_fr5_train import evaluate as ev
from vla_fr5_train.progress import MARK, Progress, explain_failure, is_running, read_log

# Two lines of a real log of LeRobot 0.7.1. It rounds its step numbers.
STEP = (
    "INFO 2026-12-23 16:01:12 ot_train.py:887 step:2K smpl:4K ep:6 epch:6.20 loss:{} grdn:1.2 "
    "lr:1.0e-05 data_s:0.001 prep_s:0.004 updt_s:1.990 step_s:2.000 smp/s:4 mem_gb:30.10"
)
SAVE = "INFO 2026-12-23 16:01:12 ot_train.py:929 Checkpoint policy after step {}"
WEIGHTS = b'{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'
WEIGHTS = len(WEIGHTS).to_bytes(8, "little") + WEIGHTS + bytes(8)
"""A file of weights with two numbers."""
FAKE_LEROBOT = """
import json, os, sys
from pathlib import Path
output, stop_at, message = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
last = output / "checkpoints" / "last"
start = int(last.resolve().name) if last.exists() else 0
for step in range(start + 100, 401, 100):
    if step > stop_at:
        sys.exit(message)
    print(STEP.format(1 / step), flush=True)
    print(SAVE.format(step), file=sys.stderr, flush=True)
    here = output / "checkpoints" / f"{step:06d}"
    (here / "training_state").mkdir(parents=True)
    (here / "pretrained_model").mkdir()
    (here / "pretrained_model" / "config.json").write_text('{"device": "cpu"}')
    (here / "pretrained_model" / "model.safetensors").write_bytes(WEIGHTS)
    settings = {"steps": 400, "log_freq": 100, "dataset": {"root": "the-data", "eval_split": 0.1}}
    (here / "pretrained_model" / "train_config.json").write_text(json.dumps(settings))
    last.unlink(missing_ok=True)
    last.symlink_to(here.name)
"""


@pytest.fixture
def server(tmp_path, monkeypatch, recording):
    """A training folder on a GPU computer, with a quick stand-in for LeRobot's training."""
    monkeypatch.chdir(tmp_path)
    shutil.copytree(recording, "recordings/cube")
    seen = SimpleNamespace(stop_at=400, message="", fits=[True], runs=[], tested=[])
    program = tmp_path / "fake_lerobot.py"
    program.write_text(f"STEP = {STEP!r}\nSAVE = {SAVE!r}\nWEIGHTS = {WEIGHTS!r}\n{FAKE_LEROBOT}")
    real = train.command

    def command(config, dataset, output, passes, extra, checkpoints):
        run = real(config, dataset, output, passes, extra, checkpoints)
        seen.runs.append(run)
        options = [a for a in run if a.startswith(("--resume", "--config_path"))]
        return [
            sys.executable, str(program), str(output), str(seen.stop_at), seen.message, *options,
            "--steps=400", "--log_freq=100",
        ]  # fmt: skip

    def evaluate(model, dataset, training_episodes=False, device="cuda", **_):
        seen.tested.append((model.parent.name, str(dataset)))
        return ev.Score(0.5, 2.0, 0.98, 100, None, None)

    monkeypatch.setattr(train, "command", command)
    monkeypatch.setattr(train, "check_model", lambda settings: None)
    monkeypatch.setattr(train, "check_space", lambda model, keep: None)
    monkeypatch.setattr(probe, "check_model", lambda settings: None)
    monkeypatch.setattr(probe, "gpu", lambda: ("A100", 39.4))
    monkeypatch.setattr(
        probe, "measure", lambda c, d, batch, e: probe.Result(batch, batch * 3.0, 1.0)
        if seen.fits[0] and batch <= 8 else None,
    )  # fmt: skip
    monkeypatch.setattr(ev, "evaluate", evaluate)
    monkeypatch.setattr(ev, "save_picture", lambda score, path: path.touch())
    return seen


def serve_says(name, capsys):
    serve.warn_if_useless(places.find_checkpoint(name))
    return capsys.readouterr().out


def vla(*arguments):
    return cli.main([str(a) for a in arguments])


def test_one_command_from_the_recording_to_a_tested_model(server, capsys):
    assert vla("train", "pi05", "recordings/cube", "--exclude", 1) == 0
    said = capsys.readouterr().out
    assert "Usable for training" in said and "batch 8" in said
    assert "0.50 degrees" in said and "./vla serve pi05-cube" in said
    assert "WARNING: NOT USABLE" not in serve_says("pi05-cube", capsys)
    assert "--batch_size=8" in server.runs[0]
    assert "--accelerator.gradient_accumulation.steps=4" in server.runs[0]
    note = json.loads(Path("prepared/pi05-cube/meta/vla_fr5_training.json").read_text())
    assert note["excluded_episodes"] == [1]
    assert server.tested == [("000400", "prepared/pi05-cube")]
    # The recording has the tasks pick, place, pick, place. Of each, the last one is held out. After
    # leaving out number 1, these are 2 and 3 in the recording, but 1 and 2 in the copy.
    capsys.readouterr()
    vla("status", "pi05-cube")
    assert "never seen, for the test of its answers: 2 3\n" in capsys.readouterr().out
    # Every checkpoint says which robot it is for.
    assert (places.find_checkpoint("pi05-cube") / serve.NOTE).is_file()

    assert vla("train", "pi05", "recordings/cube", "--exclude", 1) == 0  # the same again
    assert "already finished" in capsys.readouterr().out and len(server.runs) == 1


def test_the_same_command_continues_and_measures_nothing_twice(server, capsys, monkeypatch):
    server.stop_at, server.message = 200, "CUDA out of memory"
    assert vla("train", "pi05", "recordings/cube") == 1
    assert "smaller batch" in capsys.readouterr().out
    assert vla("status") == 0
    assert "pi05-cube stopped early" in capsys.readouterr().out
    assert vla("status", "pi05-cube") == 0
    said = capsys.readouterr().out
    assert "step 200 of 400 (50%)" in said and "smaller batch" in said

    monkeypatch.setattr(probe, "choose", None)  # would fail if it were used
    server.stop_at = 400
    assert vla("train", "pi05", "recordings/cube") == 0
    assert "--resume=true" in server.runs[1]
    progress = read_log(Path("runs/pi05-cube.log"))
    assert (progress.step, progress.finished) == (400, True)
    capsys.readouterr()
    vla("status")
    said = capsys.readouterr().out
    assert "finished, 400 steps. Error on new episodes: 0.50 degrees" in said
    assert said.rstrip().endswith("Next: ./vla serve pi05-cube")


def test_a_changed_recording_never_mixes_with_an_old_copy(server, capsys):
    assert vla("train", "pi05", "recordings/cube", "--checkpoints", 4) == 0
    shutil.rmtree("runs")
    assert vla("train", "pi05", "recordings/cube", "--exclude", 2) == 1
    assert "leaves out the episodes []" in capsys.readouterr().err
    info = Path("recordings/cube/meta/info.json")
    info.write_text(json.dumps({**json.loads(info.read_text()), "total_frames": 9999}))
    assert vla("train", "pi05", "recordings/cube") == 1
    assert "the recording has changed since" in capsys.readouterr().err
    assert vla("train", "pi05", "prepared/pi05-cube", "--exclude", 2, "--name", "b") == 1
    assert "not a prepared copy" in capsys.readouterr().err


def test_mistakes_show_before_any_slow_work(server, capsys, monkeypatch):
    for wrong, text in {
        ("train", "pi0", "recordings/cube"): "Use one of: groot, pi05",
        ("train", "pi05", "recordings/cub"): "no recording in recordings/cub",
        ("serve", "pi05-cube"): "There are no runs here yet",
        ("evaluate", "pi05-cube"): "There are no runs here yet",
        ("status", "pi05-cube"): "There are no runs here yet",
    }.items():
        assert vla(*wrong) == 1
        assert text in capsys.readouterr().err
    monkeypatch.setenv("VLA_ONLY_CHECK", "1")
    assert vla("train", "pi05", "recordings/cube") == 0
    Path("runs/broken.log").parent.mkdir(exist_ok=True)
    Path("runs/broken.log").write_text(f'{MARK}{{"code": 1}}\nValueError: a reason\n')
    assert vla("status", "broken") == 0
    assert "ValueError: a reason" in capsys.readouterr().out
    assert Path("prepared/pi05-cube").is_dir() and not server.runs


def test_nothing_starts_if_the_model_does_not_fit_or_is_training_already(server, capsys):
    server.fits[0] = False
    assert vla("train", "pi05", "recordings/cube") == 1
    assert "does not fit on this GPU" in capsys.readouterr().out and not server.runs
    log = Path("runs/pi05-cube.log")
    log.parent.mkdir()
    log.write_text(f'{MARK}{{"start": 0, "steps": 400, "every": 100}}\n')
    assert vla("train", "pi05", "recordings/cube") == 1
    assert "training already" in capsys.readouterr().err
    assert vla("status", "pi05-cube") == 0  # it has no folder yet, but it is known
    assert "pi05-cube: training" in capsys.readouterr().out
    old = time.time() - 600
    os.utime(log, (old, old))  # no sign of life for ten minutes
    server.fits[0] = True
    Path("measured.json").unlink()
    assert vla("train", "pi05", "recordings/cube") == 0


def test_a_disk_that_is_too_small_is_noticed_before_the_training(monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=80e9))
    with pytest.raises(RuntimeError, match=r"112 GB.*80 GB is free.*--checkpoints 6"):
        train.check_space("pi05", 10)
    train.check_space("pi05", 6)
    with pytest.raises(RuntimeError, match="Delete old runs"):
        train.check_space("groot", 10)


def test_a_model_that_learned_nothing_is_never_recommended(server, capsys, monkeypatch):
    bad = ev.Score(3.0, 2.0, 0.5, 100, None, None)
    monkeypatch.setattr(ev, "evaluate", lambda *a, **k: bad)
    vla("train", "pi05", "recordings/cube")
    vla("status")
    vla("status", "pi05-cube")
    said = capsys.readouterr().out
    assert "Do not use it" in said and said.count("NOT USABLE") == 2
    assert "vla serve" not in said
    for name in ("pi05-cube", "pi05-cube/400", "runs/pi05-cube/checkpoints/last"):
        assert "WARNING: NOT USABLE" in serve_says(name, capsys)
    assert serve_says("pi05-cube/200", capsys) == ""  # not measured


def test_a_checkpoint_that_was_cut_off_is_no_model(server, capsys):
    """The training was killed while it saved. The folder has a config.json, but not all weights."""
    server.stop_at = 200
    vla("train", "pi05", "recordings/cube")
    run = Path("runs/pi05-cube")
    half = run / "checkpoints" / "000300"
    (half / "pretrained_model").mkdir(parents=True)
    (half / "pretrained_model" / "config.json").write_text("{}")
    assert [c.name for c in places.checkpoints(run)] == ["000100", "000200"]
    assert places.find_checkpoint("pi05-cube").resolve().parent.name == "000200"
    with pytest.raises(FileNotFoundError):
        places.find_checkpoint("pi05-cube/300")
    for path in (half, half / "pretrained_model", half.resolve()):  # its own path helps nobody
        with pytest.raises(FileNotFoundError, match="is not complete"):
            places.find_checkpoint(str(path))
    capsys.readouterr()
    server.stop_at = 400
    assert vla("train", "pi05", "recordings/cube") == 0
    assert "Checkpoint 300 was not finished" in capsys.readouterr().out
    assert [c.name for c in places.checkpoints(run)] == [f"000{n}00" for n in (1, 2, 3, 4)]
    assert len(list((run / "checkpoints").glob("cut-off-000300-*"))) == 1
    # The first one was cut off already, so there is none.
    (run / "checkpoints" / "last").unlink()
    assert places.checkpoints(run) == []


def test_half_a_checkpoint_is_no_model_wherever_it_lies(server, capsys):
    """`./vla train` itself has set it aside. And a copy may break off, or hold no links."""
    server.stop_at = 200
    vla("train", "pi05", "recordings/cube")
    run = Path("runs/pi05-cube")
    aside = run / "checkpoints" / "cut-off-000300-1"
    shutil.copytree(run / "checkpoints" / "000200", aside)
    for path in (aside, aside / "pretrained_model"):
        with pytest.raises(FileNotFoundError, match="is not complete"):
            places.find_checkpoint(str(path))

    # Copied by a program that follows links: `last` is a folder, and it still knows its step.
    shutil.copytree(run, copy := Path("runs/copied"))
    last = copy / "checkpoints" / "last"
    assert last.is_dir() and not last.is_symlink()
    (last / "training_state" / "training_step.json").write_text('{"step": 200}')
    shutil.copytree(copy / "checkpoints" / "000200", copy / "checkpoints" / "000300")
    assert [c.name for c in places.checkpoints(copy)] == ["000100", "000200"]
    with pytest.raises(FileNotFoundError):
        places.find_checkpoint("copied/300")
    assert places.find_checkpoint("copied") == last / "pretrained_model"
    before = sorted(copy.rglob("*"))
    with pytest.raises(RuntimeError, match="needs a link there"):  # LeRobot would fail much later
        train.train(places.find_config("pi05"), Path("recordings/cube"), copy, 1, [])
    assert sorted(copy.rglob("*")) == before


@pytest.mark.parametrize("left", [0, 5, 40, len(WEIGHTS) - 1])
def test_weights_that_were_not_copied_to_the_end_are_no_model(server, left):
    vla("train", "pi05", "recordings/cube")
    run = Path("runs/pi05-cube")
    assert len(places.checkpoints(run)) == 4 and places.find_checkpoint("pi05-cube/400")
    weights = run / "checkpoints" / "000400" / "pretrained_model" / "model.safetensors"
    weights.write_bytes(WEIGHTS[:left])
    assert [c.name for c in places.checkpoints(run)] == ["000100", "000200", "000300"]
    with pytest.raises(FileNotFoundError, match="is not complete"):
        places.find_checkpoint("pi05-cube")
    weights.unlink()
    with pytest.raises(FileNotFoundError, match="is not complete"):
        places.find_checkpoint("pi05-cube")
    assert places.find_checkpoint("pi05-cube/300")


def test_a_mark_that_came_after_the_first_start_is_not_kept_quiet(server, capsys):
    from vla_fr5.episodes import leave_out

    server.stop_at = 200
    vla("train", "pi05", "recordings/cube")
    assert "left out" not in capsys.readouterr().out
    leave_out(Path("recordings/cube"), [1])
    server.stop_at = 400
    assert vla("train", "pi05", "recordings/cube") == 0
    said = capsys.readouterr().out
    assert "WARNING  on the page, somebody left out the episodes 1," in said and "--name" in said


def test_every_checkpoint_can_be_compared(server, capsys):
    vla("train", "pi05", "recordings/cube")
    server.tested.clear()
    capsys.readouterr()
    assert vla("evaluate", "pi05-cube") == 0
    assert server.tested == [(f"000{n}00", "the-data") for n in (1, 2, 3, 4)]
    assert "only trials" in capsys.readouterr().out
    assert vla("evaluate", "pi05-cube/200") == 0
    assert server.tested[-1] == ("000200", "the-data")
    vla("status", "pi05-cube")
    assert capsys.readouterr().out.count("0.50 degrees (never moving: 2.00)") == 4


def test_a_model_is_found_by_every_name_for_it(server):
    vla("train", "pi05", "recordings/cube")
    newest = Path("runs/pi05-cube/checkpoints/000400/pretrained_model").resolve()
    for name in ("pi05-cube", "runs/pi05-cube", "runs/pi05-cube/checkpoints/last", newest):
        assert places.find_checkpoint(str(name)).resolve() == newest
    assert places.find_checkpoint("pi05-cube/200").parent.name == "000200"
    shutil.copytree(newest, "runs/copied")  # only the model, brought from another computer
    assert places.find_checkpoint("copied") == Path("runs/copied")
    assert "copied               a trained model, copied" in status.status()
    assert "Next: ./vla serve copied" in status.status("copied")
    with pytest.raises(FileNotFoundError, match="Runs: copied, pi05-cube"):
        places.find_checkpoint("pi05-cube/250")


# --- progress -------------------------------------------------------------------------------------


def test_progress_counts_the_steps_that_lerobot_rounds():
    progress = Progress()
    for line in [f'{MARK}{{"start": 1900, "steps": 4000, "every": 50}}', STEP.format(0.5)]:
        assert progress.read(line) is None
    assert (progress.step, progress.loss) == (1950, 0.5)
    assert str(progress) == "step 1950 of 4000 (49%), loss 0.500, about 1 h 08 min left"
    assert progress.read(SAVE.format(2000)) == "Step 2000: saving a checkpoint"
    assert progress.step == 2000


def test_a_run_counts_as_running_only_with_a_sign_of_life(tmp_path):
    log = tmp_path / "a.log"
    log.write_text(f'{MARK}{{"start": 0, "steps": 4000, "every": 50}}\n')
    assert is_running(log, read_log(log))
    os.utime(log, (time.time() - 300,) * 2)
    assert not is_running(log, read_log(log))
    log.write_text(log.read_text() + f'{MARK}{{"code": 1}}\n')
    assert not is_running(log, read_log(log))


@pytest.mark.parametrize(
    ("log", "code", "advice"),
    [
        ("torch.OutOfMemoryError: CUDA out of memory", 1, "smaller batch"),
        ("OSError: [Errno 28] No space left on device", 1, "disk is full"),
        ("", -9, "main memory"),
        ("", -15, "same command again"),
        ("ValueError: something new", 1, "ValueError: something new"),
    ],
)
def test_common_failures_are_explained(log, code, advice):
    assert advice in explain_failure(log, code)


def test_the_base_models_are_never_taken_for_models_on_the_internet():
    """`models/x` has the form of an online name. Without internet, GR00T then stops at once."""
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    base = train.load_settings(places.find_config("groot"))["policy"]["base_model_path"]
    with pytest.raises(HFValidationError):
        validate_repo_id(base)


def test_groot_says_if_its_base_model_is_missing(tmp_path):
    (tmp_path / "config.json").write_text('{"type": "groot", "base_model_path": "./models/x"}')
    with pytest.raises(FileNotFoundError, match="vla download run"):
        serve.check_base(tmp_path)
    (tmp_path / "config.json").write_text('{"type": "pi05"}')
    serve.check_base(tmp_path)


# --- status and serve -----------------------------------------------------------------------------


def test_status_names_one_next_step_at_a_time(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(status, "has_tokenizer", lambda repository: True)
    assert "Next: accept both licences" in status.status()
    for folder in status.MODELS.values():
        (tmp_path / "models" / folder).mkdir(parents=True)
        (tmp_path / "models" / folder / "config.json").touch()
    assert "Next: ./vla selftest pi05" in status.status()
    report = tmp_path / "selftest" / "pi05" / "report.txt"
    report.parent.mkdir(parents=True)
    report.write_text("RESULT: everything ran, but the model did not learn the practice task well.")
    assert "Next: ./vla selftest pi05" in status.status()
    report.write_text("RESULT: the model learned the practice task. The training works on this.")
    assert "Next: ./vla train pi05" in status.status()


def test_the_tunnel_command_leads_through_the_login_computer(monkeypatch):
    monkeypatch.setattr("getpass.getuser", lambda: "me")
    monkeypatch.setattr("socket.gethostname", lambda: "gpubox")
    for name in ("SLURMD_NODENAME", "SLURM_SUBMIT_HOST"):
        monkeypatch.delenv(name, raising=False)
    ssh = "mkdir -p -m 700 ~/.vla-fr5 && ssh -N -o ExitOnForwardFailure=yes"
    ssh += " -o StreamLocalBindUnlink=yes"
    here = '-L "$HOME/.vla-fr5/model"'  # no port: everybody could take it
    address = serve.private_address(Path("/tmp/vla-x"))
    assert serve.tunnel(address) == f"{ssh} {here}:/tmp/vla-x/model me@gpubox"
    monkeypatch.setenv("SLURMD_NODENAME", "node7")
    monkeypatch.setenv("SLURM_SUBMIT_HOST", "login1")
    way = f"{ssh} -J me@login1 {here}"
    assert serve.tunnel(address) == f"{way}:/tmp/vla-x/model me@node7"


def test_a_server_that_others_can_use_never_looks_private_on_the_robot(monkeypatch, capsys):
    """The robot computer lets a model move the FR5 only from its private file."""
    monkeypatch.setattr("getpass.getuser", lambda: "me")
    monkeypatch.setattr("socket.gethostname", lambda: "gpubox")
    for name in ("SLURMD_NODENAME", "SLURM_SUBMIT_HOST"):
        monkeypatch.delenv(name, raising=False)
    command = serve.tunnel("tcp/127.0.0.1:7447")
    assert command.endswith("-L 127.0.0.1:7447:127.0.0.1:7447 me@gpubox")
    assert serve.ROBOT_FOLDER not in command


# --- the ./vla script -----------------------------------------------------------------------------


@pytest.fixture
def script(tmp_path):
    """`./vla` with stand-ins for the program, `sbatch` and the GPU check."""
    home = Path(__file__).parents[1]
    shutil.copy(home / "vla", tmp_path)
    shutil.copytree(home / "server", tmp_path / "server")
    tools = tmp_path / "tools"
    for path, text in {
        tmp_path / ".venv/bin/vla-fr5-train": 'echo "program check=${VLA_ONLY_CHECK:-} $*"\n'
        '[ "$2" != wrong ] || exit 1; [ "$2$VLA_ONLY_CHECK" != done1 ] || exit 3',
        tmp_path / ".venv/bin/python": 'echo "gpu check"',
        tools / "sbatch": 'echo "$*" >>submitted; [ ! -e refuse ] && echo "42;cluster"',
    }.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/usr/bin/env bash\n{text}\n")
        path.chmod(0o755)

    def run(*arguments, slurm=True, cwd=tmp_path, **more):
        path = f"{tools}:/usr/bin:/bin" if slurm else "/usr/bin:/bin"
        env = {"PATH": path, "HOME": str(tmp_path), **more}
        done = subprocess.run(
            [tmp_path / "vla", *arguments], cwd=cwd, env=env, capture_output=True, text=True
        )
        return done.returncode, done.stdout + done.stderr

    return SimpleNamespace(run=run, folder=tmp_path)


def test_gpu_work_goes_into_the_queue_after_a_check(script):
    code, said = script.run("train", "pi05", "my recording")
    assert code == 0 and "program check=1 train pi05 my recording" in said
    assert "Job 42 is in the queue" in said and "scancel 42" in said
    wanted = "--parsable --job-name=train server/run.sh train pi05 my recording"
    assert (script.folder / "submitted").read_text().strip() == wanted
    assert (script.folder / "logs").is_dir()  # without it, Slurm drops the output silently

    code, said = script.run("serve", "wrong")
    assert code != 0 and "queue" not in said
    code, said = script.run("train", "done")
    assert code == 0 and "queue" not in said  # finished already: no job
    (script.folder / "refuse").touch()
    code, said = script.run("train", "pi05", "x")
    assert code == 1 and "server/run.sh" in said


def test_without_a_queue_or_inside_a_job_it_runs_at_once(script):
    for options in ({"slurm": False}, {"SLURM_JOB_ID": "7"}):
        code, said = script.run("train", "pi05", "x", **options)
        assert code == 0 and "gpu check\nprogram check= train pi05 x" in said
        assert ("type tmux" in said) == ("slurm" in options)
    assert not (script.folder / "submitted").exists()


def test_light_commands_never_wait_for_a_gpu(script):
    for words in (["status"], [], ["train", "--help"], ["check", "x"]):
        code, said = script.run(*words)
        assert code == 0 and "gpu check" not in said and "queue" not in said


def test_the_script_says_what_is_wrong(script):
    code, said = script.run("status", cwd=script.folder / "server")
    assert code == 1 and "First go to the training folder" in said
    shutil.rmtree(script.folder / ".venv")
    code, said = script.run("status")
    assert code == 1 and "./vla setup" in said


def test_what_builds_the_packages_has_a_fixed_version_too():
    here = Path(__file__).parents[1]
    listed = (here / "server" / "build.txt").read_text()
    pins = set(re.findall(r"^([\w.-]+==[\w.]+)", listed, re.M))
    assert listed.count("--hash=sha256:") == 2 * len(pins) >= 10
    for file in (here / "pyproject.toml", here.parent / "pyproject.toml"):
        settings = tomllib.loads(file.read_text())
        assert set(settings["tool"]["uv"]["build-constraint-dependencies"]) == pins
        assert set(settings["build-system"]["requires"]) <= pins


def test_setup_and_download_take_only_fixed_versions(script):
    """The names of versions on the internet can lead to other files later."""
    home = script.folder
    tools = {
        home / "tools/uv": 'echo "uv $*" >>did; [ "$1" != venv ] || mkdir -p .venv',
        home / ".venv/bin/hf": 'echo "hf $*" >>did',
    }
    for path, text in tools.items():
        path.write_text(f"#!/usr/bin/env bash\n{text}\n")
        path.chmod(0o755)
    storage = home / "a new disk"
    code, said = script.run("setup", "cu118", VLA_STORAGE=str(storage))
    assert code == 0, said
    did = (home / "did").read_text()
    assert "--require-hashes -r server/requirements-cu118.txt" in did and storage.is_dir()
    assert "--build-constraints server/build.txt" in did
    code, said = script.run("setup", "cu999", VLA_STORAGE=str(storage))
    assert code == 1 and "Use cu126" in said

    (home / "did").unlink()
    code, said = script.run("download", VLA_STORAGE=str(storage))
    assert code == 0, said
    fetched = (home / "did").read_text().splitlines()
    assert len(fetched) == 4
    assert all(re.search(r"--revision [0-9a-f]{40}( |$)", line) for line in fetched)
    for repository in status.TOKENIZERS.values():
        note = storage / "cache/huggingface/hub" / f"models--{repository.replace('/', '--')}"
        version = (note / "refs/main").read_text()  # so it is found by its name, without internet
        assert any(f"{repository} --revision {version} " in line for line in fetched)


@pytest.mark.parametrize("build", ["cu126", "cu118"])
def test_the_gpu_computer_gets_the_versions_that_were_tested(build):
    """If this fails: run server/pin.sh."""
    home = Path(__file__).parents[1]
    named = re.compile(r"^([a-z0-9-]+)==([^ ;+]+)", re.M | re.I)
    there = dict(named.findall((home / f"server/requirements-{build}.txt").read_text()))
    locked = re.findall(
        r'^name = "([^"]+)"\nversion = "([^"]+)"', (home / "uv.lock").read_text(), re.M
    )
    same = {name for name, version in locked if there.get(name) == version}
    other = {n for n in there if n not in same and not n.startswith(("nvidia-", "cuda-"))}
    assert other <= {"torch", "torchvision", "torchcodec", "triton"} and len(same) > 90
