"""The model on another computer: LeRobot's real server and connection, with a made-up model."""

import json
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from operator_keys import Operator

pytest.importorskip("zenoh")
pytest.importorskip("lerobot.remote_inference")

from scripted_server import DISTANCE_DEG, START_DEG, recorded

from vla_fr5 import run_model
from vla_fr5.config import ConfigError, load_config
from vla_fr5.drivers import with_mocks
from vla_fr5.episodes import Episode
from vla_fr5.interfaces import DriverError
from vla_fr5.recorder import NO, QUIT, START_STOP, YES
from vla_fr5.remote_model import LeRobotModel, endpoint
from vla_fr5.run_model import Guide
from vla_fr5.trials import RESULTS

CAMERAS = {"overhead": (48, 64), "wrist": (48, 64)}
SMALL = [f"cameras.{c}.{s}" for c in CAMERAS for s in ("width=64", "height=48")]
KINDS = {
    "good": {"delay_s": 0.1},
    "short": {"delay_s": 0.1, "steps": 16},
    "rtc": {"delay_s": 0.1, "rtc": True},
    "crash": {"crash_after": 2},
    "slow": {"slow_after": 1},
    "jump": {"bad_after": 1, "offset_deg": 40.0},
    "fragile": {},
    "stuck": {},
}


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    """All servers at once, because each needs some seconds to load."""
    folder, ports, processes = tmp_path_factory.mktemp("servers"), {}, {}
    for kind, options in KINDS.items():
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            ports[kind] = free.getsockname()[1]
        options = {"cameras": {n: list(s) for n, s in CAMERAS.items()}, **options}
        options["log"] = str(folder / kind)
        processes[kind] = subprocess.Popen(
            [sys.executable, Path(__file__).parent / "scripted_server.py", str(ports[kind]),
             json.dumps(options)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )  # fmt: skip
    for process in processes.values():
        assert process.stdout and process.stdout.readline() == "ready\n"
    yield ports, processes, folder
    for process in processes.values():
        process.kill()
        process.wait()


def heard(servers, kind):
    """What a server was asked."""
    lines = (servers[2] / kind).read_text().splitlines()
    return [json.loads(line) for line in lines]


def client(servers, kind="good", **changes):
    options = {"robot": "mock", "fps": 30, "cameras": CAMERAS, **changes}
    return LeRobotModel(f"tcp/127.0.0.1:{servers[0][kind]}", **options)


def seen(deg=START_DEG, gripper=1.0, **pictures):
    values = {"observation.state": np.append(np.radians(deg), gripper).astype(np.float32)}
    for camera, (height, width) in CAMERAS.items():
        level = pictures.get(camera, 0)
        picture = np.full((height, width, 3), level, np.uint8)
        values[f"observation.images.{camera}"] = picture
    return values


# --- one prediction -------------------------------------------------------------------------------


def test_the_server_gets_exactly_what_the_robot_saw(servers):
    model = client(servers)
    model.connect()
    try:
        answer, delay = model.predict(seen(overhead=200, wrist=50, gripper=0.25), "pick it up", 15)
    finally:
        model.close()
    asked = [line for line in heard(servers, "good") if "task" in line][-1]
    assert asked["task"] == "pick it up"
    assert asked["state"] == pytest.approx([*np.radians(START_DEG), 0.25])
    assert asked["pictures"] == {"observation.images.overhead": 200, "observation.images.wrist": 50}
    assert answer.shape == (15, 7) and 0.1 < delay < 0.3
    assert np.degrees(answer[:, 0]) == pytest.approx(recorded(0.03 + np.arange(15) / 30), abs=0.01)
    assert model.horizon_s == pytest.approx(50 / 30) and model.identity() == ""


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"robot": "fr5"}, "emantic"),
        ({"cameras": {**CAMERAS, "wrist": (480, 640)}}, "observation.images.wrist"),
        ({"cameras": {"overhead": (48, 64)}}, "needs observation.images.wrist"),
        ({"fps": 15}, "interval|rate|fps"),
        ({"mode": "rtc"}, "mode|rtc"),
        ({"name": "other"}, "other"),
    ],
)
def test_a_model_for_another_robot_is_refused(servers, changes, reason, monkeypatch):
    monkeypatch.setattr("vla_fr5.remote_model.CONNECT_TIMEOUT_S", 2.0)
    model = client(servers, **changes)
    with pytest.raises(DriverError, match=reason):
        model.connect()


def test_a_model_cannot_make_old_pictures_count_as_new(servers, monkeypatch):
    """How old a picture may be depends on how far the model predicts, and the server says that."""
    monkeypatch.setattr("vla_fr5.remote_model.LONGEST_PREDICTION_S", 1.5)
    model = client(servers)
    with pytest.raises(DriverError, match=r"predicts 1.66667 s ahead. More than 1.5 s"):
        model.connect()


def test_an_extra_camera_on_the_robot_is_not_a_problem(servers):
    model = client(servers, cameras={**CAMERAS, "side": (48, 64)})
    model.connect()
    try:
        model.predict({**seen(), "observation.images.side": np.zeros((48, 64, 3))}, "a", 1)
    finally:
        model.close()


def test_compressed_pictures_arrive_too(servers):
    model = client(servers, jpeg_quality=90)
    model.connect()
    try:
        model.predict(seen(overhead=200), "a", 1)
    finally:
        model.close()
    asked = [line for line in heard(servers, "good") if "task" in line][-1]
    assert asked["pictures"]["observation.images.overhead"] == pytest.approx(200, abs=3)


@pytest.fixture
def home(monkeypatch):
    """A short path, because the name of a socket may have only about 100 letters."""
    folder = Path(tempfile.mkdtemp(prefix="vla-", dir="/tmp"))
    monkeypatch.setenv("HOME", str(folder))
    yield folder
    shutil.rmtree(folder)


def test_the_model_is_reached_through_a_file_of_ones_own(home):
    """With a port, every other user of the robot computer could answer in place of the model."""
    assert load_config().model.address == "private"
    where = endpoint("private")
    assert where == f"unixsock-stream/{home}/.vla-fr5/model"
    assert (home / ".vla-fr5").stat().st_mode & 0o777 == 0o700
    options = json.dumps({"cameras": {n: list(s) for n, s in CAMERAS.items()}})
    server = subprocess.Popen(
        [sys.executable, Path(__file__).parent / "scripted_server.py", where, options],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )  # fmt: skip
    try:
        assert server.stdout and server.stdout.readline() == "ready\n"
        model = LeRobotModel("private", "mock", 30, CAMERAS)
        model.connect()
        assert model.horizon_s == pytest.approx(50 / 30)
        model.close()
    finally:
        server.kill()
        server.wait()


def test_a_folder_that_others_can_enter_is_not_used(home):
    (home / ".vla-fr5").mkdir()
    (home / ".vla-fr5").chmod(0o755)
    with pytest.raises(DriverError, match="chmod 700"):
        LeRobotModel("private", "mock", 30, CAMERAS).connect()


def test_without_a_server_it_says_what_to_check(monkeypatch):
    monkeypatch.setattr("vla_fr5.remote_model.CONNECT_TIMEOUT_S", 2.0)
    model = LeRobotModel("tcp/127.0.0.1:1", "mock", 30, CAMERAS)
    began = time.monotonic()
    with pytest.raises(
        DriverError, match=r"No model answers(?s:.*)second terminal(?s:.*)Details: "
    ):
        model.connect()
    assert time.monotonic() - began < 5


# --- moving the (made-up) FR5 ---------------------------------------------------------------------


@pytest.fixture
def start(servers, tmp_path, monkeypatch):
    """`vla-fr5 run` with a served model. Returns exit code, text, the trials, and every step."""

    def start(kind, *script, slower=1, during=None, **options):
        config = with_mocks(load_config(overrides=[*SMALL, "tasks=[move]"]))
        address = f"tcp/127.0.0.1:{servers[0][kind]}"
        config = replace(
            config,
            model=replace(config.model, driver="lerobot", address=address, options=options),
        )
        operator, shown, steps = Operator(*script), [], []
        step = Guide.step

        def noted(self, allowed, *rest):
            target = step(self, allowed, *rest)
            command = rest[2]["command_deg"][0]
            steps.append((time.monotonic(), allowed, command, np.degrees(target[0]), self.opening))
            if during and allowed:
                during(len([s for s in steps if s[1]]))
            return target

        def show(text):
            shown.append(text)
            operator.show(text)

        monkeypatch.setattr(Guide, "step", noted)
        folder = tmp_path / "results"
        code = run_model.run_model(
            config, folder, True, slower, keys=operator.key, show=show, ask=lambda _: "run"
        )
        assert not operator.script, "".join(shown)[-3000:]
        lines = (folder / RESULTS).read_text().splitlines()
        return code, "".join(shown), [json.loads(line) for line in lines], steps

    return start


def script(wait_for, seconds=0.0, verdict=YES):
    return [("Space: start", 0, START_STOP), (wait_for, seconds, verdict)]


@pytest.mark.parametrize(
    ("kind", "options"), [("good", {}), ("short", {}), ("rtc", {"mode": "rtc"})]
)
def test_a_perfect_model_repeats_the_recorded_movement(servers, start, kind, options):
    """The same time as in the recording, and no jerk where two predictions meet."""
    code, _, trials, steps = start(
        kind, ("Space: start", 0, START_STOP), ("The model runs", 6.5, START_STOP),
        ("Did it", 0, YES), ("Space: start", 0, QUIT), **options,
    )  # fmt: skip
    assert code == 0 and trials[0]["waits"] == 0 and trials[0]["model"] == "student"
    run = np.array([s[:4] for s in steps if s[1]], float)
    moving = (run[:, 2] > 1) & (run[:, 2] < DISTANCE_DEG - 1)
    took = np.ptp(run[moving, 0])
    fine = np.arange(0, 8, 0.001)
    path = recorded(fine)
    assert took == pytest.approx(np.ptp(fine[(path > 1) & (path < DISTANCE_DEG - 1)]), rel=0.08)
    assert np.diff(run[:, 3]).min() > -0.2  # degrees that a target steps back
    assert run[-1, 2] == pytest.approx(DISTANCE_DEG, abs=0.3)
    assert {s[4] for s in steps if s[1]} == {None, 1.0}  # the model says 1.4
    asked = [line for line in heard(servers, kind) if "task" in line]
    assert len(asked) > 5 and asked[-1]["task"] == "move"
    assert asked[-1]["mode"] == ("rtc_guided" if options else "chunk")
    assert trials[0]["settings"]["model"]["options"] == options


def test_a_model_that_crashes_stops_the_fr5(start):
    code, text, trials, steps = start("crash", *script(r"out of memory \(made up\)", 0.5, NO))
    assert code == 1 and "Fix the cause" in text
    assert "out of memory" in trials[0]["ended"]
    assert steps[-1][2] == pytest.approx(steps[-10][2], abs=1e-6)


def test_a_model_that_becomes_too_slow_stops_the_fr5(start):
    code, _, trials, steps = start("slow", *script("model stopped", 0.3, NO))
    assert code == 1 and "starvation" in trials[0]["ended"]
    run = [s for s in steps if s[1]]
    # One prediction lasts 1.7 s. Then the FR5 waits for 1 s before it gives up.
    assert run[-1][0] - run[0][0] == pytest.approx(2.8, abs=0.5)
    assert run[-1][2] == pytest.approx(run[-15][2], abs=0.01)


def test_a_model_that_jumps_is_stopped_before_the_fr5_follows(start):
    code, _, trials, _ = start(
        "jump", *script("wanted to go too far", 0.3, NO), ("Space: start", 0, QUIT)
    )
    assert code == 0 and "too far away" in trials[0]["ended"]


@pytest.mark.parametrize(("kind", "what"), [("fragile", signal.SIGKILL), ("stuck", signal.SIGSTOP)])
def test_a_lost_connection_stops_the_fr5(servers, start, kind, what):
    process = servers[1][kind]

    def during(steps):
        if steps == 20:
            process.send_signal(what)

    code, _, trials, steps = start(kind, *script("model stopped", 0.3, NO), during=during)
    run = [s for s in steps if s[1]]
    assert code == 1 and trials[0]["success"] is False
    assert run[-1][0] - run[20][0] < 3.2  # the rest of the prediction, and one wait
    assert steps[-1][2] == pytest.approx(steps[-5][2], abs=1e-6)  # and then it stands still


# --- check-model ----------------------------------------------------------------------------------

check = pytest.importorskip("vla_fr5.check_model")


def episode(steps=90, number=0, **options):
    t = np.arange(steps) / 30
    action = np.tile(np.append(START_DEG, 1.0), (steps, 1))
    state = action.copy()
    action[:, 0] = START_DEG[0] + recorded(t)
    state[:, 0] = START_DEG[0] + recorded(np.maximum(t - 0.03, 0))
    return Episode(number, "move", 30, state, action, t, **options)


def test_moments_leave_enough_time_after_them():
    assert check.moments(episode(90), 5) == [0, 19, 38, 56, 75]
    assert check.moments(episode(10), 5) == [0]


def test_comparison_in_degrees():
    e = episode(90)
    answer = np.append(np.radians(START_DEG), 0.0) * np.ones((15, 1))
    answer[:, 0] = np.radians(e.action[30:45, 0] + 6)
    joints, still, closed, opened = check.compare(answer, e, 30)
    assert joints == pytest.approx(1.0) and still > 0.2
    assert closed[1] + opened[1] == 15 and closed[0] == closed[1] and opened[0] == 0
    joints, still, closed, opened = check.compare(answer, e, 80)  # only ten steps are left
    assert np.isfinite([joints, still]).all() and closed[1] + opened[1] == 10


def test_the_verdict():
    good = check.Comparison(0, "a", 1.0, 3.0, (3, 3), (12, 12), 0.1)
    assert check.judge([good], 1.67)[0]
    assert "TOO SLOW" in check.judge([replace(good, delay_s=0.25)], 0.53)[1]
    fine, text = check.judge([replace(good, delay_s=0.25)], 0.53, slower=2)
    assert fine and "1.06 s ahead at 2 times slower" in text
    assert "NOT USABLE" in check.judge([replace(good, joint_deg=3.1)], 1.67)[1]
    # The joints are perfect, and the gripper is wrong every time.
    fine, text = check.judge([replace(good, closed=(0, 3), opened=(0, 12))], 1.67)
    assert not fine and text.count("NOT USABLE: where the gripper") == 2
    assert check.judge([replace(good, closed=(8, 10), opened=(8, 10))], 1.67)[0]


def test_a_model_that_never_closes_the_gripper_is_not_usable():
    """It is right in 80% of all steps, because the gripper is open nearly all the time."""
    never = check.Comparison(0, "a", 1.0, 3.0, (0, 3), (12, 12), 0.1)
    fine, text = check.judge([never], 1.67)
    assert not fine and "is closed in the recording, the model says so in only 0%" in text
    unknown = replace(never, closed=(0, 0))
    assert "never closed in these moments" in check.judge([unknown], 1.67)[1]


def test_check_model_with_a_recording(servers, tmp_path, monkeypatch, capsys):
    from vla_fr5.episodes import Recording

    e = episode(videos={"overhead": "overhead", "wrist": "wrist"})
    monkeypatch.setattr(check, "load", lambda _: Recording(tmp_path, "mock", [e]))
    levels = {"overhead": 100, "wrist": 30}
    monkeypatch.setattr(
        check, "pictures",
        lambda video, fps, colours: (
            np.full((48, 64, 3), levels[video] + i, np.uint8) for i in range(90)
        ),
    )  # fmt: skip
    config = load_config(overrides=[*SMALL, f"model.address=tcp/127.0.0.1:{servers[0]['good']}"])
    assert check.run_check_model(config, tmp_path)
    text = capsys.readouterr().out
    assert "joints  0.0" in text and "gripper right: " in text and "100%" in text and "OK." in text
    asked = [line for line in heard(servers, "good") if "task" in line][-5:]
    pictures = [line["pictures"]["observation.images.overhead"] for line in asked]
    assert pictures == [100, 119, 138, 156, 175]  # the picture of the same moment

    with pytest.raises(ConfigError, match="no episode 7"):
        check.run_check_model(config, tmp_path, only=[7])
    wide = load_config(overrides=[*SMALL, "cameras.wrist.width=320"])
    wide = replace(wide, model=replace(config.model))
    with pytest.raises((ConfigError, DriverError), match="wrist"):
        check.run_check_model(wide, tmp_path)
