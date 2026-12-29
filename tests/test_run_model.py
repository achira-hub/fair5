"""The whole `run` command with stand-ins, and the rules for when a model may move the FR5."""

import json
import time
from dataclasses import fields, replace

import numpy as np
import pytest
from conftest import with_table
from operator_keys import Operator, Terminal

from vla_fr5 import drivers, run_model
from vla_fr5.config import CAP_LEADER_GAP_DEG, ConfigError, load_config
from vla_fr5.controller import Reason, State
from vla_fr5.drivers import with_mocks
from vla_fr5.interfaces import Frame
from vla_fr5.loop import SNAPSHOT
from vla_fr5.mocks import READY_POSE_DEG, MockModel
from vla_fr5.practice import new_panel, with_screen_pedal
from vla_fr5.recorder import NO, QUIT, START_STOP, YES
from vla_fr5.run_model import Guide, check_setup, model_config
from vla_fr5.start_pose import StartPose
from vla_fr5.trials import RESULTS, Stage

SMALL = [f"cameras.{c}.{s}" for c in ("overhead", "wrist") for s in ("width=64", "height=48")]
IMAGE = Frame(np.zeros((48, 64, 3), np.uint8), 1.0, 1)
TRIAL = [(r"Space: start", 0, START_STOP), (r"The model runs", 1.0, START_STOP)]


def settings(*extra, hold="[[1.0, 60]]"):
    config = with_mocks(load_config(overrides=[*SMALL, "tasks=[move]", *extra]))
    hold_button = replace(config.inputs.hold, options={"held_s": json.loads(hold)})
    return replace(config, inputs=replace(config.inputs, hold=hold_button))


def spied(config, tmp_path):
    """The same settings, with an FR5 that counts as real, and writes down what is done to it."""
    log, button = str(tmp_path / "log"), config.inputs.hold
    config = with_table(config)
    return replace(
        config,
        follower=replace(config.follower, driver="spy:SpyFollower", options={"log": log}),
        gripper=replace(config.gripper, driver="spy:SpyGripper", options={"log": log}),
        model=replace(config.model, driver="spy:SpyModel"),
        cameras={n: replace(c, driver="spy:SpyCamera") for n, c in config.cameras.items()},
        inputs=replace(config.inputs, hold=replace(button, driver="spy:SpyButton")),
    )


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Runs the program with a given model. Returns the exit code, the text, and each target."""

    def start(config, *script, model=None, motion=True, folder=tmp_path / "results", **options):
        operator, steps, shown = Operator(*script), [], []
        if model:
            monkeypatch.setattr(drivers, "make_model", lambda *_: model)
        step = Guide.step

        def noted(self, allowed, following, task, s, pictures, gripper):
            target = step(self, allowed, following, task, s, pictures, gripper)
            steps.append((allowed, following, s.copy(), np.degrees(target), self.opening))
            return target

        def show(text):
            shown.append(text)
            operator.show(text)

        monkeypatch.setattr(Guide, "step", noted)
        code = run_model.run_model(
            config, folder, motion, keys=operator.key, show=show,
            ask=lambda _: "run", **options,
        )  # fmt: skip
        assert not operator.script, operator.text[-3000:]
        return code, "".join(shown), steps

    return start


def results(tmp_path):
    lines = (tmp_path / "results" / RESULTS).read_text().splitlines()
    return [json.loads(line) for line in lines]


# --- the whole program ----------------------------------------------------------------------------


def test_two_trials_with_stand_ins(tmp_path, start):
    code, text, steps = start(
        spied(settings(hold="[[1.0, 2.8], [3.4, 60]]"), tmp_path),
        *TRIAL, ("Did it", 0, YES), *TRIAL, ("Did it", 0, NO),
        ("Space: start", 0, QUIT),
    )  # fmt: skip
    assert code == 0
    first, second = results(tmp_path)
    assert (first["success"], second["success"]) == (True, False)
    assert first["seconds"] == pytest.approx(1.0, abs=0.2) and first["model"] == "stand-in"
    assert first["slower"] == 1 and first["delay_ms"] == [100, 100] and first["waits"] == 0
    assert "1 of   2 =  50%" in text

    # Outside a trial the FR5 does not follow anything, although the pedal is held.
    outside = [s for s in steps if not s[0]]
    assert any(s[2]["hold"] for s in outside) and all(s[4] is None for s in outside)
    before = [s for s in steps[: next(i for i, s in enumerate(steps) if s[0])]]
    assert not any(s[2]["servo_on"] for s in before)
    moved = np.array([s[2]["command_deg"] for s in steps if s[0]])
    assert np.ptp(moved, axis=0) == pytest.approx(np.full(6, 5.2), abs=1.2)
    log = (tmp_path / "log").read_text().split()
    assert log[0] == "follower_connect" and log[-2:] == ["servo_end", "close"]


class AlwaysFar(MockModel):
    """Wants to go on by 7 degrees, from wherever the FR5 stands, and answers at once."""

    def step(self, seen, t, behind=0):
        return np.append(seen["observation.state"][:6] + np.radians([7, 0, 0, 0, 0, 0]), 1.0)


@pytest.mark.parametrize("how", ["key", "camera"])
def test_the_end_of_a_trial_stops_the_fr5_although_the_pedal_is_held(
    tmp_path, start, monkeypatch, how
):
    """It went on to the last target of the model, while the page asked how it had been."""
    from vla_fr5.camera import Cameras

    newest, count = Cameras.newest, [0]

    def pictures(self):
        count[0] += 1
        old = 0.3 * (how == "camera" and count[0] > 75)
        return {n: replace(p, t=p.t - old) for n, p in newest(self).items()}

    monkeypatch.setattr(Cameras, "newest", pictures)
    code, _, steps = start(
        settings(), *TRIAL[: 2 if how == "key" else 1], ("Did it", 1.0, NO),
        ("Space: start", 0, QUIT), model=AlwaysFar(),
    )  # fmt: skip
    last = max(i for i, s in enumerate(steps) if s[0])
    q = np.array([s[2]["command_deg"][0] for s in steps[last:]])
    speed = steps[last][2]["command_deg"][0] - steps[last - 1][2]["command_deg"][0]
    assert code == 0 and speed > 0.2  # it was on its way
    assert q[-1] - q[0] < 2.0 and q[-1] == q[-15]
    assert steps[-1][2]["hold"] and not steps[-1][2]["servo_on"]


def test_the_first_picture_of_a_trial_must_be_fresh_too(tmp_path, start, monkeypatch):
    """Only the later ones were looked at. The model could move the arm because of an old one."""
    from vla_fr5.camera import Cameras

    newest, asked = Cameras.newest, []

    def stale(self):
        found = newest(self)
        return {n: replace(p, t=p.t - 0.3 * (n == "wrist")) for n, p in found.items()}

    class Asked(AlwaysFar):
        def step(self, seen, t, behind=0):
            asked.append(t)
            return super().step(seen, t, behind)

    monkeypatch.setattr(Cameras, "newest", stale)
    code, text, steps = start(
        settings(), TRIAL[0], ("cannot start yet. The wrist camera", 2.0, NO),
        ("", 0, START_STOP), ("Space: start", 0, QUIT), model=Asked(),
    )  # fmt: skip
    assert code == 0 and not asked and "The model runs" not in text
    assert any(s[2]["hold"] for s in steps) and not any(s[2]["servo_on"] for s in steps)


def test_the_start_pose_of_the_recording_is_shown(tmp_path, start, monkeypatch):
    here, turn, asked = np.array(READY_POSE_DEG, float), np.array([20, 0, 0, 0, 0, 0]), []

    def poses(folder, tasks):
        asked.append((folder, tasks))
        return {"move": StartPose(here + turn, here + turn, here + turn)}

    monkeypatch.setattr(run_model, "read_start_poses", poses)
    code, text, _ = start(
        settings(), ("turn J1", 0, START_STOP), ("The model runs", 1.0, START_STOP),
        ("Did it", 0, YES), ("Space: start", 0, QUIT), recording=tmp_path / "cube",
    )  # fmt: skip
    assert code == 0 and asked == [(tmp_path / "cube", ("move",))]
    assert f"Bring the FR5 to this pose (J1 {here[0] + 20:.0f}" in text
    assert "start pose: turn J1 by +20 deg" in text
    assert "hardly moved" not in text and results(tmp_path)[0]["moved_deg"] > 2


def test_a_trial_that_was_stopped_early_gets_no_wrong_hint(tmp_path, start):
    _, text, _ = start(
        settings(), TRIAL[0], ("The model runs", 0.2, START_STOP), ("Did it", 0, NO),
        ("Space: start", 0, QUIT),
    )  # fmt: skip
    assert "hardly moved" not in text


def test_a_model_that_does_not_begin_is_named(tmp_path, start):
    class Still(MockModel):
        def step(self, seen, t, behind=0):
            return np.append(seen["observation.state"][:6], 1.0)

    code, _, _ = start(
        settings(), TRIAL[0], ("The model runs", 3.2, START_STOP),
        ("hardly moved(?s:.*)Did it", 0, NO), ("Space: start", 0, QUIT),
        model=Still(),
    )  # fmt: skip
    assert code == 0 and results(tmp_path)[0]["moved_deg"] < 0.5


def test_releasing_the_pedal_stops_the_model(tmp_path, start):
    code, text, _ = start(
        settings(hold="[[1.0, 2.5]]"), TRIAL[0], ("Did it", 0, YES), ("Space: start", 0, QUIT)
    )
    assert code == 0 and "Hold the pedal" in text
    assert results(tmp_path)[0]["seconds"] == pytest.approx(1.5, abs=0.3)


def test_a_model_that_fails_stops_the_fr5_and_the_program(tmp_path, start):
    class Failing(MockModel):
        def step(self, seen, t, behind=0):
            if self._steps == 20:
                self.failure = "the model stopped: out of memory"
            return super().step(seen, t, behind)

    code, text, steps = start(
        spied(settings(), tmp_path), TRIAL[0], ("out of memory", 0.5, NO), model=Failing()
    )
    assert code == 1
    assert "Fix the cause" in text and "out of memory" in results(tmp_path)[0]["ended"]
    speed = np.diff([s[2]["command_deg"][0] for s in steps[-5:]])
    assert np.abs(speed).max() < 1e-6
    assert steps[-1][2]["servo_on"] == 0


def test_a_model_that_wants_too_much_is_stopped_but_may_try_again(tmp_path, start):
    class Jumping(MockModel):
        def step(self, seen, t, behind=0):
            answer = super().step(seen, t, behind)
            if answer is not None and self._steps > 15:
                answer[1] += np.radians(20)
            return answer

    code, text, steps = start(
        settings(), TRIAL[0], ("wanted to go too far", 0.3, NO), ("Space: start", 0, QUIT),
        model=Jumping(),
    )  # fmt: skip
    assert code == 0 and "Did it succeed?" in text
    moved = np.array([s[2]["command_deg"][1] for s in steps if np.isfinite(s[2]["command_deg"][1])])
    assert np.ptp(moved) < 2.5


def test_a_camera_that_stops_ends_the_trial(tmp_path, start, monkeypatch):
    from vla_fr5.camera import Cameras

    newest, count = Cameras.newest, [0]

    def stale(self):
        count[0] += 1
        pictures = newest(self)
        if count[0] > 75:
            pictures["wrist"] = replace(pictures["wrist"], t=pictures["wrist"].t - 0.3)
        return pictures

    monkeypatch.setattr(Cameras, "newest", stale)
    code, _, _ = start(
        settings(), TRIAL[0], ("wrist camera gave no new picture", 0, NO),
        ("Space: start", 0, QUIT),
    )  # fmt: skip
    assert code == 0 and "wrist camera" in results(tmp_path)[0]["ended"]


@pytest.mark.parametrize("t", [99.8, 100.1, float("nan")])
def test_a_picture_that_is_old_or_from_the_future_makes_the_model_blind(t):
    from vla_fr5.run_model import _blind

    s = np.zeros((), SNAPSHOT)
    s["t"] = 99.999
    picture = Frame(np.zeros((4, 4, 3), np.uint8), 99.95, 1)
    assert _blind(100.0, s[()], {"wrist": picture}, 0.15, 0.0) == ""
    assert "wrist" in _blind(100.0, s[()], {"wrist": replace(picture, t=t)}, 0.15, 0.0)
    s["t"] = t
    assert "control loop" in _blind(100.0, s[()], {"wrist": picture}, 0.15, 0.0)


def test_a_dry_run_shows_the_model_the_real_pose_and_keeps_nothing(tmp_path, start):
    seen = []

    class Watching(MockModel):
        def step(self, seen_now, t, behind=0):
            seen.append(np.degrees(seen_now["observation.state"][:6]))
            return super().step(seen_now, t, behind)

    code, text, steps = start(
        spied(settings(), tmp_path), *TRIAL, ("stood still(?s:.*)Space: start", 0, QUIT),
        model=Watching(wave_deg=8), motion=False,
    )  # fmt: skip
    assert code == 0 and "Dry run" in text and "THE FR5 WILL MOVE" not in text
    assert np.allclose(seen, READY_POSE_DEG, atol=0.01)  # the real one never moves
    assert np.ptp([s[2]["follower_deg"][0] for s in steps if s[0]]) > 1  # the pretended one does
    assert not (tmp_path / "results").exists()
    assert "servo" not in (tmp_path / "log").read_text()


def test_nothing_moves_without_the_typed_word(tmp_path):
    shown = []
    code = run_model.run_model(
        spied(settings(), tmp_path), tmp_path / "r", True, show=shown.append, ask=lambda _: "yes"
    )
    assert code == 1 and "Nothing moved" in shown[-1]
    assert not (tmp_path / "log").exists()


def test_ctrl_c_ends_a_trial_in_an_orderly_way(tmp_path, start):
    running = []

    class Noting(MockModel):
        def step(self, seen, t, behind=0):
            running.append(1)
            return super().step(seen, t, behind)

    code, _, _ = start(
        spied(settings(), tmp_path), TRIAL[0], model=Noting(), stop=lambda: len(running) > 10
    )
    assert code == 0
    assert (tmp_path / "log").read_text().split()[-2:] == ["servo_end", "close"]


def test_the_whole_command_in_a_real_terminal(tmp_path):
    small = [x for s in [*SMALL, "tasks=[move]"] for x in ("--set", s)]
    with Terminal("run", "--mock", *small, str(tmp_path / "results")) as terminal:
        terminal.wait_for('Type "run" to go on:')
        terminal.type("run\n")
        for wanted, key in (
            ("Space: start", " "), ("The model runs", " "), ("Did it succeed?", "y"),
            ("Trial 2", "q"),
        ):  # fmt: skip
            terminal.wait_for(wanted)
            terminal.type(key)
        terminal.wait_for("1 of   1 = 100%")
        assert terminal.ends() == 0
        assert terminal.waits_for_enter()
    assert results(tmp_path)[0]["success"] is True


# --- the settings ---------------------------------------------------------------------------------


def test_a_real_fr5_needs_a_real_model_and_real_cameras():
    config = load_config(overrides=["follower.driver=spy:SpyFollower"])
    real = replace(
        config, cameras={n: replace(c, driver="spy:SpyCamera") for n, c in config.cameras.items()}
    )
    assert check_setup(real, enable_motion=False) == "fr5"
    with pytest.raises(ConfigError, match=r"gripper\.driver: still a mock"):
        check_setup(real, enable_motion=True)
    with pytest.raises(ConfigError, match=r"cameras\.wrist\.driver.*still a mock"):
        check_setup(replace(real, cameras=with_mocks(config).cameras), enable_motion=False)
    with pytest.raises(ConfigError, match=r"model\.driver: still a mock"):
        check_setup(replace(real, model=with_mocks(config).model), enable_motion=False)
    assert check_setup(with_mocks(config), enable_motion=True) is None


def test_an_open_address_is_refused_before_anybody_there_is_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(drivers, "make_model", lambda *_: 1 / 0)
    config = spied(settings("model.address=tcp/127.0.0.1:7447"), tmp_path)
    config = replace(config, model=replace(config.model, driver="lerobot"))
    with pytest.raises(ConfigError, match="it must be `private`"):
        run_model.run_model(config, tmp_path / "results", True, ask=lambda _: "run")


def test_a_model_needs_all_joints_a_camera_and_a_folder():
    with pytest.raises(ConfigError, match="all six joints"):
        check_setup(settings("motion.joints=[6]"), True)
    with pytest.raises(ConfigError, match="at least one camera"):
        check_setup(replace(settings(), cameras={}), True)
    with pytest.raises(ConfigError, match="folder for the results"):
        run_model.run_model(settings(), None, True)


def test_only_what_leads_the_fr5_changes_and_no_limit_gets_wider():
    before = settings("mapping.sign=[1, -1, 1, 1, 1, 1]", "mapping.offset_deg=[0, 90, 0, 0, 0, 0]")
    after = model_config(before, enable_motion=True)
    assert after.mapping.sign == (1,) * 6 and after.mapping.offset_deg == (0,) * 6
    assert after.safety.max_leader_gap_deg == 8 < before.safety.max_leader_gap_deg
    assert (after.limits, after.motion, after.workspace, after.inputs, after.follower) == (
        before.limits, before.motion, before.workspace, before.inputs, before.follower,
    )  # fmt: skip
    changed = {"max_leader_gap_deg": 8, "leader_max_age_s": 0.1}
    assert replace(after.safety, **changed) == replace(before.safety, **changed)
    assert model_config(before, False).safety.max_leader_gap_deg == CAP_LEADER_GAP_DEG


# --- from answers to targets ----------------------------------------------------------------------


class Scripted(MockModel):
    def __init__(self, *answers) -> None:
        super().__init__()
        self.answers, self.behind, self.started = list(answers), [], 0

    def start(self, task):
        self.started += 1

    def step(self, seen, t, behind=0):
        self.behind.append(behind)
        return self.answers.pop(0)


def snapshot(command=0.0, follower=0.0):
    s = np.zeros((), SNAPSHOT)
    s["command_deg"], s["follower_deg"], s["actual_deg"] = command, follower, follower
    s["follower_t"] = 2.0
    return s


def answer(deg, gripper=1.0):
    return np.append(np.radians(np.full(6, float(deg))), gripper)


def go(guide, s=None, allowed=True, following=True):
    target = guide.step(allowed, following, "move", s or snapshot(), {"wrist": IMAGE}, 1.0)
    return np.degrees(target[0])


def test_the_first_target_is_where_the_fr5_stands():
    guide = Guide(Scripted(None, answer(3)))
    go(guide, snapshot(follower=12), allowed=False, following=False)
    assert go(guide) == pytest.approx(12)  # no answer yet
    assert go(guide) == pytest.approx(3)


def test_it_stays_at_the_last_target_while_the_model_is_late():
    guide = Guide(Scripted(answer(1), None, None, answer(2), None))
    assert [go(guide) for _ in range(5)] == pytest.approx([1, 1, 1, 2, 2])
    assert guide.waits == 2


def test_an_answer_that_is_no_number_is_never_used():
    bad = answer(5)
    bad[3] = np.nan
    guide = Guide(Scripted(answer(1), bad))
    assert [go(guide) for _ in range(2)] == pytest.approx([1, 1])


def test_the_gripper_value_is_kept_between_0_and_1():
    guide = Guide(Scripted(answer(1, 1.4), answer(1, -0.2), answer(1, 0.3)))
    openings = []
    for _ in range(3):
        go(guide)
        openings.append(guide.opening)
    assert openings == pytest.approx([1.0, 0.0, 0.3])


def test_the_gripper_acts_when_the_arm_gets_there():
    model = Scripted(*(answer(i, gripper=1.0 if i < 3 else 0.0) for i in range(1, 7)), None, None)
    guide = Guide(model)
    openings = []
    for command in (0, 0, 1, 2, 2.4, 2.6, 3, 6):  # closed from target 3 on
        go(guide, snapshot(command=command))
        openings.append(guide.opening)
    assert openings == [1, 1, 1, 1, 1, 0, 0, 0]


@pytest.mark.parametrize("state", list(State))
@pytest.mark.parametrize("hold", [True, False])
def test_an_answer_that_comes_after_the_pedal_was_released_moves_no_gripper(state, hold):
    """The model is asked while the pedal is down, and its answer comes when the arm stops already.
    The thread of the gripper looks at the newest state, and not at the one of the question."""
    guide = Guide(Scripted(answer(1, 0.0)))
    go(guide)
    now = snapshot()
    now["state"], now["hold"] = state, hold
    assert guide.opening == 0.0
    assert guide.opening_now(now) == (0.0 if state is State.FOLLOWING and hold else None)


def test_the_gripper_stays_as_it_is_once_the_pedal_is_released(tmp_path, start, monkeypatch):
    """The whole program. The first answer of the model says "close". While it thinks, the person
    releases the pedal, so the answer comes too late."""
    panel = new_panel(tmp_path)
    looks, reasons, opening_now = [], set(), Guide.opening_now

    class Slow(MockModel):
        def step(self, seen, t, behind=0):
            if self._steps == 0:
                panel["pedal"] = 0
                time.sleep(0.2)
            wanted = super().step(seen, t, behind)
            return np.append(seen["observation.state"][:6] if wanted is None else wanted[:6], 0.0)

    def look(self, now):
        looks.append((State(int(now["state"])), self.opening, opening_now(self, now)))
        return looks[-1][2]

    def person(s, pictures, trials, guide, gripper):
        reasons.add(Reason(int(s["reason"])))
        if trials.stage is Stage.WAITING:
            panel["pedal"] = 1
        elif guide.opening == 0:
            time.sleep(0.1)  # the page takes its time, and the gripper has a thread of its own

    monkeypatch.setattr(Guide, "opening_now", look)
    start(
        with_screen_pedal(settings(), panel.path), TRIAL[0], ("Did it", 0.5, NO),
        ("Space: start", 0, QUIT), model=Slow(), watch=person,
    )  # fmt: skip
    late = [given for state, wanted, given in looks if state is not State.FOLLOWING and wanted == 0]
    assert late and set(late) == {None}, reasons


def test_after_a_pause_the_model_starts_again_from_where_the_fr5_is():
    model = Scripted(answer(1), answer(9))
    guide = Guide(model)
    go(guide)
    assert go(guide, snapshot(follower=4), allowed=False, following=True) == pytest.approx(1)
    assert guide.opening is None
    assert go(guide, snapshot(follower=4), allowed=False, following=False) == pytest.approx(4)
    go(guide)
    assert model.started == 2


def test_slower_asks_the_model_less_often():
    model = Scripted(*(answer(i) for i in range(3)))
    guide = Guide(model, slower=3)
    assert [go(guide) for _ in range(9)] == pytest.approx([0, 0, 0, 1, 1, 1, 2, 2, 2])


def test_the_model_is_told_how_far_the_fr5_trails():
    model = Scripted(*(answer(i) for i in range(1, 7)))
    guide = Guide(model)
    for command in (0, 0, 0, 1.1, 2.9, 5):
        go(guide, snapshot(command=command))
    # Targets before each step: none, 1, 1-2, 1-3, 1-4, 1-5.
    assert model.behind == [0, 1, 2, 3, 2, 1]


def test_standing_still_does_not_count_as_trailing():
    model = Scripted(*(answer(1) for _ in range(5)))
    guide = Guide(model)
    for _ in range(5):
        go(guide, snapshot(command=1))
    assert model.behind == [0, 1, 1, 1, 1]


@pytest.mark.parametrize("noise", [0.0, 0.02, 0.2])
def test_the_gripper_never_opens_again_while_the_arm_trembles(noise):
    """The arm stands still to grasp, and the model says "close" once. An older target may then be
    the nearest again, but it is over."""
    for seed in range(20):
        chance = np.random.default_rng(seed)
        targets = [5 + chance.normal(0, noise) for _ in range(60)]
        guide = Guide(Scripted(*(answer(q, float(i < 30)) for i, q in enumerate(targets))))
        openings = []
        for i in range(60):
            go(guide, snapshot(command=targets[max(0, i - 4)]))
            openings.append(guide.opening)
        assert np.count_nonzero(np.diff(openings)) == 1 and openings[-1] == 0


def paced(rate, seconds=6.0, fps=30):
    pace = run_model.Pace(fps)
    pace.begin()
    for i in range(round(rate * seconds)):
        pace.step(100 + i / rate)
    return pace


def test_the_pace_of_the_model_is_measured():
    assert not paced(30).whole() and not paced(30).now()
    assert paced(29).steps_per_s == pytest.approx(29) and not paced(29).whole()
    for wrong in (24, 40):  # a camera in weak light, and one that gives more than was asked for
        assert f"{wrong:.1f} steps a second instead of 30" in paced(wrong).now()
    assert paced(28).whole() and not paced(28).now()  # a little off: it ends, but does not count
    assert not paced(10, seconds=0.5).whole() and paced(10, seconds=0.5).steps_per_s is None


def test_a_slow_camera_ends_the_trial_and_it_does_not_count(tmp_path, start):
    """The movement was slower than in the recordings, and nothing said so."""
    config = settings("cameras.overhead.fps=20")
    script = [(r"Space: start", 0, START_STOP), (r"does not count\. Space", 0, YES),
              (r"Trial 2", 0, QUIT)]  # fmt: skip
    code, text, _ = start(config, *script)
    [trial] = results(tmp_path)
    assert code == 0 and "wrong speed" in text
    assert trial["counted"] is False and trial["success"] is None
    assert trial["steps_per_s"] == pytest.approx(20, abs=1.5)


def test_every_setting_that_matters_is_kept_with_a_trial(tmp_path, start):
    config = settings()
    # The pace is known only after a whole second of steps.
    longer = (TRIAL[0], (r"The model runs", 1.5, START_STOP))
    start(config, *longer, (r"Did it succeed", 0, YES), (r"Trial 2", 0, QUIT), slower=2)
    [trial] = results(tmp_path)
    assert trial["settings"] == json.loads(json.dumps(run_model.settings_of_trial(config)))
    assert trial["settings"]["motion"]["max_speed_deg_s"] == config.motion.max_speed_deg_s
    assert trial["steps_per_s"] == pytest.approx(30, abs=2)


NOT_KEPT = {
    "leader": "the model takes its place", "mapping": "the model speaks in angles of the FR5",
    "inputs": "they only start and stop the FR5", "tasks": "every trial has its own",
    "follower": "only its address and driver. The FR5 itself is in `robots`",
    "model.driver": "the trial names the model itself", "model.address": "only where it answers",
}  # fmt: skip
"""Written by hand, and not taken from the program. A new setting must be in here, or be kept."""


def every_setting(config):
    """The section, the object that holds the value, and the name of the value."""
    for section in fields(config):
        value = getattr(config, section.name)
        if section.name in NOT_KEPT:
            continue
        for part in value.values() if section.name == "cameras" else [value]:
            for field in fields(part):
                if f"{section.name}.{field.name}" not in NOT_KEPT:
                    yield f"{section.name}.{field.name}", part, field.name


def test_a_change_of_any_setting_shows_in_a_trial():
    config = settings()
    before, seen = json.dumps(run_model.settings_of_trial(config)), []
    for name, part, field in every_setting(config):
        old = getattr(part, field)
        object.__setattr__(part, field, {"changed": 1} if field == "options" else "changed")
        assert json.dumps(run_model.settings_of_trial(config)) != before, f"{name} is not kept"
        object.__setattr__(part, field, old)
        seen.append(name)
    assert {"workspace.tool_offset_mm", "cameras.driver", "gripper.type", "motion.joints"} < {*seen}
    assert len(seen) > 40 and json.dumps(run_model.settings_of_trial(config)) == before


def test_another_plug_is_no_other_setting():
    config, plug = settings(), {"options": {"port": "/dev/ttyUSB0"}}
    same = replace(config, gripper=replace(config.gripper, **plug))
    assert run_model.settings_of_trial(same) == run_model.settings_of_trial(config)


def test_a_gripper_that_hangs_ends_the_trial(tmp_path, start, monkeypatch):
    """The model would go on with the opening from before."""
    from vla_fr5.session import GripperControl

    age, count = GripperControl.age_s, [0]

    def old(self, now):
        count[0] += 1
        return age(self, now) + 0.3 * (count[0] > 75)

    monkeypatch.setattr(GripperControl, "age_s", old)
    code, _, _ = start(
        settings(), TRIAL[0], ("gripper gave no new position", 0, NO), ("Space: start", 0, QUIT)
    )
    assert code == 0 and "gripper gave" in results(tmp_path)[0]["ended"]


@pytest.mark.parametrize("moment", ["Did it", "The model runs"])
def test_ctrl_c_does_not_hide_a_trial(tmp_path, start, moment):
    """A failed trial must not vanish, or 2 of 10 could look like 2 of 2."""
    shown = []

    def stop():
        return any(moment in text for text in shown)

    script = TRIAL if moment == "Did it" else TRIAL[:1]
    monkey = lambda s, pictures, trials, guide, gripper: shown.append(  # noqa: E731
        "Did it" if trials.stage.value == "verdict?" else
        "The model runs" if trials.running else ""
    )  # fmt: skip
    code, text, _ = start(settings(), *script, stop=stop, watch=monkey)
    trial = results(tmp_path)[0]
    assert code == 0 and trial["counted"] is False and trial["success"] is None
    assert "Nobody said" in trial["ended"] and "1 that were not counted" in text
