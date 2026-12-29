"""Comparing the trials of models, and the start pose that a trial should begin with."""

import functools
import json
import math

import numpy as np
import pytest

from vla_fr5 import cli, start_pose
from vla_fr5.config import ConfigError
from vla_fr5.results import (
    ENOUGH_TRIALS,
    RARE,
    Group,
    chance_of_such_a_gap,
    compared,
    difference,
    difference_by_task,
    judge,
    ranked,
    read_groups,
    report,
    same_model_elsewhere,
    settings_that_differ,
)
from vla_fr5.start_pose import StartPose, read_start_poses
from vla_fr5.trials import RESULTS, TrialError


def trials(folder, good, bad, slower=1, tasks=("pick",), moved=30.0, seconds=9.0, model=None):
    folder.mkdir(exist_ok=True)
    with open(folder / RESULTS, "a") as file:
        for i in range(good + bad):
            trial = {
                "trial": i + 1, "task": tasks[i % len(tasks)], "success": i < good,
                "slower": slower, "model": model or folder.name, "moved_deg": moved,
                "seconds": seconds,
            }  # fmt: skip
            file.write(json.dumps(trial) + "\n")
    return folder


def group(good, bad):
    return Group("x", [{"success": i < good} for i in range(good + bad)])


def test_the_range_of_a_difference_is_the_published_one():
    # Newcombe 1998, table II, method 10: 56/70 against 48/80, and 9/10 against 3/10.
    assert difference(group(56, 14), group(48, 32)) == pytest.approx((0.0524, 0.3339), abs=1e-3)
    assert difference(group(9, 1), group(3, 7)) == pytest.approx((0.1705, 0.8090), abs=1e-3)
    low, high = difference(group(10, 0), group(0, 10))
    assert 0.6 < low < 1 and high == 1


def test_a_clear_winner_and_an_open_race(tmp_path, capsys):
    good, poor = trials(tmp_path / "groot-a", 18, 2), trials(tmp_path / "pi05-a", 6, 14)
    close = trials(tmp_path / "pi05-b", 16, 4)
    assert cli.main(["results", str(poor), str(good), str(close)]) == 0
    said = capsys.readouterr().out
    assert said.index("groot-a ") < said.index("pi05-b ") < said.index("pi05-a ")
    assert "groot-a is better than pi05-a" in said
    assert "groot-a or pi05-b: cannot be told apart yet" in said


def test_a_model_is_never_compared_with_itself(tmp_path):
    a = trials(tmp_path / "pi05", 9, 1, model="same")
    b = trials(tmp_path / "groot", 1, 9, model="same")
    text = report([a, b])
    assert "same model" in text and "better" not in text
    assert same_model_elsewhere(a, "same") == [str(b.resolve())]
    assert same_model_elsewhere(tmp_path / "new", "other") == []


def test_a_few_lucky_trials_prove_nothing(tmp_path):
    text = report([trials(tmp_path / "a", 2, 0), trials(tmp_path / "b", 0, 12)])
    assert "too early to say. a has only 2 trials" in text and "better" not in text


def test_speeds_and_instructions_are_kept_apart(tmp_path):
    a = trials(tmp_path / "a", 4, 4, tasks=("pick", "place"))
    trials(a, 1, 1, slower=4)
    text = report([a])
    assert "a, 4 times slower" in text and "1 of   2" in text
    assert "4 of   8" in text and text.count("of   4") == 2  # each instruction
    b = trials(tmp_path / "b", 6, 6)
    assert "Only the 1 tasks that both have tried are compared" in report([a, b])
    c = trials(tmp_path / "c", 6, 6, tasks=("sweep",))
    assert "never tried the same task" in report([a, c])


def test_an_easy_task_that_was_tried_more_often_is_no_advantage(tmp_path):
    """Both do "easy" always, and "hard" in 1 of 5 and 3 of 5. Counted together, a would win."""
    a = trials(tmp_path / "a", 60, 0, tasks=("easy",), model="a")
    trials(a, 6, 24, tasks=("hard",), model="a")
    b = trials(tmp_path / "b", 20, 0, tasks=("easy",), model="b")
    trials(b, 54, 36, tasks=("hard",), model="b")
    first, second = read_groups([a, b])
    assert first.share > second.share  # 73% against 67%
    assert [g.name for g in ranked([first, second])] == ["b", "a"]
    text = report([a, b])
    assert "b is better than a" in text
    # Whichever comes first, the answer is the same.
    assert "b is better than a" in judge(first, second) and "b is better than a" in judge(
        second, first
    )


def test_one_task_gives_the_published_range():
    a, b = (
        Group("x", [{**t, "task": "pick"} for t in g.trials])
        for g in (group(56, 14), group(48, 32))
    )
    assert difference_by_task(a, b, ["pick"]) == pytest.approx((0.0524, 0.3339), abs=1e-3)


def test_other_settings_are_named(tmp_path):
    a, b = trials(tmp_path / "a", 12, 0), trials(tmp_path / "b", 1, 11)
    lines = [
        json.loads(x) | {"max_speed_deg_s": 20} for x in (b / RESULTS).read_text().splitlines()
    ]
    (b / RESULTS).write_text("".join(json.dumps(x) + "\n" for x in lines))
    text = report([a, b])
    assert "the speed limit changed between their trials, so this comparison is unfair" in text
    lines[0]["max_speed_deg_s"] = 10
    (b / RESULTS).write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert "WARNING: the speed limit changed between these trials" in report([b])


def test_any_other_setting_makes_a_comparison_unfair(tmp_path):
    a, b = trials(tmp_path / "a", 12, 0), trials(tmp_path / "b", 1, 11)
    both = {"motion": {"max_speed_deg_s": 10, "max_accel_deg_s2": 50}, "model": {"options": {}}}
    for folder, accel in ((a, 50), (b, 80)):
        both["motion"]["max_accel_deg_s2"] = accel
        lines = [
            json.loads(x) | {"settings": both} for x in (folder / RESULTS).read_text().splitlines()
        ]
        (folder / RESULTS).write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert "motion.max_accel_deg_s2 changed between their trials" in report([a, b])


def test_trials_that_cannot_be_read_are_named(tmp_path):
    a = trials(tmp_path / "a", 2, 1)
    with open(a / RESULTS, "a") as file:
        file.write('{"trial": 5, "ta\n{"trial": 6}\n')
    assert "a: 2 trials in trials.jsonl cannot be read" in report([a])


def test_damaged_and_uncounted_lines(tmp_path):
    a = trials(tmp_path / "a", 2, 1)
    with open(a / RESULTS, "a") as file:
        file.write(json.dumps({"counted": False, "slower": 1, "success": None}) + "\n")
        file.write('{"trial": 5, "ta\n{"trial": 6}\n')
    text = report([a])
    assert "2 of   3" in text and "1 more trials were not counted" in text


def test_a_model_that_never_starts_is_named(tmp_path):
    assert "hardly moved in 3 of them" in report([trials(tmp_path / "a", 0, 3, moved=0.4)])
    assert "hardly" not in report([trials(tmp_path / "b", 0, 3)])
    assert "hardly" not in report([trials(tmp_path / "c", 0, 3, moved=0.4, seconds=0.5)])


def test_a_folder_without_trials_is_refused(tmp_path, capsys):
    with pytest.raises(TrialError, match="no trials"):
        report([tmp_path])
    assert cli.main(["results", str(tmp_path / "typo")]) == 1
    assert "there is no folder" in capsys.readouterr().err


# --- start pose -----------------------------------------------------------------------------------


@pytest.fixture
def recorded(monkeypatch):
    class Episode:
        def __init__(self, task, j1):
            self.task, self.state = task, np.array([[j1, 0, 90, 0, 0, 0, 1.0], [99] * 7])

    episodes = [Episode("pick", 10), Episode("pick", 14), Episode("pick", 11), Episode("place", 50)]
    monkeypatch.setattr(start_pose, "load", lambda folder: type("R", (), {"episodes": episodes}))


def test_the_start_pose_is_the_middle_of_the_recorded_ones(recorded, tmp_path):
    starts = read_start_poses(tmp_path, ("pick", "place"))
    assert str(starts["pick"]) == "J1 11  J2 0  J3 90  J4 0  J5 0  J6 0"
    assert starts["place"].middle_deg[0] == 50


def test_it_says_which_joint_to_turn(recorded, tmp_path):
    pick = read_start_poses(tmp_path, ("pick",))["pick"]
    for j1, text in {
        5.5: "start pose OK",  # up to 5 degrees outside the recorded range
        18.5: "start pose OK",
        -20: "start pose: turn J1 by +31 deg",
        41: "start pose: turn J1 by -30 deg",
    }.items():
        assert pick.compare(np.array([j1, 0, 90, 0, 0, 0])) == text


def test_an_instruction_in_other_words_is_refused(recorded, tmp_path):
    with pytest.raises(
        ConfigError, match=r'"Pick" is not in the recording(?s:.*)- pick\n  - place'
    ):
        read_start_poses(tmp_path, ("place", "Pick"))


def test_nothing_is_off_inside_the_range():
    zero = StartPose(np.zeros(6), np.zeros(6), np.zeros(6))
    assert not zero.off_deg(np.full(6, 4.9)).any()
    assert zero.off_deg(np.full(6, -7.0)) == pytest.approx(np.full(6, -2.0))


def test_a_speed_without_a_counted_trial_is_not_hidden(tmp_path, capsys):
    a = trials(tmp_path / "a", 9, 3)
    with open(a / RESULTS, "a") as file:
        for _ in range(4):
            line = {"task": "pick", "counted": False, "success": None, "slower": 4, "model": "a"}
            file.write(json.dumps(line) + "\n")
    assert "a, 4 times slower: 4 trials, and none was counted" in report([a])


def test_options_in_another_order_are_the_same(tmp_path):
    a = trials(tmp_path / "a", 9, 3)
    for options in ({"x": 1, "y": 2}, {"y": 2, "x": 1}):
        with open(a / RESULTS, "a") as file:
            line = {"task": "pick", "success": True, "slower": 1, "model": "a", "seconds": 9}
            file.write(json.dumps(line | {"options": options}) + "\n")
    rows = read_groups([a])[0].trials[-2:]
    assert settings_that_differ(rows) == ""


def test_two_trials_of_a_task_say_nothing_about_it(tmp_path):
    five = ("a", "b", "c", "d", "e")
    a, b = trials(tmp_path / "a", 10, 0, tasks=five), trials(tmp_path / "b", 0, 10, tasks=five)
    assert "too early to say. a has 2 of 'a'. Do at least 5" in report([a, b])


@pytest.mark.parametrize(("models", "tasks"), [(2, 1), (5, 1), (2, 4), (5, 4)])
def test_equal_models_seldom_get_a_winner(models, tasks):
    """The best of five equal models nearly always looks good. And with only five trials of each
    task, the usual range is too narrow."""
    chance, wrong = np.random.default_rng(1), 0
    for _ in range(300):
        groups = [
            Group(name, [
                {"success": bool(good), "task": f"t{i % tasks}", "model": name, "slower": 1}
                for i, good in enumerate(chance.random(20) < 0.5)
            ])
            for name in "abcde"[:models]
        ]  # fmt: skip
        wrong += any("is better than" in text for text in compared(ranked(groups)))
    assert wrong / 300 < 0.07  # 5%, and room for the chance in 300 comparisons


MOST = 100
"""Trials with each model. Nobody does more than that by hand."""


@functools.cache
def chances_of_a_gap(n, m):
    """`chance_of_such_a_gap` for every possible result of `n` and `m` trials with one task."""
    if n > m:
        return chances_of_a_gap(m, n).T
    i, j = np.arange(n + 1)[:, None], np.arange(m + 1)[None]
    steps, least = np.abs(np.round((i / n - j / m) * 1000)), np.abs(i / n - j / m) * 1000 - 1
    ways = np.outer(*([float(math.comb(k, a)) for a in range(k + 1)] for k in (n, m)))
    found = np.ones((n + 1, m + 1))
    for good in range(n + m + 1):
        a = np.arange(max(0, good - m), min(n, good) + 1)
        step, likely = steps[a, good - a], ways[a, good - a] / math.comb(n + m, good)
        order = np.argsort(step)
        as_far = np.append(np.cumsum(likely[order][::-1])[::-1], 0.0)
        found[a, good - a] = as_far[np.searchsorted(step[order], least[a, good - a])]
    return found


def test_the_table_for_the_next_test_is_right():
    chance = np.random.default_rng(3)
    for n, m in chance.integers(ENOUGH_TRIALS, 60, (40, 2)):
        i, j = chance.integers(0, n + 1), chance.integers(0, m + 1)
        a, b = (
            Group(x, [{"success": k < good, "task": "t", "model": x, "slower": 1}
                      for k in range(of)])
            for x, good, of in (("a", i, n), ("b", j, m))
        )  # fmt: skip
        assert chances_of_a_gap(n, m)[i, j] == pytest.approx(chance_of_such_a_gap(a, b, ["t"]))


@pytest.mark.parametrize("share", [0.2, 0.4, 0.5])
def test_no_order_of_the_trials_makes_a_winner_out_of_equal_models(share):
    """No chance in here. Somebody looks after every single trial, and always gives the next one to
    the model for which it helps most to find a winner. So no order and no blocks can be worse."""

    def next_one(after, model):
        """The mean of success and failure of one more trial with this model."""
        worked, failed = (after[1:], after[:-1]) if model == 0 else (after[:, 1:], after[:, :-1])
        return share * worked + (1 - share) * failed

    after: dict[int, np.ndarray] = {}
    for n in range(MOST, -1, -1):
        row: dict[int, np.ndarray] = {}
        for m in range(MOST, -1, -1):
            here = np.zeros((n + 1, m + 1))
            if n < MOST:
                here = np.maximum(here, next_one(after[m], 0))
            if m < MOST:
                here = np.maximum(here, next_one(row[m + 1], 1))
            if min(n, m) >= ENOUGH_TRIALS:
                here[chances_of_a_gap(n, m) <= RARE] = 1
            row[m] = here
        after = row
    assert 0.03 < after[0][0, 0] < 0.05


@pytest.mark.parametrize("share", [0.5, 0.8])
def test_looking_again_and_again_does_not_make_a_winner(share):
    """Nobody plans the number of trials. One looks, does five more, and stops at a winner."""
    chance, wrong = np.random.default_rng(2), 0

    def group(name, good):
        rows = [{"success": bool(x), "task": "t", "model": name, "slower": 1} for x in good]
        return Group(name, rows)

    for _ in range(300):
        a, b = chance.random((2, 60)) < share
        wrong += any(
            "is better than" in compared(ranked([group("a", a[:n]), group("b", b[:n])]))[0]
            for n in range(10, 61, 5)
        )
    assert wrong / 300 < 0.05


def test_an_unfair_comparison_names_no_winner(tmp_path):
    good, bad = trials(tmp_path / "a", 30, 0), trials(tmp_path / "b", 0, 30)
    assert "a is better than b" in report([good, bad])
    rows = [json.loads(line) | {"slower": 2} for line in (bad / RESULTS).open()]
    (bad / RESULTS).write_text("".join(json.dumps(row) + "\n" for row in rows))
    text = report([good, bad])
    assert "is better than" not in text and "succeeded more often" in text
    assert "WARNING: they ran at different speeds" in text


def test_models_without_a_common_task_have_no_order(tmp_path):
    folders = [
        trials(tmp_path / "a", 30, 0, tasks=("x",)), trials(tmp_path / "b", 0, 30, tasks=("y",)),
        trials(tmp_path / "c", 0, 30, tasks=("x",)),
    ]  # fmt: skip
    text = report(folders)
    assert "their order says nothing" in text and "a is better than c" in text
    assert text.count("never tried the same task") == 2


def test_the_exact_chance_is_fishers():
    """Fisher's tea: 3 of 4 against 1 of 4. The chance is 34/70 = 0.486."""
    a, b = (Group("x", [{"success": i < k, "task": "t"} for i in range(4)]) for k in (3, 1))
    assert chance_of_such_a_gap(a, b, ["t"]) == pytest.approx(34 / 70, abs=1e-9)
