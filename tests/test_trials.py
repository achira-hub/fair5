import json
import random

import pytest

from vla_fr5.recorder import DISCARD, NO, QUIT, START_STOP, YES
from vla_fr5.store import read_lines
from vla_fr5.trials import RESULTS, Stage, TrialError, Trials, rate


class Table:
    """One set of trials, and a clock."""

    def __init__(
        self, folder, tasks=("pick", "place"), model="a", longest_s=60.0, slower=1
    ) -> None:
        self.said: list[str] = []
        self.trials = Trials(
            tasks, folder, model, longest_s, self.said.append, random.Random(1), slower
        )
        self.trials.invite()
        self.now = 0.0

    def step(self, key=None, following=False, after=0.1, why="The pedal was released."):
        self.now += after
        self.trials.step(self.now, following, why, key, lambda: {"waits": 3})

    def begin(self):
        self.step(START_STOP)
        self.step(following=True)

    def trial(self, verdict, seconds=2.0):
        self.begin()
        self.step(following=True, after=seconds)
        self.step(following=False)
        self.step(verdict)


def results(folder):
    return [json.loads(line) for line in (folder / RESULTS).read_text().splitlines()]


def test_the_model_runs_only_after_start_and_pedal(tmp_path):
    t = Table(tmp_path)
    t.step(following=True)
    assert not t.trials.running  # the pedal alone is not enough
    t.step()
    t.step(START_STOP)
    assert t.trials.stage is Stage.WAITING  # the key alone neither
    t.step(following=True)
    assert t.trials.running


def test_the_fr5_may_move_only_while_a_trial_waits_or_runs(tmp_path):
    t = Table(tmp_path)
    t.step(following=True)
    assert not t.trials.may_move
    t.step(START_STOP)
    assert t.trials.may_move and not t.trials.running
    t.trials.hindrance = "The wrist camera gave no new picture."
    t.step(following=True)
    assert not t.trials.may_move and not t.trials.running
    t.trials.hindrance = ""
    t.step(following=True)
    assert t.trials.may_move and t.trials.running
    t.step(START_STOP, following=True)
    assert t.trials.stage is Stage.REVIEW and not t.trials.may_move
    t.step(YES)
    assert t.trials.stage is Stage.READY and not t.trials.may_move


@pytest.mark.parametrize("key", [START_STOP, DISCARD, QUIT])
def test_every_way_to_end_a_trial_asks_for_the_verdict(tmp_path, key):
    t = Table(tmp_path)
    t.begin()
    t.step(key, following=True)
    assert t.trials.stage is Stage.REVIEW and not t.trials.running
    t.step(following=True, after=100)  # holding the pedal does not start it again
    assert t.trials.stage is Stage.REVIEW


def test_a_trial_ends_when_the_pedal_is_released_or_after_the_time(tmp_path):
    t = Table(tmp_path, longest_s=5)
    t.begin()
    t.step(following=False, why="The pedal was released.")
    assert t.trials.stage is Stage.REVIEW and "The pedal was released." in t.said[-1]
    t.step(NO)
    t.begin()
    t.step(following=True, after=4.9)
    assert t.trials.running
    t.step(following=True, after=0.2)
    assert t.trials.stage is Stage.REVIEW and "Stopped after 5 s" in t.said[-1]


def test_every_result_is_saved_at_once_and_continued_later(tmp_path):
    t = Table(tmp_path)
    t.trial(YES)
    assert results(tmp_path)[0] == {
        "trial": 1, "task": results(tmp_path)[0]["task"], "success": True, "seconds": 2.1,
        "counted": True,
        "ended": "The pedal was released.", "model": "a", "slower": 1, "waits": 3,
    }  # fmt: skip
    t.trial(DISCARD)
    t.trial(NO)
    again = Table(tmp_path)
    assert again.trials.number == 4 and len(again.trials.done) == 2
    again.trial(YES)
    assert [r["success"] for r in results(tmp_path)] == [True, None, False, True]
    assert [r["trial"] for r in results(tmp_path)] == [1, 2, 3, 4]


def test_a_trial_that_is_not_counted_leaves_a_trace(tmp_path):
    """Without it, 2 of 10 could look like 2 of 2."""
    t = Table(tmp_path, tasks=("move",))
    for key in (YES, DISCARD, DISCARD, YES, DISCARD):
        t.trial(key)
    text = Table(tmp_path, tasks=("move",)).trials.summary()
    assert "2 of   2" in text and "3 more trials were not counted" in text


def test_half_a_line_does_not_stop_the_next_trials(tmp_path):
    Table(tmp_path).trial(YES)
    with open(tmp_path / RESULTS, "a") as file:
        file.write('{"trial": 2, "task": "mo')  # the power went off here
    again = Table(tmp_path)
    again.trial(NO)
    assert [r["success"] for r in read_lines(tmp_path / RESULTS)] == [True, False]


def test_instructions_get_the_same_number_of_trials(tmp_path):
    t = Table(tmp_path, tasks=("a", "b", "c"))
    for _ in range(9):
        t.trial(YES)
    tasks = [r["task"] for r in results(tmp_path)]
    assert all(sorted(tasks[i : i + 3]) == ["a", "b", "c"] for i in (0, 3, 6))
    assert tasks[:3] != tasks[3:6] or tasks[3:6] != tasks[6:]  # but in a random order


def test_results_of_two_models_are_never_mixed(tmp_path):
    Table(tmp_path).trial(YES)
    with pytest.raises(TrialError, match="another model"):
        Table(tmp_path, model="b")


def test_trials_at_another_speed_are_counted_apart(tmp_path):
    slow = Table(tmp_path, tasks=("move",), slower=4)
    slow.trial(NO)
    slow.trial(NO)
    normal = Table(tmp_path, tasks=("move",))
    assert normal.trials.number == 3 and normal.trials.summary() == "No trials yet."
    normal.trial(YES)
    assert "1 of   1" in normal.trials.summary() and "slower" not in normal.trials.summary()
    text = Table(tmp_path, tasks=("move",), slower=4).trials.summary()
    assert "4 times slower" in text and "0 of   2" in text
    assert [r["trial"] for r in results(tmp_path)] == [1, 2, 3]


def test_a_dry_run_keeps_nothing():
    t = Table(None)
    t.step(START_STOP)
    t.step(following=True)
    t.step(following=False)
    assert t.trials.stage is Stage.READY and t.trials.number == 1  # no verdict, no result
    assert "Did it succeed" not in "".join(t.said) and "Nothing moves" in "".join(t.said)


def test_quit_ends_only_between_trials(tmp_path):
    t = Table(tmp_path)
    t.step(QUIT)
    assert t.trials.stage is Stage.FINISHED


def test_summary_gives_a_rate_per_instruction(tmp_path):
    t = Table(tmp_path)
    assert t.trials.summary() == "No trials yet."
    for verdict in (YES, YES, NO, YES):
        t.trial(verdict)
    text = t.trials.summary()
    assert "  3 of   4 =  75%" in text and "all together" in text and "pick" in text


def test_the_range_is_right_for_few_trials():
    # Wilson intervals, checked against published values: 0 of 10 and 8 of 10.
    assert rate([False] * 10).endswith("(0% to 28%)")
    assert rate([True] * 8 + [False] * 2).endswith("(49% to 94%)")
    assert rate([True] * 10).endswith("(72% to 100%)")
