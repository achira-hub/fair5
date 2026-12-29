"""`vla-fr5 results`: the trials of one or more models side by side."""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from .store import read_lines, unreadable_lines
from .trials import RESULTS, TrialError, counted, rate, wilson

HARDLY_MOVED_DEG = 2.0
ENOUGH_TRIALS = 10
"""With fewer, one lucky trial decides."""
ENOUGH_FOR_A_TASK = 5
"""With fewer in one of the tasks, two equal models look different in more than 5% of cases."""
RARE = 0.0035
"""A winner is named if two equal models would differ as much in at most so many cases. Not in the
usual 5%, because people look again after every few trials, and stop as soon as there is a winner.

Even if somebody looks after every single trial, up to 100 with each model, two equal models then
get a winner in at most 5% of all comparisons, in whatever order the trials are done. That holds
even for somebody who always gives the next trial to the model for which it helps most. If the
models take turns, one by one or in blocks, it is 2.5% at most. A test works this out exactly, for
one task. With 0.8% here, somebody who chooses the order could get a winner in 9.5% of the cases."""
LONG_ENOUGH_S = 3.0
"""A shorter trial was stopped for another reason, before the arm could get anywhere."""


def hardly_moved(moved_deg: float, seconds: float) -> bool:
    return moved_deg < HARDLY_MOVED_DEG and seconds >= LONG_ENOUGH_S


@dataclass(frozen=True)
class Group:
    """All trials of one model at one speed."""

    name: str
    trials: list[dict[str, Any]]
    not_counted: int = 0

    @property
    def model(self) -> str:
        return self.trials[0]["model"]

    @property
    def slower(self) -> int:
        return self.trials[0]["slower"]

    @property
    def successes(self) -> int:
        return sum(t["success"] for t in self.trials)

    @property
    def share(self) -> float:
        return self.successes / len(self.trials)

    @property
    def tasks(self) -> list[str]:
        return list(dict.fromkeys(t["task"] for t in self.trials))

    def of(self, task: str) -> Group:
        return Group(self.name, [t for t in self.trials if t["task"] == task])

    def average(self, tasks: Sequence[str]) -> float:
        """The mean of the success rates of these tasks. An easy task that was tried more often
        does not count more."""
        return sum(self.of(t).share for t in tasks) / len(tasks)


def read_groups(folders: Sequence[Path]) -> list[Group]:
    groups = []
    for folder in folders:
        if not folder.is_dir():
            raise TrialError(f"there is no folder {folder}")
        every = read_lines(folder / RESULTS)
        trials = counted(every)
        if not trials:
            left = f". {len(every)} were not counted" if every else ""
            raise TrialError(f"there are no trials in {folder}{left}")
        for slower in sorted({t["slower"] for t in trials}):
            name = folder.name + (f", {slower} times slower" if slower > 1 else "")
            out = sum(not t.get("counted", True) and t.get("slower") == slower for t in every)
            groups.append(Group(name, [t for t in trials if t["slower"] == slower], out))
    return groups


def never_counted(folders: Sequence[Path]) -> list[str]:
    """Speeds at which there were trials, but none that counts, and trials that cannot be read. They
    must not vanish either."""
    lines = []
    for folder in folders:
        every = read_lines(folder / RESULTS)
        damaged = sum(t.get("counted", True) for t in every) - len(counted(every))
        damaged += unreadable_lines(folder / RESULTS)
        if damaged:
            lines.append(
                f"WARNING: {folder.name}: {damaged} trials in {RESULTS} cannot be read, so they "
                "are missing here."
            )
        speeds = {t["slower"] for t in counted(every)}
        out = Counter(t.get("slower") for t in every if not t.get("counted", True))
        for slower, number in out.items():
            if slower not in speeds:
                speed = f", {slower} times slower" if slower and slower > 1 else ""
                lines.append(f"{folder.name}{speed}: {number} trials, and none was counted.")
    return lines


NO_COMMON_TASK = "No task was tried with all of these models, so their order says nothing."


def common_tasks(groups: Sequence[Group]) -> list[str]:
    return [t for t in groups[0].tasks if all(t in g.tasks for g in groups)] if groups else []


def ranked(groups: Sequence[Group]) -> list[Group]:
    """The best first, by the tasks that all of them have tried."""
    common = common_tasks(groups)
    return sorted(groups, key=lambda g: -(g.average(common) if common else g.share))


def report(folders: Sequence[Path]) -> str:
    groups = ranked(read_groups(folders))
    width = max(len(g.name) for g in groups)
    lines = ["Successful trials (range that fits these results, 95%):"]
    for g in groups:
        lines.append(f"  {g.name:<{width}}  {rate([t['success'] for t in g.trials])}")
        for task in g.tasks if len(g.tasks) > 1 else []:
            lines.append(
                f"  {'':<{width}}  {rate([t['success'] for t in g.of(task).trials])}  {task}"
            )
        if g.not_counted:
            lines.append(f"  {'':<{width}}  {g.not_counted} more trials were not counted.")
        if mixed := settings_that_differ(g.trials):
            lines.append(f"  {'':<{width}}  WARNING: {mixed} changed between these trials.")
        still = sum(hardly_moved(t.get("moved_deg", math.inf), t["seconds"]) for t in g.trials)
        if still:
            lines.append(f"  {'':<{width}}  The arm hardly moved in {still} of them.")
    lines += [f"  {text}" for text in never_counted(folders)]
    if len(groups) > 1:
        lines += ["", *compared(groups)]
    return "\n".join(lines)


def compared(groups: Sequence[Group]) -> list[str]:
    """The best with every other one. Without a task that all have tried, nobody can say which is
    the best, so then every one with every other one. With many models, one of them always looks
    good by chance, so each comparison then has to be clearer (Bonferroni)."""
    pairs = list(itertools.combinations(groups, 2))
    if groups and common_tasks(groups):
        return [judge(groups[0], other, len(pairs)) for other in groups[1:]]
    return [NO_COMMON_TASK, *(judge(a, b, len(pairs)) for a, b in pairs)] if pairs else []


def same_model_elsewhere(folder: Path, model: str) -> list[str]:
    """Other result folders beside this one with trials of the same model. It is easy to forget to
    start the other model, and then one model is compared with itself."""
    return sorted(
        str(other.parent)
        for other in folder.resolve().parent.glob(f"*/{RESULTS}")
        if other.parent != folder.resolve()
        and any(trial.get("model") == model for trial in read_lines(other))
    )


SETTINGS = {
    "motion.max_speed_deg_s": "the speed limit", "model.options": "the options of the model",
    "dataset.max_episode_s": "the longest time of a trial",
}  # fmt: skip
"""In words. Every other setting has the name that it has in the file."""


def settings_that_differ(trials: Sequence[dict[str, Any]]) -> str:
    """Which settings were not the same in all of these trials, in words."""
    found = [_flat(t) for t in trials]
    changed = [
        SETTINGS.get(name, name)
        for name in dict.fromkeys(name for one in found for name in one)
        if len({one.get(name) for one in found}) > 1
    ]
    return " and ".join(changed)


def _flat(trial: dict[str, Any]) -> dict[str, str]:
    values = {
        f"{part}.{name}": value
        for part, inside in (trial.get("settings") or {}).items()
        for name, value in inside.items()
    }
    if not values:  # older results have only these two
        values = {
            "motion.max_speed_deg_s": trial.get("max_speed_deg_s"),
            "model.options": trial.get("options"),
        }
    return {name: json.dumps(value, sort_keys=True) for name, value in values.items()}


def judge(best: Group, other: Group, pairs: int = 1) -> str:
    """`pairs`: how many comparisons are made at the same time."""
    z = NormalDist().inv_cdf(1 - 0.025 / pairs)
    if best.model == other.model and best.slower == other.slower:
        return (
            f"WARNING: {best.name} and {other.name} hold trials of the same model, so there is "
            "nothing to compare. Was the other model never started with ./vla serve?"
        )
    tasks = [t for t in best.tasks if t in other.tasks]
    if not tasks:
        return f"{best.name} or {other.name}: they never tried the same task, so nobody can say."
    notes, unfair = [], []
    if len(tasks) < len({*best.tasks, *other.tasks}):
        notes.append(f"Only the {len(tasks)} tasks that both have tried are compared.")
    if best.slower != other.slower:
        unfair.append("they ran at different speeds")
    if unlike := settings_that_differ([*best.trials, *other.trials]):
        unfair.append(f"{unlike} changed between their trials")
    if unfair:
        notes.append(f"WARNING: {', and '.join(unfair)}, so this comparison is unfair.")
    remarks = "".join(f" {note}" for note in notes)

    def tried(g: Group) -> int:
        return sum(len(g.of(t).trials) for t in tasks)

    fewest = min((best, other), key=tried)
    if tried(fewest) < ENOUGH_TRIALS:
        return (
            f"{best.name} or {other.name}: too early to say. {fewest.name} has only "
            f"{tried(fewest)} trials. Do at least {ENOUGH_TRIALS} with each.{remarks}"
        )
    few = [
        f"{g.name} has {n} of '{t}'" for g in (best, other) for t in tasks
        if (n := len(g.of(t).trials)) < ENOUGH_FOR_A_TASK
    ]  # fmt: skip
    if few:
        return (
            f"{best.name} or {other.name}: too early to say. {few[0]}. Do at least "
            f"{ENOUGH_FOR_A_TASK} of every task with each.{remarks}"
        )
    low, high = difference_by_task(best, other, tasks, z)
    if high < 0:
        best, other, low, high = other, best, -high, -low
    if low > 0:
        by_chance = chance_of_such_a_gap(best, other, tasks)
        if by_chance <= RARE / pairs and unfair:
            return (
                f"{best.name} succeeded more often than {other.name}, by {low:.0%} to {high:.0%}, "
                f"but this does not show which model is better.{remarks}"
            )
        if by_chance <= RARE / pairs:
            return f"{best.name} is better than {other.name}, by {low:.0%} to {high:.0%}.{remarks}"
        often = f"{by_chance:.0%}" if by_chance > 0.02 else f"{by_chance:.1%}"
        return (
            f"{best.name} or {other.name}: cannot be told apart yet. Two equal models would differ "
            f"as much in {often} of such comparisons. Do more trials with both.{remarks}"
        )
    return (
        f"{best.name} or {other.name}: cannot be told apart yet. The true difference is between "
        f"{low:+.0%} and {high:+.0%}. Do more trials with both.{remarks}"
    )


def difference_by_task(
    a: Group, b: Group, tasks: Sequence[str], z: float = 1.96
) -> tuple[float, float]:
    """The 95% range of the mean difference over these tasks, each with the same weight. If one
    model was tried more often with the easy task, that is no advantage. The ranges of the tasks are
    combined by Zou and Donner's method (MOVER)."""
    gaps = [a.of(t).share - b.of(t).share for t in tasks]
    ranges = [difference(a.of(t), b.of(t), z) for t in tasks]
    middle, n = sum(gaps) / len(tasks), len(tasks)
    below = math.hypot(*(gap - low for gap, (low, _) in zip(gaps, ranges, strict=True))) / n
    above = math.hypot(*(high - gap for gap, (_, high) in zip(gaps, ranges, strict=True))) / n
    return middle - below, middle + above


def chance_of_such_a_gap(a: Group, b: Group, tasks: Sequence[str]) -> float:
    """How often two equal models would differ by this much or more, in either direction.

    An exact test (Fisher's, with one table for each task). The range above is too narrow with few
    trials of each task: two equal models then looked different in 8% of the cases, and the best of
    five in 23%."""
    fine = 1000  # steps per 100%. It keeps the number of possible gaps small
    chances, gap = {0: 1.0}, 0.0
    for task in tasks:
        n, m = len(a.of(task).trials), len(b.of(task).trials)
        good = a.of(task).successes + b.of(task).successes
        gap += a.of(task).share - b.of(task).share
        after: dict[int, float] = {}
        for i in range(max(0, good - m), min(n, good) + 1):  # so many of them by the first model
            likely = math.comb(n, i) * math.comb(m, good - i) / math.comb(n + m, good)
            step = round((i / n - (good - i) / m) * fine)
            for before, chance in chances.items():
                after[before + step] = after.get(before + step, 0.0) + chance * likely
        chances = after
    # Rounding moves each task by half a step at most, and may only make the answer more careful.
    least = abs(gap) * fine - len(tasks)
    return min(1.0, sum(chance for total, chance in chances.items() if abs(total) >= least))


def difference(a: Group, b: Group, z: float = 1.96) -> tuple[float, float]:
    """The 95% range of the difference of two success rates, after Newcombe's method 10. Unlike the
    textbook formula, it is right for few trials and for rates near 0% and 100%."""
    (low_a, high_a), (low_b, high_b) = (wilson(g.successes, len(g.trials), z) for g in (a, b))
    gap = a.share - b.share
    return (
        gap - math.hypot(a.share - low_a, high_b - b.share),
        gap + math.hypot(high_a - a.share, b.share - low_b),
    )
