"""What was tested, when, with which settings, and how fast each joint was then."""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT, Config, check_only_ours
from ..store import append_line, read_lines
from .talk import Verdict, plain
from .tests import BY_NAME, TESTS, Test

HISTORY = PROJECT_ROOT / "config" / "hardware_tests.jsonl"
PASSED = ("ok", "warn")
EXCHANGED = "exchanged"
"""Written instead of the name of a test: everything before it was done with other hardware."""
ENOUGH = 0.999
"""Of a speed. Speeds in the file are rounded."""


def settings_of(test: Test, config: Config) -> str:
    """Changes when a setting changes that this test depends on."""
    values = config.to_dict()
    # Which joints, and how fast, is kept for every test. See `tested`.
    for name in ("joints", "max_speed_deg_s"):
        values["motion"].pop(name)
    # Its weight and length change how the FR5 moves and stops. The rest of the box does not.
    values["tool"] = {name: values["workspace"][name] for name in ("tool_offset_mm", "no_tool")}
    used = {name: values[name] for name in test.uses}
    return hashlib.sha256(json.dumps(used, sort_keys=True).encode()).hexdigest()[:12]


class _Settings:
    """`settings_of` for many lines. Each test is worked out only once."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._known: dict[str, str] = {}

    def of(self, test: Test) -> str:
        if test.name not in self._known:
            self._known[test.name] = settings_of(test, self._config)
        return self._known[test.name]


def this_computer() -> str:
    """Tells one computer from another, without naming it."""
    name = Path("/etc/machine-id")
    text = name.read_text() if name.is_file() else platform.node()
    return hashlib.sha256(text.strip().encode()).hexdigest()[:12]


class History:
    def __init__(self, path: Path = HISTORY) -> None:
        self.path = path
        self._read: tuple[tuple[int, int], list[dict[str, Any]]] | None = None

    def add(
        self,
        name: str,
        config: Config,
        verdict: Verdict,
        results: list[dict],
        joints: Sequence[int] = (),
    ) -> None:
        """A test that was not finished counts as nothing, but its lines are kept. `joints` were
        meant to move. If the test failed, none of them counts as tested any more.

        A test that ended before anything was tried is no failure: `verdict.data["tried"]`."""
        self._compare_hardware(verdict.data.get("hardware") or {})
        status = verdict.status if verdict.data.get("tried", True) else "skip"
        line = {
            "time": _now(), "test": name, "status": status, "summary": verdict.summary,
            "results": results, "settings": settings_of(BY_NAME[name], config),
            "computer": this_computer(), "joints": list(joints),
            "tested": verdict.data.get("tested") or {}, "part": verdict.data.get("part") or "",
            "model": verdict.data.get("model"), "hardware": verdict.data.get("hardware"),
        }  # fmt: skip
        append_line(self.path, plain(line))

    def _compare_hardware(self, now: dict[str, str]) -> None:
        """A robot with another model or firmware is another robot for every test."""
        before = self.robots()
        for name, version in now.items():
            if version and before.get(name) and before[name] != version:
                self.exchanged(f"the {name} was {before[name]}, and is {version} now")

    def robots(self) -> dict[str, str]:
        """Model and firmware of the robots that the tests which count now were done with."""
        found: dict[str, str] = {}
        for _, line in self._usable():
            found |= {name: v for name, v in (line.get("hardware") or {}).items() if v}
        return found

    def exchanged(self, what: str) -> None:
        """A robot, the gripper or a tool was exchanged, so nothing that was tested counts now."""
        append_line(self.path, {"time": _now(), "test": EXCHANGED, "summary": what})

    def lines(self) -> list[dict[str, Any]]:
        """The page asks for them often, so they are read again only after a change."""
        try:
            s = self.path.stat()
        except OSError:
            return []
        if self._read is None or self._read[0] != (s.st_mtime_ns, s.st_size):
            check_only_ours(self.path)
            self._read = (s.st_mtime_ns, s.st_size), read_lines(self.path)
        return self._read[1]

    def damaged(self) -> int:
        """How many lines of the file cannot be read. They count as nothing."""
        found = self.path.is_file()
        text = self.path.read_text(encoding="utf-8", errors="replace") if found else ""
        return sum(bool(line.strip()) for line in text.splitlines()) - len(self.lines())

    def _usable(self) -> Iterator[tuple[Test, dict[str, Any]]]:
        """Lines of tests that still exist, with the hardware and the computer in use now."""
        lines = self.lines()
        changed = [i for i, line in enumerate(lines) if line.get("test") == EXCHANGED]
        here = this_computer()
        for line in lines[changed[-1] + 1 if changed else 0 :]:
            test = BY_NAME.get(str(line.get("test")))
            whole = all(name in line for name in ("time", "status", "results", "settings"))
            if test and whole and line.get("computer") == here:
                yield test, line

    def passed_on(self, day: str, config: Config) -> set[str]:
        """Names of the results that were ok on this day, for example 2026-12-31, and not wrong
        again later. A test that was passed as a whole is in here too, by its own name."""
        good: set[str] = set()
        now = _Settings(config)
        for test, line in self._usable():
            if not line["time"].startswith(day):
                continue
            if line["settings"] != now.of(test):  # what went wrong counts with every setting
                good -= {r["name"] for r in line["results"] if r["status"] == "fail"}
                if line["status"] == "fail":
                    good.discard(test.name)
            elif test.name == "stops":
                for r in line["results"]:
                    good.discard(r["name"])
                    if r["status"] == "ok":
                        good.add(r["name"])
            elif line["status"] != "skip":
                good.discard(test.name)
                if line["status"] in PASSED:
                    good.add(test.name)
        return good

    def last(self, config: Config, model: str | None = None) -> dict[str, dict[str, Any]]:
        """The newest line of every test. `old` means that a setting has changed since. `missing`
        says what a test with motion has not covered yet. `model`: only tests with this one."""
        found: dict[str, dict[str, Any]] = {}
        now = _Settings(config)
        for test, line in self._usable():
            if line["status"] == "skip" or line.get("part"):
                continue
            if model is not None and test.model and line.get("model") != model:
                continue
            found[test.name] = {**line, "old": line["settings"] != now.of(test)}
        for name, line in found.items():
            line["missing"] = self.missing(name, config)
        return found

    def tested(self, name: str, config: Config) -> dict[int, float]:
        """For each joint, the highest speed in deg/s at which it passed this test with the settings
        in use now. A later failure takes all of it back, also one with other settings: an FR5
        that once went on after a stop is not trusted because a number was changed back."""
        found: dict[int, float] = {}
        now = _Settings(config)
        for test, line in self._usable():
            if test.name != name:
                continue
            if line["status"] == "fail":
                for joint in line.get("joints") or range(1, 7):
                    found.pop(int(joint), None)
            elif line["status"] in PASSED and line["settings"] == now.of(test):
                for joint, speed in (line.get("tested") or {}).items():
                    found[int(joint)] = max(found.get(int(joint), 0.0), float(speed))
        return found

    def missing(self, name: str, config: Config) -> str:
        """What this test has to cover before the setup is complete, or an empty text."""
        test = BY_NAME[name]
        limit = config.motion.max_speed_deg_s if test.at_full_speed else 0.0
        return self.shortfall(name, config, test.covers, limit)

    def shortfall(self, name: str, config: Config, joints: Sequence[int], speed: float) -> str:
        """Why these joints at this speed are not covered by what was tested, or an empty text."""
        if not BY_NAME[name].covers:
            return ""
        done = self.tested(name, config)
        if never := [j for j in joints if j not in done]:
            return f"not passed yet with {', '.join(f'J{j}' for j in never)}"
        if slow := [j for j in joints if done[j] < speed * ENOUGH]:
            slowest = min(slow, key=lambda j: done[j])
            return (
                f"passed with J{slowest} at {done[slowest]:.3g} deg/s only, and {speed:g} deg/s "
                "are needed"
            )
        return ""

    def next_test(self, config: Config) -> str | None:
        """The first test of the setup that was not passed with these settings."""
        last = self.last(config)
        for test in TESTS:
            line = last.get(test.name)
            if test.covers:  # what counts is the sum of several runs
                done = not self.missing(test.name, config)
            else:
                done = bool(line and line["status"] in PASSED and not line["old"])
            if test.first and not done:
                return test.name
        return None


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
