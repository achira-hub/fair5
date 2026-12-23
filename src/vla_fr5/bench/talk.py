"""How a test talks with the person in front of the robots.

A test never knows what the page looks like. It says what to do now, waits for a button or for
something that it can see in the data, and notes results.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..interfaces import Frame

Status = Literal["ok", "warn", "fail", "skip"]
WORST: tuple[Status, ...] = ("skip", "ok", "warn", "fail")


class Stopped(Exception):
    """The person pressed Stop, or closed the page."""


@dataclass
class Verdict:
    status: Status
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    """Numbers and curves for the page."""


class Talk(ABC):
    def __init__(self) -> None:
        self.results: list[dict[str, str]] = []

    # --- what the page has to provide

    @abstractmethod
    def say(self, text: str) -> None:
        """One more line in the log."""

    @abstractmethod
    def now(
        self, title: str, text: str = "", buttons: dict[str, str] | None = None,
        checks: Sequence[str] = (),
    ) -> None:  # fmt: skip
        """What the person should do now. `buttons`: what `pressed` may return, and its label.
        They work only after every one of the `checks` was ticked."""

    @abstractmethod
    def pressed(self) -> str | None:
        """The button that was pressed since the last call. Never waits."""

    @abstractmethod
    def live(self, **values: Any) -> None:
        """The newest values. Older ones may never be shown."""

    @abstractmethod
    def pictures(self, pictures: Mapping[str, Frame | bytes]) -> None:
        """The newest picture of every camera, or a finished JPEG."""

    @abstractmethod
    def stopped(self) -> bool: ...

    def saving(self, now: bool) -> None:  # noqa: B027
        """An episode is being written. Whoever ends the program has to wait for it."""

    @abstractmethod
    def _add(self, result: dict[str, str]) -> None: ...

    # --- built on it

    def result(self, name: str, status: Status, text: str) -> None:
        """One line of the list of results. The same name again replaces the earlier line."""
        line = {"name": name, "status": status, "text": text}
        self.results = [r for r in self.results if r["name"] != name] + [line]
        self._add(line)

    def wait[T](
        self,
        until: Callable[[], T | None] = lambda: None,
        every_s: float = 0.004,
        timeout_s: float = float("inf"),
    ) -> T | str | None:
        """Until something is seen (its value), or a button is pressed (its name), or the time is
        over (None)."""
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self.stopped():
                raise Stopped
            if (seen := until()) is not None:
                return seen
            if key := self.pressed():
                return key
            time.sleep(every_s)
        return None

    def choose(
        self, title: str, text: str, buttons: dict[str, str], checks: Sequence[str] = (),
        meanwhile: Callable[[], object] = lambda: None,
    ) -> str:  # fmt: skip
        """Ask, and wait for one of the buttons."""
        self.pressed()  # an old press must not answer a new question
        self.now(title, text, buttons, checks)

        def watch() -> None:
            meanwhile()

        while True:
            if (key := self.wait(watch)) in buttons:
                return str(key)

    def verdict(self, summary: str = "", **data: Any) -> Verdict:
        """The worst of all results."""
        worst = max((WORST.index(r["status"]) for r in self.results), default=0)  # type: ignore[arg-type]
        named = {s: [r["name"] for r in self.results if r["status"] == s] for s in WORST}
        if not summary:
            summary = {
                "skip": "Nothing was tested.",
                "ok": "Everything is right."
                if not named["skip"]
                else f"Right, but not measured: {', '.join(named['skip'])}.",
                "warn": f"Look at: {', '.join(named['warn'])}.",
                "fail": f"Not right: {', '.join(named['fail'])}.",
            }[WORST[worst]]
        return Verdict(WORST[worst], summary, data)


def plain(value: Any) -> Any:
    """For JSON: no numpy, no long numbers, and no NaN."""
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, float | np.floating):
        return round(float(value), 4) if np.isfinite(value) else None
    if isinstance(value, np.integer | np.bool_):
        return value.item()
    return value
