"""A thread that repeats one small job."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

log = logging.getLogger(__name__)


class Worker:
    """Calls `tick` at a steady interval. Stops at the first error, and keeps it in `error`."""

    def __init__(
        self,
        name: str,
        interval_s: float,
        tick: Callable[[], None],
        last: Callable[[], None] | None = None,
    ) -> None:
        """`last` is called once at the end, in the same thread. So it never meets a `tick` that
        is still at work, even one that hangs for longer than `stop` waits."""
        self.name = name
        self.error: Exception | None = None
        self._interval_s, self._tick, self._last = interval_s, tick, last
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self._tick()
                self._stop.wait(self._interval_s)
        except Exception as e:
            log.exception("%s failed", self.name)
            self.error = e
        finally:
            if self._last:
                try:
                    self._last()
                except Exception:
                    log.exception("%s could not be closed", self.name)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
