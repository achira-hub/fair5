"""Runs one test in a process of its own.

So a test that hangs or crashes cannot take the page down. And if the page's server dies, the test
notices that at once, stops the FR5 and ends.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
import queue
import secrets
import signal
import threading
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from multiprocessing.connection import Connection
from typing import Any

from .. import process
from ..bench import tests
from ..bench.data import jpeg
from ..bench.setup import Bench
from ..bench.talk import Stopped, Talk, Verdict, plain
from ..calibrate import CalibrationError
from ..config import ConfigError
from ..interfaces import DriverError, Frame
from ..replay import ReplayError
from ..store import StoreError
from ..trials import TrialError

SEND_EVERY_S = 0.05
HALT_AFTER_S = 3.0
"""A test that has not ended so long after Stop hangs."""
KILL_AFTER_S = 15.0
"""So long after Stop, a test that still has not ended is killed. It may hang in the software of a
device, and nobody could start another test. The control process stops the FR5 by itself then."""
SETTLE_S = 0.7
"""A new question takes no answer for so long. The second half of a double click, or a finger that
is quicker than the eye, must not answer what nobody has read yet."""
SERVER_SILENT_S = 2.0
"""The server gives a sign of life four times a second."""
PICTURE_EVERY_S = 0.1
EXPECTED = (
    CalibrationError, ConfigError, DriverError, ReplayError, StoreError, TrialError
)  # fmt: skip
"""Their messages say everything. Anything else is a fault in the program."""


class PipeTalk(Talk):
    """The side of the test. Nothing here ever waits for the page: values are left for a thread,
    which sends only the newest ones."""

    def __init__(self, pipe: Connection, writes: Any = None) -> None:
        """`writes`: a number in shared memory that is 1 while an episode is being saved."""
        super().__init__()
        self._pipe, self._writes = pipe, writes
        self._events: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self._live: dict[str, Any] | None = None
        self._pictures: dict[str, Frame | bytes] = {}
        self._sent: dict[str, Any] = {}
        self._keys: queue.SimpleQueue[tuple[float, int, str, int]] = queue.SimpleQueue()
        self._question, self._checks = 0, 0
        self._asked: tuple[Any, ...] = ()
        self._since = float("-inf")
        self._stop = threading.Event()
        self._end = threading.Event()
        threading.Thread(target=self._receive, daemon=True).start()
        self._sender = threading.Thread(target=self._send, daemon=True)
        self._sender.start()

    def say(self, text: str) -> None:
        self._events.put({"type": "say", "text": text})

    def now(
        self, title: str, text: str = "", buttons: dict[str, str] | None = None,
        checks: Sequence[str] = (),
    ) -> None:  # fmt: skip
        self._question, self._checks = self._question + 1, len(checks)
        # The same question with a newer text below it is no new question.
        asked = title, tuple((buttons or {}).items()), tuple(checks)
        if asked != self._asked:
            self._asked, self._since = asked, time.monotonic()
        self._events.put(
            {
                "type": "now", "id": self._question, "title": title, "text": text,
                "buttons": buttons or {}, "checks": list(checks),
            }
        )  # fmt: skip

    def pressed(self) -> str | None:
        newest = None
        while not self._keys.empty():
            at, question, key, checked = self._keys.get()
            # Not a late press for the question before, not one that came before anybody could read
            # this one, and never without the whole checklist.
            settled = at - self._since >= SETTLE_S
            if question == self._question and settled and checked >= self._checks:
                newest = key
        return newest

    def live(self, **values: Any) -> None:
        self._live = values

    def pictures(self, pictures: Mapping[str, Frame | bytes]) -> None:
        self._pictures = dict(pictures)

    def stopped(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()

    def saving(self, now: bool) -> None:
        if self._writes is not None:
            self._writes.value = now

    def _add(self, result: dict[str, str]) -> None:
        self._events.put({"type": "result", **result})

    def finish(self, verdict: Verdict) -> None:
        self._events.put({"type": "done", **plain(asdict(verdict))})
        self._end.set()
        self._sender.join(timeout=5)

    def _receive(self) -> None:
        try:
            while True:
                message = self._pipe.recv()
                if message == "stop":
                    self._stop.set()
                else:
                    self._keys.put((time.monotonic(), *message))
        except (EOFError, OSError):  # the server is gone
            self._stop.set()

    def _send(self) -> None:
        pictured = 0.0
        try:
            while True:
                last = self._end.is_set()
                while not self._events.empty():
                    self._pipe.send(self._events.get())
                live, self._live = self._live, None
                try:
                    if live is not None:
                        self._pipe.send({"type": "live", "values": plain(live)})
                    if (now := time.monotonic()) - pictured > PICTURE_EVERY_S:
                        pictured = now
                        self._send_pictures()
                except OSError:
                    raise
                except Exception as e:
                    # For example a picture of a driver of your own that is no picture. Without this
                    # thread the page would stand still, and show nothing of what happens.
                    self._live, self._pictures = None, {}
                    self.say(traceback.format_exc())
                    text = f"it cannot show what this test sees: {type(e).__name__}: {e}"
                    self.result("Page", "fail", text)
                    self._stop.set()
                if last:
                    return
                time.sleep(SEND_EVERY_S)
        except OSError:
            self._stop.set()

    def _send_pictures(self) -> None:
        for name, picture in self._pictures.items():
            mark = picture if isinstance(picture, bytes) else (id(picture.image), picture.index)
            if self._sent.get(name) == mark:
                continue
            self._sent[name] = mark
            data = picture if isinstance(picture, bytes) else jpeg(picture.image)
            self._pipe.send({"type": "picture", "name": name, "data": data})


def _stop_without_the_server(talk: PipeTalk, beat: Any, halt: Any) -> None:
    """If the server hangs, nobody can press Stop any more, and nobody notices a closed page."""
    while time.monotonic() - beat.value < SERVER_SILENT_S:
        time.sleep(0.1)
    talk.stop()
    time.sleep(HALT_AFTER_S)
    halt.value = 1  # the test did not react


def _end_without_the_server(parent: int, writes: Any) -> None:
    """A test that hangs in the software of a device would keep the robots for itself, although the
    page is long gone. An episode that is being saved may be finished first."""
    while os.getppid() == parent:
        time.sleep(0.5)
    time.sleep(KILL_AFTER_S)
    while writes.value:
        time.sleep(0.5)
    os._exit(1)


def _work(pipe: Connection, name: str, bench: Bench, halt: Any, beat: Any, writes: Any) -> None:
    # Ctrl+C reaches every process of a terminal. The server turns it into an orderly stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    process.halt = halt
    talk = PipeTalk(pipe, writes)
    # Closing the window of the terminal sends SIGHUP to every process in it.
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(number, lambda *_: talk.stop())
    # Ctrl+Z would freeze this process, and nobody would tell the control process to stop.
    for number in (signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU):
        signal.signal(number, signal.SIG_IGN)
    alone = (os.getppid(), writes)
    threading.Thread(target=_end_without_the_server, args=alone, daemon=True).start()
    if tests.BY_NAME[name].moves or tests.BY_NAME[name].loose:
        watch = (talk, beat, halt)
        threading.Thread(target=_stop_without_the_server, args=watch, daemon=True).start()
    talk.finish(attempt(name, bench, talk))


def attempt(name: str, bench: Bench, talk: Talk) -> Verdict:
    """Run a test. Whatever happens, there is a verdict."""
    verdict = _attempt(name, bench, talk)
    verdict.data = {**bench.facts, **verdict.data}
    if part := part_of(name, bench.params):
        verdict.data["part"] = part
    return verdict


def part_of(name: str, params: dict[str, Any]) -> str:
    """Whether this is only a part of the test. A part never replaces the whole, good or bad."""
    if name == "stops" and params.get("what") == "daily":
        return "daily"
    if name == "replay" and params.get("dry"):
        return "dry"  # the FR5 repeats nothing
    return ""


def _tried(name: str, bench: Bench, talk: Talk) -> bool:
    """A wrong number in the form, or a robot that is switched off, says nothing about the robots.
    It must not take back what was passed."""
    if any(r["status"] == "fail" for r in talk.results):
        return True
    if name == "stops":
        return bool(talk.results)
    return bench.moved or not tests.BY_NAME[name].covers


def _attempt(name: str, bench: Bench, talk: Talk) -> Verdict:
    try:
        verdict = tests.run(name, bench, talk)
        return _stopped(name, bench, talk, verdict.data) if talk.stopped() else verdict
    except Stopped:
        return _stopped(name, bench, talk, {})
    except EXPECTED as e:
        return Verdict("fail", str(e), {"tried": _tried(name, bench, talk)})
    except Exception as e:
        talk.say(traceback.format_exc())
        return Verdict("fail", f"This is a fault in the program: {type(e).__name__}: {e}")


def _stopped(name: str, bench: Bench, talk: Talk, data: dict[str, Any]) -> Verdict:
    """Stop ends a test. It must not hide what was already seen to be wrong.

    Whoever presses Stop while an arm moves may have seen something. So an older pass does not
    outlive that: `again` says that this test has to be done once more. See `History`."""
    test = tests.BY_NAME[name]
    began = bench.moved if test.covers else bench.steered if test.loose else name == "stops"
    data = {**data, "again": began}
    if wrong := [r["name"] for r in talk.results if r["status"] == "fail"]:
        return Verdict("fail", f"Not right: {', '.join(wrong)}. Stopped before the end.", data)
    text = "Stopped before the end."
    if began and name == "stops":
        text += " What it had not finished has to be tested once more today."
    elif began:
        text += " An arm was moving already, so this test has to be passed once more."
    return Verdict("skip", text, data)


class Job:
    """The side of the server."""

    def __init__(self, name: str, bench: Bench, run: str = "") -> None:
        """`run`: the name of this run in the record of all tests."""
        self.name, self.tested, self.params = name, bench.config, dict(bench.params)
        self.run = run
        self.id = secrets.token_hex(8)
        """Another one for every test, so that an answer to one never counts for the next."""
        self.question = 0
        """The number of the question that is open now. Every test begins to count at 1."""
        self.began = time.monotonic()
        self.events: list[dict[str, Any]] = []
        """Everything except live values, in order."""
        self.live: dict[str, Any] = {}
        self.live_number = 0
        self.pictures: dict[str, tuple[int, bytes]] = {}
        self.verdict: dict[str, Any] | None = None
        ctx = mp.get_context("spawn")
        self._pipe, theirs = ctx.Pipe()
        self._telling = threading.Lock()
        self._halt = ctx.RawValue("b", 0)
        self._halting: threading.Timer | None = None
        self._killed = False
        self._beat = ctx.RawValue("d", time.monotonic())
        self._writes = ctx.RawValue("b", 0)
        # Not a daemon: it has to start the control process.
        self._process = ctx.Process(
            target=_work, name=name,
            args=(theirs, name, bench, self._halt, self._beat, self._writes),
        )  # fmt: skip
        self._process.start()
        theirs.close()
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return self.verdict is None

    @property
    def results(self) -> list[dict[str, str]]:
        """The newest line of every name."""
        lines: dict[str, dict[str, str]] = {}
        for e in list(self.events):
            if e["type"] == "result":
                lines[e["name"]] = {k: e[k] for k in ("name", "status", "text")}
        return list(lines.values())

    def beat(self) -> None:
        """The server works. Called at least twice a second. It never waits for the test."""
        self._beat.value = time.monotonic()

    def press(self, question: int, key: str, checked: int = 0) -> None:
        """`checked`: how many points of the checklist are ticked. The caller has made sure that
        this test was meant."""
        self._tell((question, key, checked))

    def stop(self) -> None:
        """If the test does not react, the control process is stopped without it."""
        if self._halting is None:  # first, because the next line could have to wait
            self._halting = threading.Timer(HALT_AFTER_S, self._stop_the_robot)
            self._halting.daemon = True
            self._halting.start()
        self._tell("stop")

    def _stop_the_robot(self) -> None:
        if self.running:
            self._halt.value = 1
        end = time.monotonic() + KILL_AFTER_S - HALT_AFTER_S
        while self.running and (time.monotonic() < end or self._writes.value):
            time.sleep(0.1)
        if self.running:
            self._kill()

    def _kill(self) -> None:
        if self._process.is_alive():
            self._killed = True
            self._process.kill()
            logging.error("a test had to be killed: CHECK THE FR5 BEFORE GOING NEAR")

    def close(self, wait_s: float = 20.0) -> None:
        self.stop()
        self._process.join(wait_s)
        if self._process.is_alive() and self._writes.value:
            # The FR5 stands still by now. A long episode with several cameras needs a minute.
            logging.warning("An episode is still being saved. Please wait.")
            while self._process.is_alive() and self._writes.value:
                self._process.join(1)
        if self._process.is_alive():
            # It still ends the control process in order, which stops the FR5 by itself.
            self._process.terminate()
            self._process.join(5)
        self._kill()
        # It sets the verdict. Whoever asks for it before that would find none, and lose a failure.
        self._thread.join(15)

    def _tell(self, message: Any) -> None:
        with self._telling, contextlib.suppress(OSError):  # it may have ended
            self._pipe.send(message)

    def _listen(self) -> None:
        done = None
        try:
            while True:
                message = self._pipe.recv()
                match message["type"]:
                    case "live":
                        self.live, self.live_number = message["values"], self.live_number + 1
                    case "picture":
                        number = self.pictures.get(message["name"], (0, b""))[0] + 1
                        self.pictures[message["name"]] = (number, message["data"])
                    case "done":
                        done = message
                    case "now":
                        self.question = message["id"]
                        self.events.append(message)
                    case _:
                        self.events.append(message)
        except (EOFError, OSError):
            pass
        self._process.join(10)  # the devices are free only then
        if done is None:
            text = "The test ended without a result. The terminal may show why."
            if self._killed:
                text = (
                    "The test did not react to Stop, and was ended by force. CHECK THE FR5 BEFORE "
                    "YOU GO NEAR IT. A device may hang: switch it off and on again."
                )
            done = {"type": "done", "status": "fail", "summary": text, "data": {}}
        self.events.append(done)
        self.verdict = done
