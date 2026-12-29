"""`vla-fr5 web`: a page in the browser for setting up, testing, recording and running a model.

It uses only Python's own web server, and listens only on this computer. Every request needs a key
that is part of the address shown in the terminal, so that no other user of this computer and no
other web page can press a button here. The browser remembers with a cookie that it was let in, and
it sends cookies to every port of this computer. So the cookie has a key of its own, which does not
open the address, and a button needs one more, which only pages of this very address can read.

The page is never what stops the FR5. That is the pedal, and above all the emergency stop. But if
the page is closed or frozen, a test that moves the FR5 or makes the UR3 loose ends by itself.
"""

from __future__ import annotations

import contextlib
import json
import logging
import mimetypes
import secrets
import shutil
import socket
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import asdict, replace
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .. import drivers, status
from ..bench import tests
from ..bench.history import HISTORY, History
from ..bench.setup import Bench
from ..bench.talk import Verdict, plain
from ..config import CALIBRATION, LOCAL, PROJECT_ROOT, Config, ConfigError, load_config
from ..gate import PAGE, NotTested, check_loose, check_tests
from ..practice import NAMES, new_panel, with_practice
from . import settings
from .jobs import EXPECTED, Job, part_of
from .library import Library

STATIC = Path(__file__).parent / "static"
PRACTICE = PROJECT_ROOT / "practice"
"""Recordings and results of practice, away from the real ones."""
TICK_S = 0.05
CLOSED_S = 2.0
"""After this long without a sign of life from the page, a test with motion or with a loose UR3 is
stopped. An open page gives one at least every second."""
LONGEST_REQUEST = 1_000_000
STRANGER_S = 10.0
"""So long a connection may be silent that has not shown the key yet."""
STRANGERS = 64
"""So many connections may wait without the key. For one more, the oldest has to go. Otherwise other
users could fill the page up, and nobody could press Stop."""
ONCE_S = 30.0
"""The key that starts the browser must be used within this time."""


class Page:
    """Everything behind the page, without anything about the web."""

    def __init__(
        self,
        practice: bool = False,
        motion: bool = False,
        config_file: Path | None = None,
        overrides: tuple[str, ...] = (),
        recordings: Path = PROJECT_ROOT / "datasets",
        results: Path = PROJECT_ROOT / "results",
        local: Path = LOCAL,
        calibration: Path = CALIBRATION,
        history: Path = HISTORY,
    ) -> None:
        self.practice, self.motion = practice, motion or practice
        self._overrides = overrides
        self._folder = Path(tempfile.mkdtemp(prefix="vla-fr5-page-"))
        self.panel = new_panel(self._folder)
        self.settings_file = config_file or local
        self._references = PROJECT_ROOT / "config" / "camera_reference"
        if practice:  # nothing made up may get into the real files
            calibration, history = self._folder / "calibration.yaml", self._folder / "history.jsonl"
            self._references = self._folder / "cameras"
            recordings, results = PRACTICE / "datasets", PRACTICE / "results"
        self.calibration = calibration
        self.history = History(history)
        self.library = Library(recordings, results)
        self.job: Job | None = None
        self.viewers = 0
        self._seen = time.monotonic()
        self._owner = ""
        """The tab of the browser in which the person has started a test or pressed something last.
        Only this one keeps a test going."""
        self._lock = threading.RLock()
        self._closing = threading.Event()
        self._saved: Job | None = None
        self._trouble = ""
        """A result could not be written. The page has to say so."""
        threading.Thread(target=self._look_after, daemon=True).start()

    def config(self) -> Config:
        """Read again every time, so a change counts from the next test on."""
        if self.practice:
            config = load_config(None, self._overrides, self.calibration)
            config = replace(config, tasks=("put the cube in the bowl",))
            return with_practice(config, self.panel.path)
        file = self.settings_file if self.settings_file.is_file() else None
        return load_config(file, self._overrides, self.calibration)

    # --- what the page shows

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "practice": self.practice, "motion": self.motion, "problem": "",
            "recordings": self.library.names(), "tests": [], "parts": [], "next": None,
        }  # fmt: skip
        try:
            config = self.config()
        except ConfigError as e:
            return out | {"problem": f"Settings error: {e}"}
        last = self.history.last(config)
        out["next"] = self.history.next_test(config)
        if damaged := self.history.damaged():
            out["note"] = (
                f"{damaged} lines in {self.history.path.name} cannot be read, probably because the "
                "computer was switched off while it wrote. These results count as nothing."
            )
        if self._trouble:
            out["note"] = f"{self._trouble} {out.get('note', '')}".strip()
        lock = ""
        try:
            drivers.check_motion_lock(config, not self.practice)
        except ConfigError as e:
            lock = str(e)[0].upper() + str(e)[1:]
        for t in tests.TESTS:
            locked = ""
            if t.moves and not self.practice:
                locked = lock
                if not lock and not self.motion:
                    locked = "Start the page with `uv run vla-fr5 web --enable-motion`."
            out["tests"].append(
                {
                    "name": t.name, "group": t.group, "title": t.title, "text": t.text,
                    "moves": t.moves, "loose": t.loose, "fields": t.fields, "button": t.button,
                    "first_do": self._open(t, config),
                    "locked": locked, "last": last.get(t.name), "first": t.first,
                }
            )  # fmt: skip
        if not self.practice:
            out["parts"] = [asdict(p) for p in self.parts(config)]
            out["advice"] = status.next_step(self.parts(config))
        limits = config.limits
        out["config"] = {
            "ur3": config.leader.ip, "fr5": config.follower.ip,
            "stand_ins": [] if self.practice else drivers.stand_ins(config),
            "tasks": config.tasks, "cameras": list(config.cameras),
            "speed": config.motion.max_speed_deg_s,
            "tolerance": config.safety.align_tolerance_deg,
            "low": [x + limits.margin_deg for x in limits.low_deg],
            "high": [x - limits.margin_deg for x in limits.high_deg],
            "screen_pedal": self.screen_pedal(config),
        }  # fmt: skip
        return out

    def _open(self, test: tests.Test, config: Config) -> dict[str, str] | None:
        """What has to be passed before this test, as far as it is known without its answers."""
        params = {f["name"]: f["default"] for f in test.fields if f.get("default") is not None}
        joints, speed = tests.asked(test, config, params)
        try:
            if test.moves:
                check_tests(test.name, config, self.history, None, joints, speed)
                return None
            if test.loose and not self.practice:
                check_loose(config, self.history)
                return None
            last = self.history.last(config)
            for name in test.needs:
                line = last.get(name)
                if not line or line["old"] or line["missing"] or line["status"] == "fail":
                    return {"test": name, "text": f'first pass "{tests.BY_NAME[name].title}".'}
        except NotTested as e:
            return {"test": e.test, "text": str(e).removesuffix(PAGE).strip()}
        except ConfigError as e:
            return {"test": "", "text": str(e)}
        return None

    def parts(self, config: Config) -> list[status.Part]:
        return status.parts(config, self.settings_file, self.calibration)

    def screen_pedal(self, config: Config) -> bool:
        """Whether the page has to be the pedal, for dry runs."""
        return self.practice or drivers.is_mock(config.inputs.hold.driver)

    # --- what the page can do

    def start(self, name: str, params: dict[str, Any], tab: str = "") -> None:
        if name not in tests.BY_NAME:
            raise ConfigError("there is no such test")
        with self._lock:
            if self.job and self.job.running:
                raise ConfigError("another test is still running. End it first")
            if self.job:  # its result decides whether the next one may start
                self._keep(self.job)
            self._start(tests.BY_NAME[name], params)
            self._owner, self._seen = tab, time.monotonic()

    def _start(self, test: tests.Test, params: dict[str, Any]) -> None:
        config = self.config()
        bench = Bench(
            config, tests.read_params(test, params), self.motion, self.calibration,
            self._references, self.library.recordings, self.library.results, self.history,
            self.panel.path if self.practice else None,
        )  # fmt: skip
        tests.check_allowed(test, bench)
        if not self.practice and drivers.is_mock(config.inputs.hold.driver):
            bench.params["screen_pedal"] = str(self.panel.path)
        self.panel["pedal"] = 0.0
        joints, _ = tests.asked(test, config, bench.params)
        try:
            run = self.history.begin(test.name, config, joints, part_of(test.name, bench.params))
        except OSError as e:
            raise ConfigError(
                f"the test was not started, because its result could not be kept: {e}. Look at "
                f"{self.history.path}"
            ) from None
        try:
            self.job = Job(test.name, bench, run)
        except BaseException:
            self.history.current = ""
            raise

    def set_panel(self, values: dict[str, Any], tab: str = "") -> None:
        """Practice arms, and the pedal on the screen."""
        for name, value in values.items():
            if name not in NAMES or not (self.practice or name == "pedal"):
                raise ConfigError(f"there is no {name}")
            number = float(value)
            if not np.isfinite(number):
                raise ConfigError(f"{name}: give a number")
            if name == "pedal" and number:
                self.works_in(tab)
            self.panel[name] = number

    def alive(self, tab: str = "") -> None:
        """This tab works. One that is only open, but frozen, does not say this. Another tab that
        is still open must not keep a test going after the one with the test was closed."""
        if tab == self._owner:
            self._seen = time.monotonic()

    def works_in(self, tab: str) -> None:
        """The person has pressed something here, so from now on this tab counts."""
        self._owner, self._seen = tab, time.monotonic()

    def between_tests(self, change: Callable[[], object]) -> None:
        """A test that is just starting must see either all of this change or nothing of it."""
        with self._lock:
            if self.job and self.job.running:
                raise ConfigError("a test is running. End it first")
            change()

    def close(self) -> None:
        self._closing.set()
        if self.job:
            self.job.close()
            self._keep(self.job)
        shutil.rmtree(self._folder, ignore_errors=True)

    # --- in the background

    def _look_after(self) -> None:
        while not self._closing.wait(0.25):
            # Whatever goes wrong here, the next round must come. Without this thread, a closed
            # page would stop nothing.
            try:
                self._look_once()
            except Exception:
                logging.exception("the page could not look after the test")

    def _look_once(self) -> None:
        job, gone = self.job, time.monotonic() - self._seen
        if job:
            job.beat()
        if job and job.running and gone > CLOSED_S:
            test = tests.BY_NAME[job.name]
            if test.moves or test.loose:
                job.stop()
        if self.panel["pedal"] and (gone > CLOSED_S or (not self.viewers and gone > 0.5)):
            self.panel["pedal"] = 0.0  # nobody can hold a button on a closed page
        if job:
            self._keep(job)

    def _keep(self, job: Job) -> None:
        with self._lock:  # until it is written: whoever comes next needs it
            if job.verdict is None or self._saved is job:
                return
            self._saved = job
            self._write_down(job, job.verdict)

    def _write_down(self, job: Job, v: dict[str, Any]) -> None:
        wanted = ("model", "tested", "part", "hardware", "tried", "slower", "again")
        kept = {k: v["data"][k] for k in wanted if k in v["data"]}
        try:
            verdict = Verdict(v["status"], v["summary"], kept)
            tested = job.tested
            if job.name == "calibration":  # it has just changed what it tested
                tested = replace(tested, mapping=self.config().mapping)
            joints, _ = tests.asked(tests.BY_NAME[job.name], tested, job.params)
            self.history.add(job.name, tested, verdict, job.results, joints, job.run)
            self._trouble = ""
        except Exception as e:
            # The line from its start stays alone then, and counts as failed.
            logging.exception("this result could not be kept")
            title = tests.BY_NAME[job.name].title
            self._trouble = (
                f'THE RESULT OF "{title}" COULD NOT BE KEPT ({e}). It counts as failed, whatever '
                "it was. Repair that, then do the test again."
            )
        finally:
            self.history.current = ""


class Handler(BaseHTTPRequestHandler):
    page: Page
    _shown = ""
    """The key that the present request has shown."""
    protocol_version = "HTTP/1.1"
    server_version = "vla-fr5"
    timeout = STRANGER_S
    """Until this connection has shown the key. After that it may be silent as long as it likes: one
    that is closed while the page wants to press Stop on it would lose the press."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    @property
    def _door(self) -> Server:
        return cast(Server, self.server)

    def _port(self) -> int:
        return int(self._door.server_address[1])

    # --- who may ask

    def _meant_for_this_page(self) -> bool:
        """Another web page can send a request here, under its own name."""
        port = self._port()
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _allowed(self) -> bool:
        if not self._meant_for_this_page():
            return False
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        given, key = cookie.get(f"vla_fr5_{self._port()}"), self._door.cookie_key
        if given is None or not same(given.value, key):
            return False
        self._shown = key
        self._door.known(self.connection)
        self.connection.settimeout(None)
        return True

    def _may_press(self) -> bool:
        """Stop needs no second key: it can do no harm, and must always work."""
        return urlsplit(self.path).path == "/api/stop" or same(
            self.headers.get("X-Key", ""), self._door.press_key
        )

    def _refuse(self) -> None:
        self.close_connection = True
        text = "Open the page with the address that `vla-fr5 web` shows in the terminal."
        self._send(403, text.encode(), "text/plain; charset=utf-8")

    # --- requests

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        port = self._port()
        if not self._meant_for_this_page():
            return self._refuse()
        if url.path == "/" and (keys := self._door.opens(query.get("key", ""))):
            cookie_key, press_key = keys
            self.send_response(303)
            cookie = f"vla_fr5_{port}={cookie_key}; HttpOnly; SameSite=Strict; Path=/"
            self.send_header("Set-Cookie", cookie)
            # Behind the #, so that the browser sends it nowhere. The page keeps it for itself.
            self.send_header("Location", f"/#key={press_key}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not self._allowed():
            return self._refuse()
        page, library = self.page, self.page.library
        match url.path:
            case "/events":
                return self._events()
            case "/picture":
                job = page.job
                _, data = job.pictures.get(query.get("name", ""), (0, b"")) if job else (0, b"")
                return self._send(200 if data else 404, data, "image/jpeg")
            case "/video":
                return self._answer(
                    lambda: self._file(
                        library.video(query["name"], int(query["episode"]), query["camera"])
                    ),
                    raw=True,
                )
            case "/api/state":
                return self._answer(page.state)
            case "/api/recording":
                return self._answer(lambda: library.recording(query["name"]))
            case "/api/episode":
                return self._answer(lambda: library.episode(query["name"], int(query["episode"])))
            case "/api/trials":
                return self._answer(library.trials)
            case "/api/settings":
                return self._answer(lambda: settings.read(page.config(), page.settings_file))
            case "/api/history":
                return self._answer(lambda: page.history.finished()[-200:])
        file = STATIC / ("index.html" if url.path == "/" else url.path.removeprefix("/"))
        if file.resolve().parent != STATIC.resolve() or not file.is_file():
            return self._send(404, b"not found", "text/plain")
        kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        return self._send(200, file.read_bytes(), f"{kind}; charset=utf-8")

    def do_POST(self) -> None:
        port = self._port()
        origin = self.headers.get("Origin", f"http://{self.headers.get('Host')}")
        good = (f"http://127.0.0.1:{port}", f"http://localhost:{port}")
        length = self.headers.get("Content-Length", "0")
        kind = self.headers.get("Content-Type", "")
        if (
            not self._allowed() or not self._may_press()
            or origin not in good or not kind.startswith("application/json")
            or "Transfer-Encoding" in self.headers  # then the length means nothing
            or not (length.isascii() and length.isdigit() and int(length) <= LONGEST_REQUEST)
        ):  # fmt: skip
            return self._refuse()
        self.connection.settimeout(STRANGER_S)
        body = self.rfile.read(int(length))
        self.connection.settimeout(None)
        if not same(self._shown, self._door.cookie_key) or not self._may_press():
            return self._refuse()  # the key has changed while somebody held the rest back

        def act() -> dict[str, Any]:
            try:
                sent = json.loads(body or b"{}")
            except ValueError:
                raise ConfigError("this request cannot be read") from None
            if not isinstance(sent, dict):
                raise ConfigError("this request cannot be read")
            self._act(urlsplit(self.path).path, sent)
            return {}

        self._answer(act)

    def _act(self, path: str, sent: dict[str, Any]) -> None:
        page, job = self.page, self.page.job
        tab = self.headers.get("X-Tab", "")[:64]
        match path:
            case "/api/start":
                page.start(str(sent.get("test")), dict(sent.get("params") or {}), tab)
            case "/api/press":
                if job:
                    # A slow connection can bring the answer to a test that is long over, and the
                    # next one has a question with the same number. It must not start anything, nor
                    # make that old tab the one that keeps the new test going.
                    question = int(sent["id"])
                    if str(sent.get("run")) != job.id or question != job.question:
                        raise ConfigError("this question is not open any more")
                    page.works_in(tab)
                    job.press(question, str(sent["key"]), int(sent.get("checked", 0)))
            case "/api/stop":
                page.panel["pedal"] = 0.0
                if job:
                    job.stop()
            case "/api/alive":
                page.alive(tab)
            case "/api/exchanged":
                if not (what := str(sent.get("what", "")).strip()):
                    raise ConfigError("write what you have exchanged")
                page.between_tests(lambda: page.history.exchanged(what[:200]))
            case "/api/panel":
                page.set_panel(sent, tab)
            case "/api/leave_out":
                page.library.leave_out(sent["name"], int(sent["episode"]), bool(sent["out"]))
            case "/api/settings":
                if page.practice:
                    raise ConfigError("practice uses no settings")
                page.between_tests(
                    lambda: settings.write(sent, page.settings_file, page.calibration)
                )
            case _:
                raise ConfigError("there is no such action")

    # --- answers

    def _answer(self, make: Callable[[], Any], raw: bool = False) -> None:
        try:
            value = make()
        except EXPECTED as e:
            value, code = {"error": str(e)}, 400
        except (KeyError, ValueError, TypeError) as e:
            value, code = {"error": f"this request is wrong: {e}"}, 400
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:
            logging.exception("a fault in the program")
            text = f"This is a fault in the program: {type(e).__name__}: {e}"
            value, code = {"error": text}, 500
        else:
            if raw:
                return
            code = 200
        self._send(code, json.dumps(plain(value)).encode(), "application/json")

    def _send(self, code: int, data: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _file(self, path: Path) -> None:
        """A video, in the parts that the browser asks for."""
        size = path.stat().st_size
        first, last, code = 0, size - 1, 200
        if (wanted := self.headers.get("Range", "")).startswith("bytes="):
            low, _, high = wanted.removeprefix("bytes=").split(",")[0].partition("-")
            first = int(low) if low else max(0, size - int(high))
            last = min(size - 1, int(high)) if low and high else size - 1
            code = 206
        if first > last:
            return self._send(416, b"", "text/plain")
        self.send_response(code)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(last - first + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        with open(path, "rb") as file:
            file.seek(first)
            left = last - first + 1
            try:
                while left and (data := file.read(min(left, 1 << 16))):
                    self.wfile.write(data)
                    left -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    def _events(self) -> None:
        """Everything that changes, as long as the page is open."""
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b"retry: 300\n\n")
        page, key = self.page, self._shown  # not the key of now: it may have changed since
        with page._lock:
            page.viewers += 1
        job, count, live, panel, sent = None, 0, -1, None, 0.0
        try:
            while not page._closing.is_set() and self._door.cookie_key == key:
                out: dict[str, Any] = {}
                now = time.monotonic()
                if page.job is not job:
                    job, count, live = page.job, 0, -1
                    out["test"], out["run"] = (job.name, job.id) if job else (None, None)
                    out["dry"] = bool(job and job.params.get("dry"))
                if job:
                    if len(job.events) > count:
                        out["events"] = job.events[count:]
                        count += len(out["events"])
                    if job.live_number != live:
                        live, out["live"] = job.live_number, job.live
                    if job.pictures and live != -1:
                        out["pictures"] = {n: p[0] for n, p in job.pictures.items()}
                if page.practice and (values := page.panel.all()) != panel:
                    panel = out["panel"] = values
                if out or now - sent > 1:
                    sent = now
                    self.wfile.write(f"data: {json.dumps(plain(out))}\n\n".encode())
                    self.wfile.flush()
                time.sleep(TICK_S)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            with page._lock:
                page.viewers -= 1


def same(a: str, b: str) -> bool:
    """Takes equally long for every wrong key, so nobody can guess it letter by letter."""
    return secrets.compare_digest(a.encode(), b.encode())


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, page: Page, port: int, warn: Callable[[str], object] = lambda text: None
    ) -> None:
        self.page = page
        self._new_keys()
        self._strangers: dict[socket.socket, float] = {}
        self._at_the_door = threading.Lock()
        self._once, self._warn = secrets.token_urlsafe(16), warn
        self._made = time.monotonic()
        self._used: float | None = None
        self._one_at_a_time = threading.Lock()
        super().__init__(("127.0.0.1", port), type("PageHandler", (Handler,), {"page": page}))

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/?key={self.key}"

    @property
    def address_for_once(self) -> str:
        """For starting the browser. Other users of this computer can see how a program was started,
        so this one opens the page only a single time, and only at the beginning."""
        return f"http://127.0.0.1:{self.server_address[1]}/?key={self._once}"

    # --- connections that have not shown the key

    def process_request(self, request: Any, client_address: Any) -> None:
        with self._at_the_door:
            self._strangers[request] = time.monotonic()
            crowd = list(self._strangers)[: max(0, len(self._strangers) - STRANGERS)]
        self._send_away(crowd)
        super().process_request(request, client_address)

    def service_actions(self) -> None:
        """Twice a second. A limit for one read is not enough: a letter now and then would keep a
        connection open for ever."""
        end = time.monotonic() - STRANGER_S
        with self._at_the_door:
            late = [s for s, began in self._strangers.items() if began < end]
        self._send_away(late)

    def known(self, connection: Any) -> None:
        with self._at_the_door:
            self._strangers.pop(connection, None)

    def _send_away(self, connections: list[socket.socket]) -> None:
        for connection in connections:
            self.known(connection)
            with contextlib.suppress(OSError):  # its own thread closes it then
                connection.shutdown(socket.SHUT_RDWR)

    def shutdown_request(self, request: Any) -> None:
        self.known(request)
        super().shutdown_request(request)

    # --- the keys

    def _new_keys(self) -> None:
        self.key = secrets.token_urlsafe(16)
        """In the address. Only the terminal shows it."""
        self.cookie_key = secrets.token_urlsafe(16)
        """In the cookie. Every program on 127.0.0.1 that the browser visits gets to see it, so it
        must never be good for anything else, above all not for getting another key."""
        self.press_key = secrets.token_urlsafe(16)
        """For the buttons. Only pages of this very address can read it."""

    def opens(self, key: str) -> tuple[str, str] | None:
        """The keys for the cookie and for the buttons, or None. They are those that were right at
        the moment of this decision. Whoever asked for them later could get the new ones, which are
        not for them."""
        with self._one_at_a_time:
            if not same(key, self._once):
                return (self.cookie_key, self.press_key) if same(key, self.key) else None
            now = time.monotonic()
            if self._used is None and now - self._made < ONCE_S:
                self._used = now
                return self.cookie_key, self.press_key
            if self._used is not None and now - self._used < ONCE_S:
                # The browser of this person and somebody else: one of them was faster. Nobody knows
                # which one, so the page is closed for both.
                self._used = float("-inf")
                self._new_keys()
                self._warn(
                    "SOMEBODY ELSE ON THIS COMPUTER TRIED TO OPEN THIS PAGE. Nobody can use it any "
                    f"more. Open this new address, and tell nobody:\n\n  {self.address}\n"
                )
            return None

    def handle_error(self, request: Any, client_address: Any) -> None:
        logging.debug("a request failed", exc_info=True)


def run_web(page: Page, port: int, stop: Callable[[], object], browser: bool = True) -> int:
    try:
        server = Server(page, port, print)
    except OSError as e:
        page.close()
        raise ConfigError(f"port {port} cannot be used ({e}). Add for example --port 8020") from e
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if page.practice:
        print("Practice: every device is on the screen. Nothing real is connected.")
    elif page.motion:
        print("Motion is enabled on this page. The FR5 moves only while the pedal is held.")
    else:
        print("No test on this page can move the FR5. Some make the UR3 loose: hold it then.")
    print(f"Open this address on this computer:\n\n  {server.address}\n")
    print("Ctrl+C ends it.", flush=True)
    if browser:
        webbrowser.open(server.address_for_once)
    try:
        while not stop():
            time.sleep(0.1)
        print("\nStopping.")
    finally:
        page.close()
        server.shutdown()
    return 0
