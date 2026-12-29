"""The page: who may use it, what it can start, and that it never keeps the FR5 moving."""

import copy
import http.client
import json
import os
import select
import signal
import socket
import threading
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from conftest import with_table

from vla_fr5.bench import tests as bench_tests
from vla_fr5.bench.setup import Bench
from vla_fr5.bench.talk import Verdict
from vla_fr5.config import ConfigError, load_config
from vla_fr5.interfaces import Frame
from vla_fr5.web import server as web
from vla_fr5.web import settings
from vla_fr5.web.jobs import SETTLE_S, Job

NOBODY = "leader:\n  ip: 192.0.2.10\nfollower:\n  ip: 192.0.2.11\n"


class Browser:
    """One browser with the page open."""

    def __init__(self, page):
        self.page, self.server = page, web.Server(page, 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]
        self.cookie = f"vla_fr5_{self.port}={self.server.cookie_key}"
        self.key = self.server.press_key
        self.events, self.tab = None, "first"

    def another_tab(self):
        other = copy.copy(self)
        other.events, other.tab = None, "second"
        return other

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        sent = {"Cookie": self.cookie, "Content-Type": "application/json", "X-Tab": self.tab}
        sent["X-Key"] = self.key
        sent |= headers
        c.request(method, path, None if body is None else json.dumps(body), sent)
        answer = c.getresponse()
        data = answer.read()
        c.close()
        return SimpleNamespace(status=answer.status, data=data, headers=answer.headers)

    def get(self, path, **headers):
        return self.ask("GET", path, **headers)

    def post(self, path, body=None, **headers):
        answer = self.ask("POST", path, body or {}, **headers)
        return answer.status, json.loads(answer.data) if answer.status != 403 else {}

    def open(self):
        """Keep the page open, as a browser does. Without this, motion ends by itself."""
        before = self.page.viewers
        self.events = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        self.events.request("GET", "/events", headers={"Cookie": self.cookie})
        self.stream = self.events.getresponse()
        until(lambda: self.page.viewers > before)
        self.frozen = threading.Event()
        threading.Thread(target=self._live, args=(self.frozen,), daemon=True).start()
        return self

    def _live(self, frozen):
        while not frozen.wait(0.4):
            self.post("/api/alive")

    def close(self):
        if self.events:
            self.frozen.set()
            self.stream.close()
            self.events.close()
            self.events = None

    def question(self, start):
        """Wait for an instruction, and return it."""

        def look():
            asked = [e for e in list(self.page.job.events) if e["type"] == "now"]
            return asked[-1] if asked and asked[-1]["title"].startswith(start) else None

        found = until(look)
        time.sleep(SETTLE_S + 0.05)  # as long as a person needs at least to read it
        return found


def until(look, longest_s=30):
    end = time.monotonic() + longest_s
    while time.monotonic() < end:
        if found := look():
            return found
        time.sleep(0.02)
    raise AssertionError("this did not happen in time")


@pytest.fixture
def browser(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "PRACTICE", tmp_path / "practice")
    b = Browser(web.Page(practice=True))
    yield b
    b.close()
    b.page.close()
    b.server.shutdown()


@pytest.fixture
def real(tmp_path):
    """The page for robots that nobody has."""
    file = tmp_path / "local.yaml"
    file.write_text(NOBODY)

    def make(motion=False):
        made.append(
            Browser(
                web.Page(
                    motion=motion, config_file=file, recordings=tmp_path / "datasets",
                    results=tmp_path / "results", calibration=tmp_path / "calibration.yaml",
                    history=tmp_path / "history.jsonl",
                )
            )
        )  # fmt: skip
        return made[-1]

    made = []
    yield make
    for b in made:
        b.page.close()
        b.server.shutdown()


# --- who may ask


def test_only_the_address_from_the_terminal_opens_the_page(browser):
    assert browser.get("/", Cookie="").status == 403
    assert browser.get("/api/state", Cookie=f"vla_fr5_{browser.port}=wrong").status == 403
    assert browser.get("/?key=wrong", Cookie="").status == 403
    opened = browser.get(f"/?key={browser.server.key}", Cookie="")
    assert opened.status == 303 and "HttpOnly" in opened.headers["Set-Cookie"]
    page = browser.get("/")
    assert page.status == 200 and b"Robot bench" in page.data
    assert "default-src 'self'" in page.headers["Content-Security-Policy"]
    assert browser.server.server_address[0] == "127.0.0.1"  # no other computer


def raw(browser, text: str) -> str:
    """The first line of the answer to a request that no browser would send."""
    with socket.create_connection(("127.0.0.1", browser.port), 3) as s:
        s.sendall(text.replace("\n", "\r\n").encode())
        return s.recv(999).decode().split("\r\n")[0]


@pytest.mark.parametrize(
    "length", ["Content-Length: -1", "Content-Length: x", "Content-Length: 2000000",
               "Content-Length: \u0662", "Transfer-Encoding: chunked"]
)  # fmt: skip
def test_a_request_with_a_wrong_length_is_refused_at_once(browser, length):
    text = (
        f"POST /api/alive HTTP/1.1\nHost: 127.0.0.1:{browser.port}\nCookie: {browser.cookie}\n"
        f"X-Key: {browser.key}\n"
        f"Content-Type: application/json\n{length}\n\n{{}}"
    )
    assert " 403 " in raw(browser, text)
    assert " 200 " in raw(browser, text.replace(length, "Content-Length: 2"))


def test_the_key_opens_nothing_under_another_name(browser):
    for key in (browser.server.key, browser.server._once):
        assert " 403 " in raw(browser, f"GET /?key={key} HTTP/1.1\nHost: evil.example\n\n")
    assert browser.server._used is None


def test_a_button_needs_a_key_that_no_other_port_can_read(browser):
    """The browser gives the cookie to every program on 127.0.0.1 that this person looks at."""
    opened = browser.get(f"/?key={browser.server.key}", Cookie="")
    assert opened.headers["Location"] == f"/#key={browser.server.press_key}"
    assert browser.server.press_key not in opened.headers["Set-Cookie"]
    for wrong in ("", "wrong", browser.server.key, browser.server.cookie_key):
        assert browser.post("/api/start", {"test": "computer"}, **{"X-Key": wrong})[0] == 403
        assert browser.post("/api/alive", **{"X-Key": wrong})[0] == 403
        assert browser.post("/api/stop", **{"X-Key": wrong})[0] == 200  # always
    assert browser.page.job is None


def test_whoever_sees_the_cookie_gets_no_other_key(browser):
    """The browser shows the cookie to other programs. One of them traded it for the button key."""
    server, name = browser.server, f"vla_fr5_{browser.port}"
    opened = browser.get(f"/?key={server.key}", Cookie="")
    cookie = opened.headers["Set-Cookie"].split(";")[0].removeprefix(f"{name}=")
    assert browser.get("/api/state", Cookie=f"{name}={cookie}").status == 200
    for shown in ("", f"{name}={cookie}"):
        answer = browser.get(f"/?key={cookie}", Cookie=shown)
        assert "Location" not in answer.headers and "Set-Cookie" not in answer.headers
        assert (
            server.press_key.encode() not in answer.data and server.key.encode() not in answer.data
        )
    assert browser.post("/api/alive", **{"X-Key": cookie})[0] == 403
    for other in (server.key, server.press_key, server._once):  # nor the other way round
        assert browser.get("/api/state", Cookie=f"{name}={other}").status == 403


def test_strangers_cannot_fill_the_page_up(browser, monkeypatch):
    monkeypatch.setattr(web, "STRANGERS", 8)
    door = ("127.0.0.1", browser.port)
    crowd = [socket.create_connection(door, 3) for _ in range(30)]
    until(lambda: len(browser.server._strangers) <= 8)
    assert browser.get("/api/state").status == 200
    assert crowd[0].recv(9) == b""  # the oldest had to go
    # One that says a letter now and then, and never comes to the point.
    monkeypatch.setattr(web, "STRANGER_S", 1.0)
    began = time.monotonic()
    with pytest.raises(OSError):
        while time.monotonic() - began < 8:
            crowd[-1].sendall(b"G")
            time.sleep(0.2)
    assert time.monotonic() - began < 4
    for s in crowd:
        s.close()


def test_a_stranger_who_says_nothing_is_sent_away(browser, monkeypatch):
    monkeypatch.setattr(web.Handler, "timeout", 0.3)
    host = f"Host: 127.0.0.1:{browser.port}\r\n"
    with socket.create_connection(("127.0.0.1", browser.port), 3) as stranger:
        stranger.sendall(b"GET / HT")
        assert stranger.recv(99) == b""
    with socket.create_connection(("127.0.0.1", browser.port), 3) as page:
        # A page that was let in may wait as long as it likes. Its press on Stop must arrive.
        ask = f"GET /style.css HTTP/1.1\r\n{host}Cookie: {browser.cookie}\r\n\r\n".encode()
        page.sendall(ask)
        time.sleep(0.8)
        while page.recv(1 << 20, socket.MSG_DONTWAIT) and select.select([page], [], [], 0.1)[0]:
            pass
        page.sendall(ask)
        assert b" 200 " in page.recv(99)


def test_the_key_that_starts_the_browser_works_once_and_a_thief_is_noticed(browser, monkeypatch):
    """Other users can see how the browser was started, and could be faster than it."""
    server, warned = browser.server, []
    server._warn = warned.append
    once, before = server._once, (server.key, server.cookie_key, server.press_key)
    assert browser.get(f"/?key={once}", Cookie="").status == 303
    assert browser.get("/").status == 200 and not warned
    assert browser.get(f"/?key={once}", Cookie="").status == 403
    assert not {*before} & {server.key, server.cookie_key, server.press_key}
    assert server.key in warned[0]
    assert browser.get("/").status == 403  # whoever was first is outside again
    assert browser.get(f"/?key={server.key}", Cookie="").status == 303
    assert browser.get(f"/?key={once}", Cookie="").status == 403 and len(warned) == 1


def test_a_thief_at_the_same_moment_does_not_get_the_new_key(browser, monkeypatch):
    """The key changes between the decision about a request and the answer to it."""
    server, port = browser.server, browser.port
    once, before = server._once, server.cookie_key
    opens, send = server.opens, web.Handler.send_response

    def opens_and_then_it_changes(key):
        answer = opens(key)
        opens(once)  # the browser of the person comes a moment later
        return answer

    monkeypatch.setattr(server, "opens", opens_and_then_it_changes)
    thief = browser.get(f"/?key={once}", Cookie="").headers["Set-Cookie"]
    assert server.cookie_key != before and server.cookie_key not in thief
    monkeypatch.undo()
    browser.key = server.press_key

    # The same with the stream of events: it was let in with a key that is no longer right.
    browser.cookie = f"vla_fr5_{port}={server.cookie_key}"

    def changed_meanwhile(self, code, *more):
        server.cookie_key = "another"
        send(self, code, *more)

    monkeypatch.setattr(web.Handler, "send_response", changed_meanwhile)
    stream = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    stream.request("GET", "/events", headers={"Cookie": browser.cookie})
    answer = stream.getresponse()
    while line := answer.readline():  # it ends at once, and tells nothing
        assert not line.startswith(b"data:")
    stream.close()


@pytest.mark.parametrize("then", ["the key changes", "nothing comes"])
def test_a_request_that_is_held_back_cannot_act_later(browser, monkeypatch, then):
    """It was let in with a key that was right at its beginning."""
    monkeypatch.setattr(web, "STRANGER_S", 0.5)
    done = []
    monkeypatch.setattr(web.Handler, "_act", lambda self, *what: done.append(what) or {})
    begin = (
        f"POST /api/alive HTTP/1.1\r\nHost: 127.0.0.1:{browser.port}\r\n"
        f"Cookie: {browser.cookie}\r\nContent-Type: application/json\r\n"
        f"X-Key: {browser.key}\r\nContent-Length: 2\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", browser.port), 3) as thief:
        thief.sendall(begin.encode())
        time.sleep(0.2)
        if then == "the key changes":
            browser.server.cookie_key = "another"
            thief.sendall(b"{}")
            assert b" 403 " in thief.recv(99)
        else:
            assert thief.recv(99) == b""
    assert not done


def test_the_key_that_starts_the_browser_is_only_for_the_beginning(browser, monkeypatch):
    server = browser.server
    server._made -= web.ONCE_S + 1
    assert browser.get(f"/?key={server._once}", Cookie="").status == 403
    server._made, server._used = time.monotonic(), time.monotonic() - web.ONCE_S - 1
    key = server.key
    assert browser.get(f"/?key={server._once}", Cookie="").status == 403
    assert server.key == key  # an old address in the history of the browser harms nobody


def test_nothing_changes_under_a_test_that_is_starting(browser, monkeypatch):
    page, inside, go_on = browser.page, threading.Event(), threading.Event()

    def slow(*args):
        inside.set()
        go_on.wait(5)
        page.job = SimpleNamespace(name="computer", running=True)

    monkeypatch.setattr(page, "_start", slow)
    monkeypatch.setattr(page, "_look_once", lambda: None)
    starting = threading.Thread(target=page.start, args=("computer", {}))
    starting.start()
    inside.wait(5)
    answers = []
    change = threading.Thread(
        target=lambda: answers.append(browser.post("/api/exchanged", {"what": "a new gripper"}))
    )
    change.start()
    time.sleep(0.2)
    assert not answers  # it waits until the test has started, or has been refused
    go_on.set()
    starting.join(5)
    change.join(5)
    assert answers[0][0] == 400 and "a test is running" in answers[0][1]["error"]
    assert not page.history.lines()
    page.job = None


def test_another_web_page_cannot_start_anything(browser):
    start = {"test": "computer"}
    for wrong in (
        {"Origin": "http://evil.example"}, {"Host": "evil.example"}, {"Cookie": ""},
        {"Content-Type": "text/plain"}, {"Origin": "null"},
    ):  # fmt: skip
        assert browser.post("/api/start", start, **wrong)[0] == 403, wrong
    assert browser.page.job is None


@pytest.mark.parametrize(
    "path", ["/../server.py", "/..%2fserver.py", "/static/app.js", "/nothing.js", "//etc/passwd"]
)
def test_only_the_files_of_the_page_are_served(browser, path):
    assert browser.get(path).status == 404


@pytest.mark.parametrize("name", ["../../config", "", "/etc", ".hidden", "a/b"])
def test_a_name_from_the_page_leads_nowhere_else(browser, name):
    from urllib.parse import quote

    for path in ("/api/recording", "/api/episode", "/video"):
        assert browser.get(f"{path}?name={quote(name, safe='')}&episode=0&camera=x").status == 400
    assert browser.post("/api/leave_out", {"name": name, "episode": 0, "out": True})[0] == 400


def test_every_file_of_the_page_is_there_and_nothing_comes_from_outside(browser):
    import re

    for file in web.STATIC.iterdir():
        assert browser.get(f"/{file.name}").status == 200
        text = file.read_text()
        assert not re.search(r"https?://(?!www\.w3\.org/)", text), file
        for used in re.findall(r'from "\./([\w.]+)"', text):
            assert (web.STATIC / used).is_file()


# --- tests on the page


def test_a_test_with_its_whole_checklist(browser):
    browser.open()
    status, said = browser.post("/api/start", {"test": "one_joint", "params": {"angle": 6}})
    assert status == 200, said
    question = browser.question("Joint 6 of the FR5 will turn")
    count, page = len(question["checks"]), browser.page
    assert count >= 4 and browser.post("/api/start", {"test": "computer"})[0] == 400

    press = {"run": page.job.id, "id": question["id"], "key": "go"}
    browser.post("/api/press", press | {"checked": count - 1})  # one point is not ticked
    browser.post("/api/press", press | {"checked": count, "id": question["id"] - 1})  # too late
    time.sleep(1)
    assert [e for e in page.job.events if e["type"] == "now"][-1] == question
    browser.post("/api/press", press | {"checked": count})
    browser.question("Hold the pedal")
    until(lambda: page.job.live.get("state") == "IDLE")
    browser.post("/api/panel", {"pedal": 1})
    until(lambda: page.job.live.get("state") == "FOLLOWING")

    # The page is closed: the pedal on the screen is let go, and the test ends.
    browser.close()
    until(lambda: page.panel["pedal"] == 0, 5)
    until(lambda: not page.job.running, 10)
    assert page.job.verdict["status"] == "skip"
    until(lambda: len(page.history.finished()) and not page.history.current)
    assert "one_joint" not in page.history.last(page.config())  # counts as nothing


def test_the_stop_button(browser):
    browser.open()
    browser.post("/api/start", {"test": "repeatability"})
    question = browser.question("The FR5 will go")
    press = {"run": browser.page.job.id, "id": question["id"], "key": "go", "checked": 9}
    browser.post("/api/press", press)
    until(lambda: browser.page.job.live.get("state") == "IDLE")
    browser.post("/api/panel", {"pedal": 1})
    until(lambda: browser.page.job.live.get("state") == "FOLLOWING")
    browser.post("/api/stop")
    assert browser.page.panel["pedal"] == 0
    until(lambda: not browser.page.job.running, 10)
    still = browser.page.panel.arm("fr5")
    time.sleep(0.3)
    assert np.allclose(browser.page.panel.arm("fr5"), still, atol=1e-6)


def test_a_calibration_counts_with_the_values_it_saved(browser, monkeypatch):
    """Saving changes the settings that the result belongs to."""
    page = browser.page
    before = page.config()
    text = yaml.safe_dump(
        {"mapping": {"sign": [1, 1, 1, 1, 1, -1], "offset_deg": [0] * 6, "calibrated": "today"}}
    )
    page.calibration.write_text(text)
    verdict = {"status": "ok", "summary": "", "data": {}}
    job = SimpleNamespace(
        name="calibration", tested=before, verdict=verdict, results=[], params={}, run=""
    )  # fmt: skip
    page._keep(job)
    assert page.config().mapping != before.mapping
    assert not page.history.last(page.config())["calibration"]["old"]


@pytest.mark.parametrize("slower", [1, 4])
def test_the_speed_that_a_model_was_tested_for_is_written_down(browser, slower):
    """Without it, a model that answers in time only when slow was let loose at full speed."""
    page = browser.page
    verdict = {"status": "ok", "summary": "", "data": {"model": "m", "slower": slower}}
    page._keep(SimpleNamespace(
        name="answers", tested=page.config(), verdict=verdict, results=[], params={}, run="",
    ))  # fmt: skip
    line = page.history.last(page.config(), "m")["answers"]
    assert line["slower"] == slower and line["model"] == "m"


def go(browser, title, **press):
    """Tick everything and go on."""
    question = browser.question(title)
    answer = {"run": browser.page.job.id, "id": question["id"], "key": "go"}
    answer["checked"] = len(question["checks"])
    return browser.post("/api/press", answer | press)


@pytest.mark.parametrize("how", ["closed", "frozen"])
def test_a_loose_ur3_does_not_stay_loose_without_the_page(browser, how):
    """The rehearsal moves no FR5, but the UR3 hangs in someone's hand."""
    browser.open()
    page = browser.page
    assert browser.post("/api/start", {"test": "rehearsal"})[0] == 200
    go(browser, "Hold the UR3")
    until(lambda: page.job.live.get("state") == "IDLE")
    time.sleep(2 * web.CLOSED_S)
    assert page.job.running  # the page is there
    if how == "closed":
        browser.close()
    else:
        browser.frozen.set()  # its connection stays open
        assert page.viewers == 1
    until(lambda: not page.job.running, 10)
    assert page.job.verdict["summary"] == "Stopped before the end."


def test_a_late_answer_to_the_test_before_starts_nothing(browser):
    """The last point of a checklist was ticked, but the connection was slow. Meanwhile somebody
    has ended that test in another tab, and begun one that makes the UR3 loose. Both count their
    questions from 1."""
    page, second = browser.page, browser.open().another_tab().open()
    try:
        browser.post("/api/start", {"test": "one_joint", "params": {"angle": 6}})
        old = browser.question("Joint 6 of the FR5 will turn")
        late = {"run": page.job.id, "id": old["id"], "key": "go", "checked": len(old["checks"])}
        second.post("/api/stop")
        until(lambda: not page.job.running)
        assert second.post("/api/start", {"test": "rehearsal"})[0] == 200
        new = second.question("Hold the UR3")
        assert new["id"] == old["id"] and len(new["checks"]) <= len(old["checks"])
        for wrong in ({}, {"run": ""}, {"run": page.job.id, "id": 0}):
            status, said = browser.post("/api/press", late | wrong)
            assert status == 400 and "not open any more" in said["error"]
        assert browser.post("/api/press", {**late, "run": None})[0] == 400
        time.sleep(1.5)
        assert page.job.question == new["id"] and not page.job.live.get("state")
        assert page._owner == second.tab  # the old tab does not keep the new test going either
        assert go(second, "Hold the UR3")[0] == 200
        until(lambda: page.job.live.get("state") == "IDLE")
        assert browser.post("/api/stop")[0] == 200  # Stop works from everywhere
        until(lambda: not page.job.running)
    finally:
        second.close()


def test_another_open_tab_does_not_keep_the_fr5_moving(browser):
    """The person closes the tab with the test, as FIRST_MOTION.md asks for."""
    page, second = browser.page, browser.open().another_tab().open()
    browser.post("/api/start", {"test": "follow", "params": {"speed": 10}})
    go(browser, "The FR5 will copy")
    until(lambda: page.job.live.get("state") == "IDLE")
    browser.post("/api/panel", {"pedal": 1})
    until(lambda: page.job.live.get("state") == "FOLLOWING")
    time.sleep(1.5 * web.CLOSED_S)
    assert page.job.live.get("state") == "FOLLOWING"
    browser.close()
    try:
        until(lambda: not page.job.running, 2 * web.CLOSED_S + 2)
        assert page.viewers == 1 and not page.panel["pedal"]
    finally:
        second.close()


@pytest.mark.parametrize("dry", [True, False])
def test_the_page_knows_that_a_repetition_is_dry(browser, dry):
    """Only then it may offer its own pedal, and without it a dry run cannot be steered."""
    browser.page.job = SimpleNamespace(
        id="1", name="replay", params={"dry": dry}, events=[], live={}, live_number=0, pictures={},
        running=False, verdict=None, close=lambda: None,
    )  # fmt: skip
    browser.open()
    told = b""
    while b'"test"' not in told:
        told = browser.stream.readline()
    assert json.loads(told.removeprefix(b"data: "))["dry"] is dry
    browser.page.job = None


def test_the_person_may_go_on_in_another_tab(browser):
    page, second = browser.page, browser.open().another_tab().open()
    browser.post("/api/start", {"test": "rehearsal"})
    go(second, "Hold the UR3")
    until(lambda: page.job.live.get("state") == "IDLE")
    browser.close()
    time.sleep(2 * web.CLOSED_S)
    assert page.job.running
    second.close()
    until(lambda: not page.job.running, 10)


@pytest.mark.parametrize("hangs", ["only the server", "the test as well"])
def test_a_server_that_hangs_stops_the_test(tmp_path, monkeypatch, hangs):
    """Nobody can press Stop then, and nobody notices that the page was closed."""
    from made_up_person import bench

    b, _ = bench(tmp_path)
    job = Job("rehearsal", b)
    alive = threading.Event()

    def beat():
        while not alive.wait(0.25):
            job.beat()

    threading.Thread(target=beat, daemon=True).start()
    try:
        until(lambda: any(e["type"] == "now" for e in job.events))
        time.sleep(3)
        assert job.running
        if hangs == "the test as well":
            monkeypatch.setattr(job, "_tell", lambda *_: None)
        alive.set()
        until(lambda: not job.running, 8)
        assert job.verdict["summary"] == "Stopped before the end."
    finally:
        job.close()


def results_of(page):
    """Without the lines that say that a test was started."""
    return [line for line in page.history.lines() if not line.get("open")]


def test_no_result_is_lost_when_the_next_test_starts_at_once(browser):
    browser.open()
    page = browser.page
    for i in range(1, 5):
        assert browser.post("/api/start", {"test": "one_joint", "params": {"angle": 3}})[0] == 200
        until(lambda: not page.job.running)
        browser.post("/api/start", {"test": "one_joint", "params": {"angle": 3}})
        assert len(results_of(page)) == 2 * i - 1
        until(lambda: not page.job.running)
        until(lambda n=2 * i: len(results_of(page)) == n)


def test_a_wrong_number_takes_nothing_back(browser):
    """Nothing moved, so the joint is as good as before. The page still says what was wrong."""
    browser.open()
    page, config = browser.page, browser.page.config()
    full = {j: 10.0 for j in range(1, 7)}
    for name in ("one_joint", "stopping", "follow"):
        page.history.add(name, config, Verdict("ok", "", {"tested": full}), [], range(1, 7))
    for name, params in (
        ("one_joint", {"joint": 1, "angle": 3}),
        ("stopping", {"joint": 1, "angle": 4, "speed": 10}),
    ):
        browser.post("/api/start", {"test": name, "params": params})
        until(lambda: not page.job.running)
        assert page.job.verdict["status"] == "fail" and "degrees" in page.job.verdict["summary"]
    page.panel["fr5_cable"] = 0
    browser.post("/api/start", {"test": "follow", "params": {"joint": 0}})
    go(browser, "The FR5 will copy")
    until(lambda: not page.job.running)
    assert page.job.verdict["status"] == "fail"
    until(lambda: len(results_of(page)) == 6)
    for name in ("one_joint", "stopping", "follow"):
        assert page.history.tested(name, config) == full


def test_a_robot_that_is_still_off_does_not_spoil_the_stops(browser):
    """In the morning. The good test of the day comes after it, and must be enough."""
    browser.open()
    page, config = browser.page, browser.page.config()
    lines = [{"name": n, "status": "ok", "text": ""} for n in bench_tests.DAILY]
    page.history.add("stops", config, Verdict("ok", "all six"), lines)
    page.panel["ur3_cable"] = 0
    browser.post("/api/start", {"test": "stops", "params": {"what": "daily"}})
    until(lambda: not page.job.running)
    assert page.job.verdict["status"] == "fail"
    until(lambda: len(page.history.lines()) == 3)  # its start is a line too
    last = page.history.last(config)["stops"]
    assert last["status"] == "ok" and last["summary"] == "all six"
    today = last["time"][:10]
    assert page.history.passed_on(today, config) == {*bench_tests.DAILY}


def test_a_dry_run_is_no_repetition(tmp_path, monkeypatch):
    from made_up_person import Person, bench

    from vla_fr5.web import jobs

    monkeypatch.setattr(jobs.tests, "run", lambda *_: Verdict("ok", ""))
    for dry in (True, False):
        (folder := tmp_path / str(dry)).mkdir()
        b, panel = bench(folder, dry=dry)
        verdict = jobs.attempt("replay", b, Person(panel, []))
        b.history.add("replay", b.config, verdict, [])
        assert ("replay" in b.history.last(b.config)) is not dry


def test_nothing_ends_the_thread_that_watches_the_page(browser, monkeypatch, caplog):
    calls = []

    def broken(job):
        calls.append(job)
        raise ValueError("something nobody thought of")

    browser.open()
    browser.post("/api/start", {"test": "rehearsal"})
    monkeypatch.setattr(browser.page, "_keep", broken)
    until(lambda: len(calls) > 2)
    browser.close()
    until(lambda: not browser.page.job.running, 10)
    assert "could not look after" in caplog.text
    monkeypatch.undo()


def test_stop_works_while_the_test_hangs(browser, monkeypatch):
    """The program behind the page is stuck. The pedal is held and the FR5 follows."""
    from vla_fr5.web import jobs

    monkeypatch.setattr(jobs, "HALT_AFTER_S", 1.0)
    browser.open()
    page = browser.page
    assert browser.post("/api/start", {"test": "follow", "params": {"speed": 10}})[0] == 200
    go(browser, "The FR5 will copy")
    until(lambda: page.job.live.get("state") == "IDLE")
    browser.post("/api/panel", {"pedal": 1})
    until(lambda: page.job.live.get("state") == "FOLLOWING")

    def turned(by):
        """How far the FR5 goes along when joint 6 of the UR3 is turned."""
        ur3, fr5 = page.panel.arm("ur3"), page.panel.arm("fr5")
        for part in np.linspace(0, 1, 20):
            page.panel.set_arm("ur3", ur3 + np.eye(6)[5] * by * part)
            time.sleep(0.03)
        time.sleep(0.5)
        return page.panel.arm("fr5")[5] - fr5[5]

    process = page.job._process.pid
    os.kill(process, signal.SIGSTOP)
    try:
        assert turned(4) == pytest.approx(4, abs=0.3)  # so this would go on
        page.job.stop()
        time.sleep(1.5)
        assert page.panel["pedal"] and abs(turned(-4)) < 0.1
    finally:
        os.kill(process, signal.SIGCONT)
    until(lambda: not page.job.running, 15)


def test_stop_does_not_hide_a_failure():
    from vla_fr5.bench.talk import Stopped
    from vla_fr5.web import jobs

    class Nobody(jobs.Talk):
        now = pressed = live = pictures = say = _add = lambda *a, **k: None
        stopped = lambda self: True  # noqa: E731

    def attempt(monkeypatch, status):
        def test(name, bench, talk):
            talk.result("Other joints", status, "")
            raise Stopped

        monkeypatch.setattr(jobs.tests, "run", test)
        return jobs.attempt("follow", Bench(load_config()), Nobody())

    with pytest.MonkeyPatch.context() as m:
        assert attempt(m, "ok").status == "skip"
        failed = attempt(m, "fail")
    assert failed.status == "fail" and "Other joints" in failed.summary


@pytest.mark.parametrize(
    ("name", "began", "again"),
    [
        ("follow", {"moved": True}, True), ("follow", {}, False), ("rehearsal", {}, False),
        ("rehearsal", {"steered": True}, True), ("stops", {}, True), ("computer", {}, False),
        ("record", {"moved": True}, False),
    ],
)  # fmt: skip
def test_stop_tells_whether_the_test_has_to_be_done_again(monkeypatch, name, began, again):
    from vla_fr5.bench.talk import Stopped
    from vla_fr5.web import jobs

    class Nobody(jobs.Talk):
        now = pressed = live = pictures = say = _add = lambda *a, **k: None
        stopped = lambda self: True  # noqa: E731

    def test(name, bench, talk):
        vars(bench).update(began)
        raise Stopped

    monkeypatch.setattr(jobs.tests, "run", test)
    verdict = jobs.attempt(name, Bench(load_config()), Nobody())
    assert verdict.status == "skip" and bool(verdict.data["again"]) is again
    assert ("once more" in verdict.summary) is again


def test_a_fault_in_the_program_is_shown_on_the_page(browser, monkeypatch):
    monkeypatch.setattr(browser.page, "start", lambda *_: 1 / 0)
    status, said = browser.post("/api/start", {"test": "computer"})
    assert status == 500 and "fault in the program" in said["error"]


def test_the_address_for_starting_the_browser_works_once(browser):
    """Everybody on this computer can read it while the browser starts."""
    path = browser.server.address_for_once.removeprefix(f"http://127.0.0.1:{browser.port}")
    assert browser.server.key not in path
    assert browser.get(path, Cookie="").status == 303
    assert browser.get(path, Cookie="").status == 403
    assert browser.get(f"/?key={browser.server.key}", Cookie="").status == 303
    assert browser.get("/?key=", Cookie="").status == 403


def test_exchanged_hardware(browser):
    page = browser.page
    page.history.add("connections", page.config(), Verdict("ok", ""), [])
    assert page.history.last(page.config())
    assert browser.post("/api/exchanged", {"what": " "})[0] == 400
    assert browser.post("/api/exchanged", {"what": "new gripper"})[0] == 200
    assert not page.history.last(page.config())
    assert "new gripper" in page.history.path.read_text()


# --- a failure is never forgotten


def passed_before(page, name="stops"):
    lines = [{"name": n, "status": "ok", "text": ""} for n in bench_tests.DAILY]
    page.history.add(name, page.config(), Verdict("ok", "good"), lines)


def status_of(page, name="stops"):
    """What the next start of the program finds."""
    from vla_fr5.bench.history import History

    history, config = History(page.history.path), page.config()
    return history.last(config)[name]["status"], history.passed_on(
        datetime.now().astimezone().date().isoformat(), config
    )


def start_the_stops(browser):
    browser.open()
    assert browser.post("/api/start", {"test": "stops", "params": {}})[0] == 200
    browser.question("Press and release the pedal")


def test_ending_the_page_at_once_does_not_lose_a_failure(browser, monkeypatch):
    """The test was over, but the thread that hears its last word was not."""
    listen, page = Job._listen, browser.page

    def late(self):
        time.sleep(4)
        listen(self)

    passed_before(page, "one_joint")
    monkeypatch.setattr(Job, "_listen", late)
    monkeypatch.setattr(web.shutil, "rmtree", lambda *_, **__: None)
    browser.open()
    browser.post("/api/start", {"test": "one_joint", "params": {"angle": 3}})  # it cannot do that
    time.sleep(2)
    page.close()
    assert page.job.verdict["status"] == "fail"
    assert "degrees" in results_of(page)[-1]["summary"]


def test_a_result_that_never_arrives_counts_as_failed(browser):
    """The power failed, or the program was killed. An older good result must not stand."""
    page = browser.page
    for name in ("stops", "one_joint"):
        passed_before(page, name)
    assert status_of(page)[0] == "ok" and set(bench_tests.DAILY) <= status_of(page)[1]
    start_the_stops(browser)
    status, today = status_of(page)
    assert status == "fail" and not today & set(bench_tests.DAILY)
    assert page.history.last(page.config())["stops"]["status"] == "ok"  # it is still going on
    page.job.stop()
    until(lambda: not page.job.running)
    until(lambda: len(results_of(page)) == 3)
    assert status_of(page)[0] == "ok"  # it was only stopped, and nothing had gone wrong


def test_a_result_that_cannot_be_written_counts_as_failed(browser):
    page = browser.page
    passed_before(page)
    start_the_stops(browser)
    page.history.path.chmod(0o444)
    page.job.stop()
    until(lambda: page._trouble)
    note = json.loads(browser.get("/api/state").data)["note"]
    assert "Stops and cables" in note and "counts as failed" in note
    assert page.history.last(page.config())["stops"]["status"] == status_of(page)[0] == "fail"
    # And what cannot be kept is not even started.
    status, said = browser.post("/api/start", {"test": "computer", "params": {}})
    assert status == 400 and "was not started" in said["error"]
    page.history.path.chmod(0o644)


def test_the_test_itself_is_not_stopped_by_its_own_line(browser):
    """Joints that were passed at a high speed stay so while the test runs again."""
    from vla_fr5.bench.history import History

    page, config = browser.page, browser.page.config()
    full = {j: 10.0 for j in range(1, 7)}
    page.history.add("one_joint", config, Verdict("ok", "", {"tested": full}), [], range(1, 7))
    page.history.begin("one_joint", config, [6])
    assert page.history.tested("one_joint", config) == full
    assert 6 not in History(page.history.path).tested("one_joint", config)


# --- presses


class Pipe:
    """The page, for `PipeTalk`."""

    def __init__(self):
        import multiprocessing as mp

        from vla_fr5.web.jobs import PipeTalk

        self.end, theirs = mp.Pipe()
        self.talk = PipeTalk(theirs)

    def press(self, question, key="go", checked=0):
        self.end.send((question, key, checked))
        time.sleep(0.05)
        return self.talk.pressed()

    def received(self):
        found = []
        while self.end.poll(0.3):
            found.append(self.end.recv())
        return found


def test_the_second_half_of_a_double_click_answers_nothing():
    """It hit the button that makes the UR3 loose, which had just taken the place of "Yes"."""
    pipe = Pipe()
    pipe.talk.now("Does it stand still?", "", {"yes": "Yes"})
    assert pipe.press(1, "yes") is None
    time.sleep(SETTLE_S)
    assert pipe.press(1, "yes") == "yes"
    pipe.talk.now("Next", "", {"go": "I hold the UR3. Go on"})
    time.sleep(0.2)
    assert pipe.press(2) is None
    time.sleep(SETTLE_S)
    pipe.talk.now("Next", "a newer text", {"go": "I hold the UR3. Go on"})  # still the same
    assert pipe.press(3) == "go"


def test_a_picture_that_is_none_does_not_silence_the_test():
    """A driver of somebody's own gave it. The page has to hear of it, and the test ends."""
    pipe = Pipe()
    pipe.talk.pictures({"wrist": Frame(np.zeros((4, 4, 3)), 0.0, 1)})
    until(pipe.talk.stopped)  # right after an installation, loading OpenCV alone takes 6 s
    pipe.talk.finish(Verdict("skip", "Stopped"))
    said = pipe.received()
    assert any(m["type"] == "result" and m["status"] == "fail" for m in said)
    assert said[-1]["type"] == "done"


def test_a_test_that_hangs_for_ever_is_ended_and_the_next_can_start(browser, monkeypatch):
    """The software of a device never came back, so Stop did nothing."""
    from vla_fr5.web import jobs

    monkeypatch.setattr(jobs, "HALT_AFTER_S", 0.3)
    monkeypatch.setattr(jobs, "KILL_AFTER_S", 1.5)
    browser.open()
    page = browser.page
    browser.post("/api/start", {"test": "computer", "params": {}})
    until(lambda: page.job.live)
    os.kill(page.job._process.pid, signal.SIGSTOP)
    assert browser.post("/api/stop")[0] == 200
    until(lambda: not page.job.running, 15)
    assert "did not react" in page.job.verdict["summary"]
    assert browser.post("/api/start", {"test": "computer", "params": {}})[0] == 200


def test_a_test_ends_when_the_server_dies(tmp_path):
    from made_up_person import bench

    b, _ = bench(tmp_path, seconds=60)
    job = Job("computer", b)
    until(lambda: job.live)
    process = job._process.pid
    job._pipe.close()  # what the operating system does with a dead server
    job._process.join(15)
    assert job._process.exitcode is not None, process


def test_a_test_that_crashes_says_so(tmp_path):
    from made_up_person import bench

    b, _ = bench(tmp_path, seconds=60)
    job = Job("computer", b)
    until(lambda: job.live)
    os.kill(job._process.pid, signal.SIGKILL)
    until(lambda: not job.running, 15)
    assert job.verdict["status"] == "fail" and "without a result" in job.verdict["summary"]


# --- real robots


def test_without_enable_motion_nothing_can_move(real):
    b = real()
    state = json.loads(b.get("/api/state").data)
    for t in state["tests"]:
        if t["moves"]:
            assert t["locked"]
            params = {"folder": "x", "results": "x", "dry": False}
            assert b.post("/api/start", {"test": t["name"], "params": params})[0] == 400
    assert b.page.job is None


def test_the_lock_of_phase_4_holds_on_the_page(real):
    b = real(motion=True)
    state = json.loads(b.get("/api/state").data)
    assert {"phase 4" in t["locked"].lower() for t in state["tests"] if t["moves"]} == {True}
    for name in ("one_joint", "follow", "repeatability", "test_recording", "trials"):
        params = {"folder": "x", "results": "x", "dry": False}
        status, said = b.post("/api/start", {"test": name, "params": params})
        assert status == 400 and "Phase 4" in said["error"]


def test_the_page_cannot_be_the_arms_of_real_robots(real):
    b = real()
    assert b.post("/api/panel", {"fr5_1": 20})[0] == 400
    assert b.post("/api/panel", {"pedal": 1})[0] == 200  # only used in dry runs
    until(lambda: b.page.panel["pedal"] == 0, 5)  # nobody has the page open


# --- settings


def form(**changes):
    config = load_config()
    return settings.read(config, settings.PROJECT_ROOT / "none.yaml") | {
        "ur3_ip": "192.0.2.10", "fr5_ip": "192.0.2.11", "tasks": ["put the cube in the bowl"],
        "workspace": {"tool_offset_mm": [0, 0, 180], "min_tool_height_mm": 15},
    } | changes  # fmt: skip


def test_only_an_address_that_somebody_chose_is_written_down(tmp_path):
    """The page wrote down the usual one too. It has changed since, and nothing would answer."""
    file = tmp_path / "local.yaml"
    settings.write(form(model="tcp/192.0.2.20:7447"), file, None)
    assert load_config(file).model.address == "tcp/192.0.2.20:7447"
    settings.write(form(model="private"), file, None)
    assert "address" not in file.read_text() and load_config(file).model.address == "private"


def test_a_folder_without_the_sdk_is_not_accepted(tmp_path):
    """Python would run whatever lies there under the names of its own modules."""
    file = tmp_path / "local.yaml"
    with pytest.raises(ConfigError, match="no FAIRINO SDK in"):
        settings.write(form(sdk_path=str(tmp_path)), file, None)
    assert not file.exists()
    (tmp_path / "fairino").mkdir()
    (tmp_path / "fairino" / "Robot.py").touch()
    settings.write(form(sdk_path=str(tmp_path)), file, None)
    assert load_config(file).follower.options["sdk_path"] == str(tmp_path)


def test_settings_are_saved_and_the_old_ones_kept(tmp_path):
    file = tmp_path / "local.yaml"
    file.write_text(NOBODY + "motion:\n  max_speed_deg_s: 5\n")
    settings.write(form(), file, None)
    config = load_config(file)
    assert config.motion.max_speed_deg_s == 5  # what the form does not show stays
    assert config.workspace.enabled and config.workspace.min_tool_height_mm == 15
    assert config.workspace.tool_offset_mm == (0, 0, 180)
    assert "192.0.2.10" in (tmp_path / "local.before.yaml").read_text()
    assert config.leader.payload_kg is None  # nobody has said what it weighs
    settings.write(form(payload_kg="0.4", payload_cog_m=["0", "0", "0.05"]), file, None)
    assert load_config(file).leader.payload_cog_m == (0, 0, 0.05)
    bare = {"tool_offset_mm": ["", "", ""], "no_tool": True, "min_tool_height_mm": 15}
    settings.write(form(workspace=bare), file, None)
    assert load_config(file).workspace.tool_known
    settings.write(form(workspace=bare | {"no_tool": False}), file, None)
    assert not load_config(file).workspace.tool_known
    with pytest.raises(ConfigError, match="cannot be removed"):
        settings.write(
            form(workspace={"tool_offset_mm": [0, 0, 180], "min_tool_height_mm": ""}), file, None
        )


@pytest.mark.parametrize(
    "wrong",
    [
        {"payload_kg": "heavy"}, {"payload_kg": -1}, {"tasks": [" "]}, {"cameras": []},
        {"cameras": [{"name": n, "width": 640, "height": 480, "fps": 30, "device": "/dev/v4l/x"}
                     for n in ("overhead", "wrist")]},
        {"payload_cog_m": ["", "", "0.1"]}, {"payload_cog_m": [0, 0, 50]},
        {"workspace": {"tool_offset_mm": [0, 0, "x"], "min_tool_height_mm": 1}},
    ],
)  # fmt: skip
def test_wrong_settings_change_nothing(tmp_path, wrong):
    file = tmp_path / "local.yaml"
    file.write_text(NOBODY)
    with pytest.raises(ConfigError):
        settings.write(form(**wrong), file, None)
    assert file.read_text() == NOBODY and os.listdir(tmp_path) == ["local.yaml"]


def test_the_page_says_what_is_wrong_in_the_settings_file(real, tmp_path):
    b = real()
    (tmp_path / "local.yaml").write_text("motion:\n  max_speed_deg_s: 900\n")
    state = json.loads(b.get("/api/state").data)
    assert "max_speed_deg_s" in state["problem"] and not state["tests"]


# --- history


def test_what_comes_next(tmp_path):
    from vla_fr5.bench.history import History

    config, history = with_table(load_config()), History(tmp_path / "h.jsonl")
    assert history.next_test(config) == "connections"
    history.add("connections", config, Verdict("warn", ""), [])
    assert history.next_test(config) == "computer"
    history.add("connections", config, Verdict("fail", ""), [])
    assert history.next_test(config) == "connections"
    every = {j: config.motion.max_speed_deg_s for j in range(1, 7)}
    for t in bench_tests.TESTS:
        tested = {**every, 2: 5.0} if t.name == "follow" else every
        history.add(t.name, config, Verdict("ok", "", {"tested": tested}), [])
    assert history.next_test(config) == "follow"
    assert "J2 at 5 deg/s only" in history.last(config)["follow"]["missing"]
    history.add("follow", config, Verdict("ok", "", {"tested": {2: every[2]}}), [])
    assert history.next_test(config) is None
    today = datetime.now().astimezone().date().isoformat()
    passed = history.passed_on(today, config)  # the stops count one by one, and none was seen
    assert "cameras" in passed and not passed & {"stops", *bench_tests.DAILY}


def test_many_results_do_not_slow_the_page_down(tmp_path):
    from vla_fr5.bench.history import History

    config, history = with_table(load_config()), History(tmp_path / "h.jsonl")
    lines = [{"name": f"Result {i}", "status": "ok", "text": "x" * 80} for i in range(10)]
    for t in bench_tests.TESTS:
        history.add(t.name, config, Verdict("ok", "", {"tested": {6: 10.0}}), lines)
    history.path.write_text(history.path.read_text() * 150)
    began = time.monotonic()
    history.last(config)
    history.next_test(config)
    assert len(history.lines()) > 2000 and time.monotonic() - began < 1.0


# --- the lowest height of the tool


def test_saving_the_page_never_lowers_the_protection_of_the_table(tmp_path):
    file = tmp_path / "local.yaml"
    by_hand = "workspace:\n  min_mm: [-400, -300, 150]\n  min_tool_height_mm: 20\n"
    file.write_text(NOBODY + by_hand)
    space = {"tool_offset_mm": [0, 0, 180], "min_tool_height_mm": 20}
    settings.write(form(workspace=space, tasks=["another task"]), file, None)
    config = load_config(file)
    assert config.tasks == ("another task",) and config.workspace.min_mm == (-400, -300, 150)
    with pytest.raises(ConfigError, match="above 150 mm"):
        settings.write(form(workspace=space | {"min_tool_height_mm": 30}), file, None)
    settings.write(form(workspace=space | {"min_tool_height_mm": 200}), file, None)
    assert load_config(file).workspace.min_mm[2] == 150


@pytest.mark.parametrize("more", ["", "  min_tool_height_mm: 20\n"])
def test_a_floor_below_the_base_that_was_written_by_hand_is_kept_too(tmp_path, more):
    file = tmp_path / "local.yaml"
    file.write_text(NOBODY + "workspace:\n  min_mm: [-400, -300, -50]\n" + more)
    space = {"tool_offset_mm": [0, 0, 180], "min_tool_height_mm": -150}
    before = file.read_text()
    with pytest.raises(ConfigError, match="above -50 mm"):
        settings.write(form(workspace=space), file, None)
    assert file.read_text() == before
    settings.write(form(workspace=space | {"min_tool_height_mm": -20}), file, None)
    found = load_config(file).workspace
    assert found.min_mm == (-400, -300, -50) and found.min_tool_height_mm == -20


def test_a_height_of_zero_is_a_height(tmp_path):
    file = tmp_path / "local.yaml"
    file.write_text(NOBODY)
    space = {"tool_offset_mm": [0, 0, 180], "min_tool_height_mm": 0}
    settings.write(form(workspace=space), file, None)
    assert load_config(file).workspace.min_tool_height_mm == 0
    assert load_config(file).workspace.enabled


def test_a_table_below_the_fr5_can_be_entered_and_changed(tmp_path):
    file = tmp_path / "local.yaml"
    file.write_text(NOBODY)
    for height in (-50, -80, 10, -20):
        space = {"tool_offset_mm": [0, 0, 180], "min_tool_height_mm": height}
        settings.write(form(workspace=space), file, None)
        found = load_config(file).workspace
        assert max(found.min_mm[2], found.min_tool_height_mm) == height


def test_a_tool_cannot_reach_into_the_arm(tmp_path):
    file = tmp_path / "local.yaml"
    file.write_text(NOBODY)
    space = {"tool_offset_mm": [0, 0, -150], "min_tool_height_mm": 20}
    with pytest.raises(ConfigError, match="cannot be negative"):
        settings.write(form(workspace=space), file, None)


@pytest.mark.parametrize(
    ("tip", "text"),
    [(["0", "0", ""], "all three"), (["", "", "180"], "all three"), (["0", "0", "0"], "be 0"),
     (["0", "0", "0.18"], "MILLIMETRES"), (["30", "0", "0"], "be 0")],
)  # fmt: skip
def test_half_a_tool_is_not_saved(tmp_path, tip, text):
    """An empty field became 0, and only the flange was then kept from the table."""
    file = tmp_path / "local.yaml"
    space = {"tool_offset_mm": tip, "min_tool_height_mm": 15}
    with pytest.raises(ConfigError, match=text):
        settings.write(form(workspace=space), file, None)
    assert not file.exists()


def test_a_section_that_is_there_twice_is_not_thrown_away(tmp_path):
    file = tmp_path / "local.yaml"
    twice = NOBODY + "motion:\n  max_speed_deg_s: 5\nmotion:\n  max_accel_deg_s2: 40\n"
    file.write_text(twice)
    with pytest.raises(ConfigError, match="motion"):
        settings.write(form(), file, None)
    assert file.read_text() == twice


def test_ending_the_page_waits_for_an_episode_that_is_being_saved(tmp_path, monkeypatch):
    """A long one needs a minute. It was accepted already, so it must not be lost."""
    from made_up_person import bench

    b, _ = bench(tmp_path)
    job = Job("rehearsal", b)
    until(lambda: any(e["type"] == "now" for e in job.events))
    ended, writes = [], job._writes
    process, asked = job._process, []

    class Slow:
        """The process of a test that still writes for a while."""

        def join(self, seconds):
            asked.append(seconds)
            if len(asked) == 4:
                writes.value = 0
                ended.append(True)

        is_alive = lambda self: not ended  # noqa: E731
        terminate = kill = lambda self: pytest.fail("the episode is lost")

    writes.value = 1
    monkeypatch.setattr(job, "_process", Slow())
    job.close(wait_s=0.1)
    assert ended
    monkeypatch.setattr(job, "_process", process)
    job.close()
