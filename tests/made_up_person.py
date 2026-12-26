"""A made-up person who does what a hardware test asks for, on the practice panel."""

import re
import threading
import time

import numpy as np

from vla_fr5.bench.history import History
from vla_fr5.bench.setup import Bench
from vla_fr5.bench.talk import Talk
from vla_fr5.config import load_config
from vla_fr5.practice import new_panel, with_practice


class Person(Talk):
    """`rules`: a regular expression for the title of an instruction, and what to do then. That is
    a button, or a function that gets this person, or both in a tuple."""

    def __init__(self, panel, rules, longest_s=60) -> None:
        super().__init__()
        self.panel, self.rules = panel, rules
        self.titles, self.texts, self.said, self.seen, self.shown = [], [], [], {}, []
        self.real = False
        self.checks, self.buttons = (), {}
        self._keys, self._end = [], time.monotonic() + longest_s
        self._stop = False

    def say(self, text):
        self.said.append(text)

    def now(self, title, text="", buttons=None, checks=()):
        self.titles.append(title)
        self.texts.append(text)
        # Nobody has a pendant in practice. Say what to do on the page, or that it is not for now.
        if not self.real and re.search("pendant|freedrive|drag button", f"{title} {text}"):
            assert "real robots" in text, (title, text)
        self.checks, self.buttons = checks, buttons or {}
        for pattern, action in self.rules:
            if re.search(pattern, title):
                for part in action if isinstance(action, tuple) else (action,):
                    if callable(part):
                        threading.Thread(target=part, args=(self,), daemon=True).start()
                    else:
                        assert part in self.buttons, (title, part, self.buttons)
                        # `choose` first empties the presses, then asks. So press a little later.
                        self._keys.append((time.monotonic() + 0.05, part))
                return
        assert not self.buttons, f"nobody knows what to do with: {title} {self.buttons}"

    def pressed(self):
        if time.monotonic() > self._end:
            raise AssertionError(f"too slow: {self.titles[-3:]} {self.results} {self.said[-5:]}")
        now = time.monotonic()
        due = [key for at, key in self._keys if at <= now and key in self.buttons]
        self._keys = [(at, key) for at, key in self._keys if at > now]
        return due[-1] if due else None

    def live(self, **values):
        self.seen = values

    def pictures(self, pictures):
        self.shown = list(pictures)

    def stop(self):
        self._stop = True

    def stopped(self):
        # A test that only watches never asks for a button. It must not wait for ever.
        if time.monotonic() > self._end + 5:
            raise AssertionError(f"too slow: {self.titles[-3:]} {self.results}")
        return self._stop

    def _add(self, result):
        pass

    def status(self, name):
        return next(r["status"] for r in self.results if r["name"] == name)

    def text(self, name):
        return next(r["text"] for r in self.results if r["name"] == name)

    # --- things to do

    def turn(self, arm, target_deg, seconds=0.6):
        start, target = self.panel.arm(arm), np.array(target_deg, float)
        for share in np.linspace(0, 1, round(seconds * 60) + 1):
            self.panel.set_arm(arm, start + share * (target - start))
            time.sleep(1 / 60)


def put(**values):
    """Set values on the panel, a moment after the instruction."""

    def act(person):
        time.sleep(0.3)
        for name, value in values.items():
            person.panel[name] = value

    return act


def hold(person, *_):
    time.sleep(0.3)
    person.panel["pedal"] = 1


def bench(tmp_path, *overrides, **params):
    panel = new_panel(tmp_path)
    config = with_practice(load_config(None, overrides), panel.path)
    return Bench(
        config, params, True, tmp_path / "calibration.yaml", tmp_path / "cameras",
        tmp_path / "datasets", tmp_path / "results", History(tmp_path / "history"), panel.path,
    ), panel  # fmt: skip
