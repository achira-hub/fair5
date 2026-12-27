"""A made-up person at the keyboard."""

import os
import re
import select
import subprocess
import sys
import time


class Operator:
    """Presses each key some time after a text (a regular expression) was shown."""

    def __init__(self, *script) -> None:
        self.script, self.text, self.since = list(script), "", None
        self.deadline = time.monotonic() + 45

    def show(self, text: str) -> None:
        self.text += text

    def key(self) -> str | None:
        assert time.monotonic() < self.deadline, self.text[-3000:]
        if not self.script:
            return None
        wanted, delay, key = self.script[0]
        if self.since is None and (found := re.search(wanted, self.text)):
            self.since, self.text = time.monotonic(), self.text[found.end() :]
        if self.since is None or time.monotonic() - self.since < delay:
            return None
        self.script.pop(0)
        self.since = None
        return key


class Terminal:
    """The real program in a terminal of its own, as when a person starts it."""

    PROGRAM = """if True:
        import fcntl, sys, termios
        from vla_fr5.cli import main
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)  # so that Ctrl+C reaches this program
        sys.exit(main(sys.argv[1:]))"""

    def __init__(self, *arguments: str) -> None:
        import pty

        self._ours, self._theirs = pty.openpty()
        self.program = subprocess.Popen(
            [sys.executable, "-c", self.PROGRAM, *arguments],
            stdin=self._theirs, stdout=self._theirs, stderr=self._theirs, start_new_session=True,
        )  # fmt: skip
        self.text = ""

    def __enter__(self) -> "Terminal":
        return self

    def __exit__(self, *_: object) -> None:
        self.program.kill()
        os.close(self._ours)
        os.close(self._theirs)

    def type(self, keys: str) -> None:
        os.write(self._ours, keys.encode())

    def wait_for(self, wanted: str) -> None:
        deadline = time.monotonic() + 30
        while wanted not in self.text:
            assert time.monotonic() < deadline, self.text
            if select.select([self._ours], [], [], 0.1)[0]:
                self.text += os.read(self._ours, 65536).decode(errors="ignore")
        self.text = self.text.partition(wanted)[2]

    def ends(self, within_s: float = 20) -> int:
        """The exit code. Reads on until then, as a terminal does. The program resets the terminal
        at the end, and that waits until all of its text has been read."""
        deadline = time.monotonic() + within_s
        while (code := self.program.poll()) is None:
            assert time.monotonic() < deadline, f"still running: {self.text[-3000:]}"
            if select.select([self._ours], [], [], 0.05)[0]:
                self.text += os.read(self._ours, 65536).decode(errors="ignore")
        return code

    def waits_for_enter(self) -> bool:
        import termios

        return bool(termios.tcgetattr(self._ours)[3] & termios.ICANON)
