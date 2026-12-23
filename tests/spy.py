"""Custom drivers for the tests. They are loaded by name from the config, just as a user's would be.

They write what happened to a file, because the control loop runs in another process.
"""

import time

from vla_fr5.interfaces import ButtonSample, DriverError
from vla_fr5.mocks import (
    MockButton,
    MockCamera,
    MockFollower,
    MockFreedrive,
    MockGripper,
    MockLeader,
    MockModel,
)

VERSION = "a made-up robot, version 1"


def _note(log: str, text: str) -> None:
    with open(log, "a") as f:
        f.write(text + "\n")


class SpyLeader(MockLeader):
    """An arm that goes into a protective stop some time after it was connected."""

    def __init__(self, ip=None, stops_after_s=None, **options) -> None:
        super().__init__(ip, **options)
        self.stops_after_s = stops_after_s

    def version(self) -> str:
        return VERSION

    def read(self):
        if self.stops_after_s and self.clock() - self._t0 > self.stops_after_s:
            self.ok = False
        return super().read()


class SpyFreedrive(MockFreedrive):
    """The log path arrives as `ip`, because freedrive drivers get no other option."""

    def connect(self) -> None:
        _note(self.ip, "freedrive_connect")

    def start(self) -> None:
        _note(self.ip, "freedrive_start")

    def end(self) -> None:
        _note(self.ip, "freedrive_end")

    def __init__(self, ip: str, **payload) -> None:
        super().__init__()
        self.ip = ip


class SpyFollower(MockFollower):
    def __init__(
        self, ip=None, log="", fail_after_s=None, crash_after_s=None, read_fails=False
    ) -> None:
        super().__init__()
        self.read_error = DriverError("no status") if read_fails else None
        self.log, self.fail_after_s, self.crash_after_s = log, fail_after_s, crash_after_s

    def version(self) -> str:
        return VERSION

    def connect(self) -> None:
        super().connect()
        _note(self.log, "follower_connect")

    def servo_start(self, period_s: float) -> None:
        super().servo_start(period_s)
        self.began = time.monotonic()
        _note(self.log, "servo_start")

    def servo_send(self, q_deg) -> None:
        super().servo_send(q_deg)
        if len(self.sent) == 1:
            _note(self.log, "servo_send")
        if self.fail_after_s and time.monotonic() - self.began > self.fail_after_s:
            raise DriverError("made-up SDK error")

    def servo_end(self) -> None:
        super().servo_end()
        _note(self.log, "servo_end")

    def stop(self) -> None:
        super().stop()
        _note(self.log, "stop")

    def close(self) -> None:
        _note(self.log, "close")


class SpyButton(MockButton):
    """A pedal that can fail, stop answering, or keep giving its last value for ever, some time
    after it was connected."""

    def __init__(
        self, held_s=(), fail_after_s=None, hang_after_s=None, freeze_after_s=None,
        wrong_clock_after_s=None,
    ) -> None:  # fmt: skip
        super().__init__(held_s)
        self.wrong_clock_after_s = wrong_clock_after_s
        self.fail_after_s, self.hang_after_s = fail_after_s, hang_after_s
        self.freeze_after_s, self.last = freeze_after_s, None

    def read(self):
        age = self.age_s()
        if self.fail_after_s and age > self.fail_after_s:
            raise DriverError("pedal unplugged")
        if self.hang_after_s and age > self.hang_after_s:
            time.sleep(60)
        if not (self.freeze_after_s and self.last and age > self.freeze_after_s):
            self.last = super().read()
        if self.wrong_clock_after_s and age > self.wrong_clock_after_s:
            return ButtonSample(True, time.time())  # and it never answers anything else again
        return self.last


class SpyGripper(MockGripper):
    def __init__(self, log: str) -> None:
        super().__init__(has_sensor=False)
        self.log = log

    def command(self, opening: float) -> None:
        super().command(opening)
        _note(self.log, f"gripper {opening:g}")


class SpyCamera(MockCamera):
    pass


class SpyModel(MockModel):
    pass
