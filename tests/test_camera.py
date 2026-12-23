"""The USB camera driver, with a video file in place of a camera, and the camera threads."""

import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from vla_fr5.camera import Cameras
from vla_fr5.config import load_config
from vla_fr5.drivers import make_cameras
from vla_fr5.interfaces import DriverError
from vla_fr5.mocks import MockCamera

cv2 = pytest.importorskip("cv2")


@pytest.fixture
def video(tmp_path):
    """Ten red pictures that slowly get brighter."""
    path = str(tmp_path / "video.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"MJPG"), 30, (640, 480))
    for i in range(10):
        writer.write(np.full((480, 640, 3), (0, 0, 150 + 10 * i), np.uint8))
    writer.release()
    return path


def usb(video, **settings):
    values = {"driver": "usb", "options": f"{{device: {video}}}", **settings}
    changes = [f"cameras.wrist.{name}={value}" for name, value in values.items()]
    return make_cameras(load_config(overrides=changes))["wrist"]


def test_pictures_are_rgb_with_rising_numbers_and_times(video):
    camera = usb(video)
    before = time.monotonic()
    camera.connect()
    first, second = camera.read(), camera.read()
    camera.close()
    assert first.image.shape == (480, 640, 3) and first.image.dtype == np.uint8
    red, green, blue = first.image.mean(axis=(0, 1))
    assert red > 140 and green < 20 and blue < 20
    assert second.image[..., 0].mean() > first.image[..., 0].mean() + 5
    assert second.index == first.index + 1
    assert before < first.t <= second.t < time.monotonic()


def test_wrong_size_is_refused_instead_of_stretched(video):
    with pytest.raises(DriverError, match="gives 640x480, but the settings ask for 320x240"):
        usb(video, width=320, height=240).connect()


def test_a_camera_that_this_user_may_not_open_is_explained(video):
    Path(video).chmod(0)
    with pytest.raises(DriverError, match="usermod -aG video"):
        usb(video).connect()


def test_missing_and_unplugged_cameras_are_explained(video):
    with pytest.raises(DriverError, match="cannot be opened"):
        usb("/nowhere/camera").connect()
    camera = usb(video)
    camera.connect()
    with pytest.raises(DriverError, match="gave no picture"):
        for _ in range(20):
            camera.read()
    camera.close()
    with pytest.raises(DriverError, match="gave no picture"):
        camera.read()


class Broken(MockCamera):
    def __init__(self, pictures=0, connects=True, hangs=False) -> None:
        super().__init__(64, 48, 100)
        self.left, self.connects, self.hangs, self.closed = pictures, connects, hangs, False
        self.end = threading.Event()

    def connect(self):
        super().connect()
        if not self.connects:
            raise DriverError("no such camera")

    def read(self):
        if self.hangs:
            self.end.wait()
        if not self.left:
            raise DriverError("unplugged")
        self.left -= 1
        return super().read()

    def close(self):
        self.closed = True


def test_newest_picture_of_every_camera_never_waits():
    with Cameras({"a": MockCamera(64, 48, 100), "b": MockCamera(64, 48, 50)}) as cameras:
        first = cameras.newest()
        time.sleep(0.5)
        began = time.monotonic()
        second = cameras.newest()
        assert time.monotonic() - began < 0.005
        assert second["a"].index - first["a"].index > 1.5 * (second["b"].index - first["b"].index)
        assert all(began - picture.t < 0.1 for picture in second.values())
        assert cameras.problem() is None
    assert first.keys() == second.keys() == {"a", "b"}


def test_the_first_camera_sets_the_pace():
    with Cameras({"a": MockCamera(64, 48, 50), "b": MockCamera(64, 48, 100)}) as cameras:
        cameras.wait(1)
        began, ages = time.monotonic(), []
        for _ in range(25):
            cameras.wait(1)
            ages.append(time.monotonic() - cameras.newest()["a"].t)
        assert 0.4 < time.monotonic() - began < 0.75
        assert np.median(ages) < 0.005


class Repeating(MockCamera):
    """Delivers every picture `times` times, each with a new number and time."""

    times = 2

    def read(self):
        picture = super().read()
        self.calls = getattr(self, "calls", 0) + 1
        return replace(picture, image=np.full((48, 64, 3), self.calls // self.times, np.uint8))


def test_a_camera_that_repeats_its_pictures_counts_as_slow_or_silent():
    twice, frozen = Repeating(64, 48, 100), Repeating(64, 48, 100)
    frozen.times = 10_000
    with Cameras({"good": MockCamera(64, 48, 100), "twice": twice, "frozen": frozen}) as cameras:
        first = cameras.newest()
        time.sleep(0.5)
        last, now = cameras.newest(), time.monotonic()
        assert last["frozen"] == first["frozen"] and now - last["frozen"].t > 0.45
        good, half = (last[n].index - first[n].index for n in ("good", "twice"))
        assert 0.35 < half / good < 0.65


@pytest.mark.parametrize("clock", [time.time, lambda: float("nan")])
@pytest.mark.parametrize("good", [0, 5])
def test_a_camera_with_the_wrong_clock_is_refused(clock, good):
    """Its pictures would look new for ever, also after it froze."""

    class Wrong(MockCamera):
        count = 0

        def read(self):
            self.count += 1
            picture = super().read()
            return replace(picture, t=clock()) if self.count > good else picture

    cameras = Cameras({"wrist": Wrong(64, 48, 100)})
    with pytest.raises(DriverError, match=r"wrist.*time\.monotonic"), cameras:
        end = time.monotonic() + 3
        while cameras.problem() is None and time.monotonic() < end:
            time.sleep(0.01)
        raise DriverError(cameras.problem() or "nothing was noticed")


def test_a_camera_that_fails_later_is_named():
    camera = Broken(pictures=3)
    with Cameras({"good": MockCamera(64, 48, 100), "wrist": camera}) as cameras:
        time.sleep(0.3)
        assert cameras.problem() == "camera wrist: unplugged"
    assert camera.closed


def test_a_camera_is_released_by_the_thread_that_reads_it():
    """The library behind it can crash if another thread takes it away during a read."""
    calls = []

    class Slow(MockCamera):
        def read(self):
            calls.append("read")
            if len(calls) > 3:
                time.sleep(2.6)  # longer than the end of the program waits for it
            picture = super().read()
            calls.append("done")
            return picture

        def close(self):
            calls.append(threading.current_thread().name)

    with Cameras({"wrist": Slow(64, 48)}):
        time.sleep(0.5)
    assert calls[-1] == "read"  # still at work, and nobody has closed it
    time.sleep(1.0)
    assert calls[-2:] == ["done", "camera wrist"] and calls.count("camera wrist") == 1


def test_a_camera_that_cannot_connect_is_named_and_the_others_are_closed():
    good = Broken(pictures=9)
    with (
        pytest.raises(DriverError, match="wrist: no such camera"),
        Cameras({"good": good, "wrist": Broken(connects=False)}),
    ):
        pass
    assert good.closed


def test_a_camera_without_any_picture_is_named(monkeypatch):
    monkeypatch.setattr("vla_fr5.camera.FIRST_PICTURE_S", 0.2)
    camera = Broken(hangs=True)
    threading.Timer(0.5, camera.end.set).start()
    with (
        pytest.raises(DriverError, match="no picture from: wrist"),
        Cameras({"good": MockCamera(64, 48, 100), "wrist": camera}),
    ):
        pass


def test_a_damaged_picture_is_only_left_out(video, monkeypatch):
    """Cheap cameras send one now and then. It must not end a recording."""
    camera = usb(video)
    camera.connect()
    real, damaged = camera._capture, {2, 3}

    class Capture:
        number = 0

        def grab(self):
            self.number += 1
            return real.grab()

        def retrieve(self):
            return (False, None) if self.number in damaged else real.retrieve()

    camera._capture = Capture()
    first, second = camera.read(), camera.read()
    assert second.index == first.index + 1
    assert second.image[..., 0].mean() > first.image[..., 0].mean() + 20  # two were left out
    monkeypatch.setattr("vla_fr5.camera.ONLY_DAMAGED_S", 0.01)
    camera._capture.retrieve = lambda: (False, None)
    camera._capture.grab = lambda: True
    with pytest.raises(DriverError, match="only damaged pictures"):
        camera.read()


def test_linux_gets_more_than_one_buffer(video):
    """With one, it would have nowhere to put the next picture."""
    assert usb(video)._buffers >= 2
