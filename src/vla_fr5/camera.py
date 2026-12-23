"""USB cameras through OpenCV, and the threads that keep the newest picture of every camera."""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .interfaces import Camera, DriverError, Frame
from .worker import Worker

FIRST_PICTURE_S = 5.0
ONLY_DAMAGED_S = 1.0


class UsbCamera(Camera):
    """Any camera that the operating system shows as a webcam.

    `device` is a number, or better a path such as /dev/v4l/by-id/usb-...-video-index0. Numbers can
    swap between two cameras after a restart, and the paths cannot.

    A picture gets the time at which it arrived. It was taken a little earlier.
    """

    def __init__(
        self, width: int, height: int, fps: int, device: int | str = 0, fourcc: str = "MJPG",
        buffers: int = 2,
    ) -> None:  # fmt: skip
        """`buffers`: with only one, Linux has nowhere to put a picture that arrives while the last
        one is unpacked. A camera could then give only half of its pictures. The reader never
        pauses, so a second one makes the pictures no older. `vla-fr5 check` measures the rate."""
        self._size, self._fps = (width, height), fps
        self._device, self._fourcc = device, fourcc
        self._capture: Any = None
        self._buffers = buffers
        self._index = 0

    def connect(self) -> None:
        import cv2

        # A path elsewhere is a video file, which is useful for tests.
        real = isinstance(self._device, int) or self._device.startswith("/dev/")
        v4l2 = real and sys.platform == "linux"
        capture = cv2.VideoCapture(self._device, cv2.CAP_V4L2 if v4l2 else cv2.CAP_ANY)
        self._capture = capture
        if not capture.isOpened():
            if (file := Path(str(self._device))).exists() and not os.access(file, os.R_OK):
                raise DriverError(
                    f"this user may not open camera {self._device}. On Linux, give `sudo usermod "
                    "-aG video $USER` once, then log out and in again."
                )
            raise DriverError(
                f"camera {self._device} cannot be opened. On Linux, `ls /dev/v4l/by-id` lists the "
                "cameras. Close other programs that use it."
            )
        # The format comes first. Many cameras reach 30 fps only as MJPG.
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*self._fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._size[0])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._size[1])
        capture.set(cv2.CAP_PROP_FPS, self._fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, self._buffers)  # no long queue of old pictures
        height, width = self.read().image.shape[:2]
        if (width, height) != self._size:
            raise DriverError(
                f"camera {self._device} gives {width}x{height}, but the settings ask for "
                f"{self._size[0]}x{self._size[1]}"
            )

    def read(self) -> Frame:
        import cv2

        began = time.monotonic()
        while time.monotonic() - began < ONLY_DAMAGED_S:
            if self._capture is None or not self._capture.grab():
                raise DriverError(f"camera {self._device} gave no picture. Is it unplugged?")
            arrived = time.monotonic()
            good, image = self._capture.retrieve()
            if good:
                self._index += 1
                return Frame(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), arrived, self._index)
            # Cheap cameras damage a picture now and then. It counts as one that was left out.
        raise DriverError(f"camera {self._device} gives only damaged pictures. Try another cable")

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


def read_picture(camera: Camera) -> Frame:
    """The next picture. It does not trust the time from the driver: one in the future would make a
    frozen camera look new for ever. That happens to a driver that uses `time.time()`."""
    picture = camera.read()
    if not picture.t <= time.monotonic():
        raise DriverError(
            "the driver of this camera gives a time that is no number or lies in the future. It "
            "has to come from time.monotonic()"
        )
    return picture


class Cameras:
    """Reads every camera in its own thread. Use as a context manager.

    The first camera sets the pace of the recording. If a separate clock did, camera and clock would
    drift past each other, and many steps would repeat an old picture or miss one.
    """

    def __init__(self, cameras: dict[str, Camera]) -> None:
        self._cameras = cameras
        self._newest: dict[str, Frame] = {}
        self._first = next(iter(cameras))
        self._arrived = threading.Event()
        self._workers: list[Worker] = []

    def __enter__(self) -> Cameras:
        with ExitStack() as stack:
            read: set[str] = set()

            def close(name: str) -> None:
                if name not in read:  # otherwise its thread does it, once it has finished reading
                    self._cameras[name].close()

            for name, camera in self._cameras.items():
                stack.callback(close, name)
                try:
                    camera.connect()
                except DriverError as e:
                    raise DriverError(f"{name}: {e}") from e
            for name, camera in self._cameras.items():
                worker = Worker(
                    f"camera {name}", 0.0, lambda n=name, c=camera: self._read(n, c), camera.close
                )
                read.add(name)
                self._workers.append(worker)
                worker.start()
                stack.callback(worker.stop)
            deadline = time.monotonic() + FIRST_PICTURE_S
            while len(self._newest) < len(self._cameras):
                if problem := self.problem():
                    raise DriverError(problem)
                if time.monotonic() > deadline:
                    silent = ", ".join(set(self._cameras) - set(self._newest))
                    raise DriverError(f"no picture from: {silent}")
                time.sleep(0.01)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stack.__exit__(*exc)

    def _read(self, name: str, camera: Camera) -> None:
        picture = read_picture(camera)
        before = self._newest.get(name)
        # The sensor of a live camera is never without noise. A camera that repeats a picture to the
        # last bit is frozen, so it counts as silent.
        if before and np.array_equal(before.image, picture.image):
            return
        number = before.index + 1 if before else 1
        self._newest[name] = replace(picture, index=number)
        if name == self._first:
            self._arrived.set()

    def wait(self, timeout_s: float) -> None:
        """Until the first camera has a new picture."""
        self._arrived.wait(timeout_s)
        self._arrived.clear()

    def newest(self) -> dict[str, Frame]:
        """The last picture of every camera, numbered without repetitions. Never waits."""
        newest = self._newest.copy()
        return {name: newest[name] for name in self._cameras if name in newest}

    def problem(self) -> str | None:
        for worker in self._workers:
            if worker.error:
                return f"{worker.name}: {worker.error}"
        return None
