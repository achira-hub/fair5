"""A network relay between a driver and a robot controller, with ways to break the connection.

It runs in its own process, because `ur_rtde` stops all Python threads while it connects.
"""

from __future__ import annotations

import multiprocessing as mp
import socket
import threading
import time

_ctx = mp.get_context("fork")

AT = 22  # inside the angle of J1, which takes bytes 16 to 23 of a status packet


class Relay:
    """Listens on `here` and passes everything on to `there`, port by port."""

    def __init__(self, here: str, there: str, ports: tuple[int, ...]) -> None:
        self._stalled = {port: _ctx.RawValue("b", 0) for port in ports}
        self._damage = _ctx.RawValue("b", 0)
        self.damaged = _ctx.RawValue("i", 0)
        self._there = there
        listeners = {port: socket.create_server((here, port)) for port in ports}
        self._process = _ctx.Process(target=self._serve, args=(listeners,), daemon=True)
        self._process.start()
        for listener in listeners.values():
            listener.close()  # the other process has its own copy

    def stall(self, *ports: int, on: bool = True) -> None:
        """Hold data back but keep the connection open, as when a cable is pulled out."""
        for port in ports or self._stalled:
            self._stalled[port].value = on

    def damage(self) -> None:
        """Change one byte of J1 in every third packet from the robot."""
        self._damage.value = 1

    def cut(self) -> None:
        """Close everything and refuse new connections, as when the robot is switched off."""
        self._process.kill()
        self._process.join()

    def __enter__(self) -> Relay:
        return self

    def __exit__(self, *_: object) -> None:
        self.cut()

    def _serve(self, listeners: dict[int, socket.socket]) -> None:
        for port, listener in listeners.items():
            threading.Thread(target=self._accept, args=(listener, port), daemon=True).start()
        threading.Event().wait()

    def _accept(self, listener: socket.socket, port: int) -> None:
        while True:
            near, _ = listener.accept()
            far = socket.create_connection((self._there, port), 2)
            far.settimeout(None)
            for s in (near, far):
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for ends in ((near, far, False), (far, near, True)):
                threading.Thread(target=self._pump, args=(*ends, port), daemon=True).start()

    def _pump(self, source: socket.socket, sink: socket.socket, reply: bool, port: int) -> None:
        packets = 0
        try:
            while data := source.recv(65536):
                while self._stalled[port].value:
                    time.sleep(0.001)
                packets += 1
                if reply and self._damage.value and packets % 3 == 0 and len(data) > 300:
                    data = data[:AT] + bytes([data[AT] ^ 0xFF]) + data[AT + 1 :]
                    self.damaged.value += 1
                sink.sendall(data)
        except OSError:
            pass
        for s in (source, sink):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
