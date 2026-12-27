"""A made-up FR5 on this computer: the command port and the status port, with the packet layout of
FAIRINO's SDK. So the real driver and the real SDK can be tested without a robot."""

from __future__ import annotations

import ctypes
import importlib
import socket
import sys
import threading
import time
from pathlib import Path
from socketserver import ThreadingMixIn
from xmlrpc.server import SimpleXMLRPCRequestHandler, SimpleXMLRPCServer

import numpy as np

from vla_fr5.kinematics import flange_pose

SDK = Path(__file__).parents[1] / "third_party/fairino_sdk_3.8.3/linux"
LIMITS = [-175, 175, -265, 85, -160, 160, -265, 85, -175, 175, -175, 175]


class _Handler(SimpleXMLRPCRequestHandler):
    protocol_version = "HTTP/1.1"  # keeps the connection open, as the FR5 does
    rpc_paths = ()

    def send_response(self, *args) -> None:
        robot = self.server.instance
        if robot.calls[-1] in robot.lose_the_answer_to:
            robot.lose_the_answer_to.remove(robot.calls[-1])
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            raise ConnectionAbortedError("the answer was lost")
        super().send_response(*args)


class _Server(ThreadingMixIn, SimpleXMLRPCServer):
    daemon_threads = True

    def handle_error(self, *_) -> None:
        """Lost answers are lost on purpose."""


class FakeFr5:
    """`fields` replaces values in the status packets. `calls` is what it was told to do."""

    def __init__(self, firmware: str = "V3.8.3") -> None:
        if str(SDK) not in sys.path:
            sys.path.insert(0, str(SDK))
        self._layout = importlib.import_module("fairino.Robot").RobotStatePkg
        self.firmware = firmware
        self.generation = "V6.0"
        self.fields: dict[str, object] = {}
        self.repeat = False
        """Send the same packet again and again, as a controller that hangs might do."""
        self.answers: dict[str, object] = {}
        """Other answers than "everything is fine", by the name of the call."""
        self.lose_the_answer_to: list[str] = []
        """Names of calls that are carried out, but whose connection then breaks, once each."""
        self.calls: list[str] = []
        self._count, self._last = 0, b""
        self._rpc = _Server(("127.0.0.1", 0), _Handler, logRequests=False, allow_none=True)
        self._rpc.register_instance(self)
        self._status = socket.create_server(("127.0.0.1", 0))
        self.command_port = self._rpc.server_address[1]
        self.status_port = self._status.getsockname()[1]
        for job in (lambda: self._rpc.serve_forever(0.02), self._serve_status):
            threading.Thread(target=job, daemon=True).start()

    def close(self) -> None:
        self._rpc.shutdown()
        self._rpc.server_close()
        self._status.close()

    def _dispatch(self, name: str, args: tuple) -> object:
        self.calls.append(name)
        known = {
            "GetControllerIP": [0, "127.0.0.1"],
            "GetSoftwareVersion": [0, "FR5", self.firmware, "QX"],
            "GetJointSoftLimitDeg": [0, *LIMITS],
            "GetTargetPayload": [0, 0.5],
        }
        if name == "GetForwardKin":
            place = flange_pose(np.array(args[0], float), self.generation)[:3, 3]
            known[name] = [0, *(float(x) for x in place), 0.0, 0.0, 0.0]
        answer = self.answers.get(name, known.get(name, 0))
        if isinstance(answer, Exception):
            raise answer
        return answer

    def packet(self) -> bytes:
        if self.repeat and self._last:
            return self._last
        p = self._layout()
        self._count = (self._count + 1) % 256
        p.frame_head, p.data_len = 0x5A5A, ctypes.sizeof(p) - 7
        p.program_state = p.robot_state = p.rbtEnableState = 1
        for i, q in enumerate((0, -90, 90, -90, -90, 0)):
            p.jt_cur_pos[i] = q
        for name, value in self.fields.items():
            if isinstance(value, list):
                for i, x in enumerate(value):
                    getattr(p, name)[i] = x
            else:
                setattr(p, name, value)
        data = bytearray(bytes(p)[:-2])
        data[2] = self._count
        self._last = bytes(data) + (sum(data) & 0xFFFF).to_bytes(2, "little")
        return self._last

    def _serve_status(self) -> None:
        while True:
            try:
                client, _ = self._status.accept()
            except OSError:
                return
            threading.Thread(target=self._send_to, args=(client,), daemon=True).start()

    def _send_to(self, client: socket.socket) -> None:
        try:
            while True:
                client.sendall(self.packet())
                time.sleep(0.008)
        except OSError:
            client.close()
