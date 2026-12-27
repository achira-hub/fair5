"""A made-up CB3 controller on 127.0.0.1 (RTDE 30004, script 30002, dashboard 29999) for the real
ur_rtde library. It logs everything that the library sends."""

import socket
import struct
import threading
import time

from vla_fr5.interfaces import DriverError
from vla_fr5.mocks import MockFollower

SIZE = {
    "DOUBLE": "d",
    "VECTOR6D": "6d",
    "VECTOR3D": "3d",
    "INT32": "i",
    "UINT32": "I",
    "UINT64": "Q",
    "UINT8": "B",
    "BOOL": "B",
    "VECTOR6INT32": "6i",
    "VECTOR6UINT32": "6I",
}


def out_type(n):
    if n in (
        "timestamp",
        "speed_scaling",
        "payload",
        "target_speed_fraction",
        "actual_momentum",
        "actual_main_voltage",
        "actual_robot_voltage",
        "actual_robot_current",
        "actual_execution_time",
        "standard_analog_input0",
        "standard_analog_input1",
        "standard_analog_output0",
        "standard_analog_output1",
        "tcp_force_scalar",
    ) or n.startswith("output_double"):
        return "DOUBLE"
    if n in ("robot_mode", "safety_mode") or n.startswith("output_int"):
        return "INT32"
    if n in ("robot_status_bits", "safety_status_bits", "runtime_state") or n.startswith(
        "output_bit"
    ):
        return "UINT32"
    if n in ("actual_digital_input_bits", "actual_digital_output_bits"):
        return "UINT64"
    if n in ("joint_mode",):
        return "VECTOR6INT32"
    if n in ("actual_tool_accelerometer", "payload_cog", "elbow_position", "elbow_velocity"):
        return "VECTOR3D"
    return "VECTOR6D"


def in_type(n):
    if n.startswith("input_int"):
        return "INT32"
    if (
        n.startswith("input_double")
        or n == "speed_slider_fraction"
        or n.startswith("standard_analog_output_")
    ):
        return "DOUBLE"
    if n.startswith("input_bit") or n == "speed_slider_mask":
        return "UINT32"
    return "UINT8"


class FakeUr:
    def __init__(self, version=(3, 15, 8, 106339), missing=(), script_runs=True, dashboard=True):
        self.version, self.missing, self.script_runs = version, missing, script_runs
        self.log = []  # (who, what)
        self.silent = False  # stop sending, keep lines open
        self.state = {
            "robot_mode": 7,
            "safety_mode": 1,
            "robot_status_bits": 1,
            "actual_q": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
            "payload": 0.0,
            "runtime_state": 1,
            "output_int_register_0": 0,
        }
        self.cmds = []  # commands to the control script
        self.scripts = 0
        self.last_input = 0.0
        self.t0 = time.monotonic()
        self.clients = []
        self.hold = {}
        for port, who in ((30004, self.rtde), (30002, self.script), (30003, self.script)) + (
            ((29999, self.dash),) if dashboard else ()
        ):
            s = socket.create_server(("127.0.0.1", port))
            threading.Thread(target=self.accept, args=(s, who), daemon=True).start()

    def accept(self, s, who):
        while True:
            c, _ = s.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.clients.append(c)
            threading.Thread(target=self.guard, args=(who, c), daemon=True).start()

    def guard(self, who, c):
        try:
            who(c)
        except OSError:
            pass

    def dash(self, c):
        c.sendall(b"Connected: Universal Robots Dashboard Server\n")
        buf = b""
        while data := c.recv(999):
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.decode()
                self.log.append(("dashboard", line))
                r = {
                    "get robot model": "UR3",
                    "PolyscopeVersion": "3.15.8.106339",
                    "running": "Program running: false",
                    "robotmode": "Robotmode: RUNNING",
                }.get(line, "ok")
                c.sendall((r + "\n").encode())

    def script(self, c):
        text = b""
        c.settimeout(0.3)
        while True:
            try:
                data = c.recv(65536)
            except TimeoutError:
                if text:
                    self.log.append(("script", f"{len(text)} bytes: {text[:40]!r}"))
                    self.scripts += 1
                    text = b""
                    if self.script_runs:
                        self.state["output_int_register_0"] = 1
                        self.state["robot_status_bits"] |= 2
                        self.state["runtime_state"] = 2
                continue
            if not data:
                return
            text += data

    def rtde(self, c):
        me = f"rtde{len(self.clients)}"

        def send(kind, body):
            c.sendall(struct.pack(">HB", 3 + len(body), ord(kind)) + body)

        recipes, buf, started = {}, b"", threading.Event()

        def stream(names):
            types = [out_type(n) for n in names]
            while True:
                if not self.silent and started.is_set():
                    body = b"\x01"
                    for n, t in zip(names, types, strict=False):
                        v = (
                            time.monotonic() - self.t0 + 100
                            if n == "timestamp"
                            else self.state.get(n, 0)
                        )
                        k = SIZE[t]
                        count = int(k[0]) if k[0].isdigit() else 1
                        v = v if isinstance(v, list) else [v] * count
                        body += struct.pack(
                            ">" + k, *[(float(x) if k[-1] == "d" else int(x)) for x in v]
                        )
                    try:
                        send("U", body)
                    except OSError:
                        return
                time.sleep(0.008)

        while data := c.recv(65536):
            buf += data
            while len(buf) >= 3:
                size, kind = struct.unpack(">HB", buf[:3])
                if len(buf) < size:
                    break
                body, buf, kind = buf[3:size], buf[size:], chr(kind)
                if kind == "V":
                    self.log.append((me, "ask protocol version"))
                    send("V", b"\x01")
                elif kind == "v":
                    self.log.append((me, "ask controller version"))
                    send("v", struct.pack(">4I", *self.version))
                elif kind == "O":
                    names = [n for n in body[8:].decode().split(",") if n]
                    self.log.append(
                        (
                            me,
                            f"outputs at {struct.unpack('>d', body[:8])[0]:g} Hz: "
                            + ",".join(names)[:200],
                        )
                    )
                    types = ["NOT_FOUND" if n in self.missing else out_type(n) for n in names]
                    send("O", b"\x01" + ",".join(types).encode())
                    threading.Thread(target=stream, args=(names,), daemon=True).start()
                elif kind == "I":
                    names = [n for n in body.decode().split(",") if n]
                    rid = len(recipes) + 1
                    recipes[rid] = [in_type(n) for n in names], names
                    self.log.append((me, f"INPUTS {rid}: {','.join(names)[:80]}"))
                    send("I", bytes([rid]) + ",".join(recipes[rid][0]).encode())
                elif kind == "S":
                    self.log.append((me, "start"))
                    send("S", b"\x01")
                    started.set()
                elif kind == "P":
                    self.log.append((me, "pause"))
                    send("P", b"\x01")
                elif kind == "U":
                    self.last_input = time.monotonic()
                    types, names = recipes[body[0]]
                    form = ">" + "".join(SIZE[t] for t in types)
                    if struct.calcsize(form) != len(body) - 1:
                        self.log.append(
                            (me, f"BAD {body[0]} {names} {len(body) - 1} {body[1:].hex()}")
                        )
                        continue
                    values = struct.unpack(form, body[1:])
                    if names[0].startswith("input_int"):
                        self.command(values[0], values)
                    else:
                        self.log.append((me, f"input data {names[:2]} {values[:2]}"))
                else:
                    self.log.append((me, f"message {kind!r}"))

    def command(self, cmd, values):
        if cmd not in (0, 99):
            self.cmds.append((round(time.monotonic() - self.t0, 3), cmd, values[1:5]))
        if self.hold.get(cmd):
            return
        if self.state["robot_status_bits"] & 2:
            if cmd == 18:
                self.state["robot_status_bits"] |= 4
            if cmd == 19:
                self.state["robot_status_bits"] &= ~4
            if cmd == 255:
                self.state["robot_status_bits"] &= ~6
                self.state["runtime_state"] = 1
                self.state["output_int_register_0"] = 0
                return
            self.state["output_int_register_0"] = 1 if cmd == 0 else 2


class Remote:
    """The fake in a process of its own: ur_rtde holds Python's lock while it connects."""

    def __init__(self, **kw):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.p, theirs = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(theirs, kw), daemon=True)
        self.proc.start()
        assert self.p.recv() == "ready"

    def do(self, code):
        self.p.send(code)
        return self.p.recv()


def _serve(pipe, kw):
    ur = FakeUr(**kw)
    pipe.send("ready")
    while True:
        try:
            code = pipe.recv()
        except EOFError:
            return
        try:
            pipe.send(eval(code, {"ur": ur}))
        except SyntaxError:
            exec(code, {"ur": ur})
            pipe.send(None)


class NoFollower(MockFollower):
    def connect(self):
        raise DriverError("nobody at home")
