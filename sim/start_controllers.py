"""Wait for both simulated controllers, and switch the UR3 on at its simulated pendant.

After power-on, a CB3 sends no data until somebody confirms the safety configuration on the pendant.
There is no command for that, so this clicks through the pendant's screens. Simulation only.
"""

import os
import socket
import sys
import time

from vncdotool import api

UR3, FR5 = "192.168.58.10", "192.168.58.2"
TO_INITIALIZATION_SCREEN, SETUP_ROBOT, CONFIRM_SAFETY = (350, 353), (650, 346), (400, 506)


def wait_for(what: str, ready, timeout_s: float = 180) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if ready():
                print(f"{what}: ready", flush=True)
                return
        except OSError:
            pass
        time.sleep(1)
    sys.exit(f"{what}: not ready after {timeout_s:.0f} s")


def dashboard(command: str) -> str:
    with socket.create_connection((UR3, 29999), 3) as s:
        s.settimeout(5)
        s.recv(999)
        s.sendall(f"{command}\n".encode())
        return s.recv(999).decode().strip()


def sends_data() -> bool:
    """Until the safety configuration is confirmed, the controller greets clients with a notice."""
    with socket.create_connection((UR3, 30004), 3) as s:
        s.settimeout(5)
        s.sendall(b"\x00\x05V\x00\x02")  # ask for protocol version 2
        return s.recv(999)[2:3] == b"V"  # the notice, type "M", would come first


def fr5_answers() -> bool:
    with socket.create_connection((FR5, 20004), 3) as s:
        s.settimeout(1)
        return len(s.recv(999)) > 0


def mode(name: str):
    return lambda: name in dashboard("robotmode")


def main() -> None:
    wait_for("FR5 controller", fr5_answers)
    wait_for("UR3 dashboard", lambda: "Robotmode" in dashboard("robotmode"))
    wait_for("UR3 data port", lambda: sends_data() is not None)
    if not sends_data():
        time.sleep(5)
        dashboard("power off")  # brings the pendant to the point where it asks
        wait_for("UR3 asks to confirm its safety configuration", mode("CONFIRM_SAFETY"), 30)
        pendant = api.connect(f"{UR3}::5900", timeout=30)
        for x, y in (TO_INITIALIZATION_SCREEN, SETUP_ROBOT, CONFIRM_SAFETY):
            time.sleep(3)
            pendant.mouseMove(x, y)
            pendant.mousePress(1)
        wait_for("UR3 safety confirmation", sends_data, 20)
    dashboard("brake release")
    wait_for("UR3 brakes released", mode("RUNNING"))
    sys.stdout.flush()
    os._exit(0)  # the pendant connection leaves a thread behind


if __name__ == "__main__":
    main()
