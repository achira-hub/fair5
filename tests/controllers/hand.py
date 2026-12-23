"""Moves the *simulated* UR3 the way a hand would, by running a motion program on its controller.

Usage: python hand.py IP SECONDS SIZE_DEG
"""

import os
import sys
import time

import numpy as np
from rtde_control import RTDEControlInterface

START_DEG = np.array([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])


def hand_deg(t: float, size_deg: float) -> np.ndarray:
    """Slow swings of different length on every joint, with a hand's 9 Hz tremor."""
    swing = np.sin(2 * np.pi * t / np.array([7.0, 9.0, 8.0, 6.0, 5.0, 4.0]))
    tremor = 0.03 * np.sin(2 * np.pi * 9 * t + np.arange(6))
    return START_DEG + min(t, 1.0) * (size_deg * swing + tremor)


if __name__ == "__main__":
    if os.environ.get("VLA_FR5_SEALED_NETWORK") != "1" or not os.path.exists("/.dockerenv"):
        sys.exit("This moves a robot. It is only for the simulated one, see sim/controllers.sh")
    ip, seconds, size_deg = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    ur = RTDEControlInterface(ip)
    ur.moveJ(np.radians(START_DEG).tolist(), 1.0, 1.0)
    print("ready", flush=True)
    sys.stdin.readline()
    began = time.monotonic()
    while (t := time.monotonic() - began) < seconds:
        cycle = ur.initPeriod()
        ur.servoJ(np.radians(hand_deg(t, size_deg)).tolist(), 0.0, 0.0, 0.008, 0.1, 300)
        ur.waitPeriod(cycle)
    ur.servoStop()
    ur.stopScript()
