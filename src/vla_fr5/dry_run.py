"""Stand-ins that let everything run while the real FR5 and gripper stay still."""

from __future__ import annotations

from dataclasses import replace

from .interfaces import Array, Follower, FollowerSample, Gripper


class DryRunFollower(Follower):
    """Reads the real FR5 but never passes on a motion call.

    From the first servo start, it reports the commanded position as if the FR5 had followed. The
    real robot's faults and data age still come through.
    """

    def __init__(self, real: Follower) -> None:
        self._real = real
        self._virtual: Array | None = None

    def connect(self) -> None:
        self._real.connect()

    def read(self) -> FollowerSample:
        sample = self._real.read()
        if self._virtual is None:
            return sample
        return replace(sample, q_deg=self._virtual.copy(), actual_deg=sample.q_deg)

    def details(self) -> str:
        return self._real.details()

    def version(self) -> str:
        return self._real.version()

    def joint_limits_deg(self) -> tuple[Array, Array] | None:
        return self._real.joint_limits_deg()

    def flange_mm(self, q_deg: Array) -> Array | None:
        return self._real.flange_mm(q_deg)

    def servo_start(self, period_s: float) -> None:
        if self._virtual is None:
            self._virtual = self._real.read().q_deg.copy()

    def servo_send(self, q_deg: Array) -> None:
        self._virtual = q_deg.copy()

    def servo_end(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def close(self) -> None:
        self._real.close()


class DryRunGripper(Gripper):
    """Accepts commands without passing them on, and reports no sensor."""

    def __init__(self, real: Gripper) -> None:
        self._real = real
        self.can_read_while_moving = real.can_read_while_moving

    def connect(self) -> None:
        self._real.connect()

    def details(self) -> str:
        return self._real.details()

    def measured(self) -> float | None:
        """What the sensor of the real gripper says."""
        return self._real.opening()

    def command(self, opening: float) -> None:
        pass

    def opening(self) -> float | None:
        return None

    def close(self) -> None:
        self._real.close()
