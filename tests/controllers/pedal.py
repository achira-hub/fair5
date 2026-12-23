"""Stand-ins for the parts that nobody simulates.

They need names of their own, because the program rightly refuses to move or record an FR5 with a
mock.
"""

import numpy as np

from vla_fr5.mocks import MockButton, MockCamera, MockGripper, MockModel


class TimedPedal(MockButton):
    pass


class SomeCamera(MockCamera):
    pass


class SomeGripper(MockGripper):
    pass


class Student(MockModel):
    """A perfect student of one recorded movement: 20 degrees of J1, with the other joints along.

    Like a real one, it looks at the measured pose, answers late, and starts each new prediction
    where the FR5 is by then.
    """

    START = np.array([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
    WAY = np.array([1.0, 0.5, -0.5, 0.5, 0.3, 1.0])
    DISTANCE_DEG, SPEED_DEG_S = 20.0, 8.0
    LEAD_S = 0.06  # how far the FR5 was behind its commands in the recording
    LATE_STEPS, PLAN_EVERY = 4, 20

    @classmethod
    def recorded(cls, t):
        """J1 in degrees after `t` seconds. It speeds up and slows down within half a second."""
        fine = np.arange(0, 10, 0.001)
        end = cls.DISTANCE_DEG / cls.SPEED_DEG_S + 0.5
        speed = cls.SPEED_DEG_S * np.clip(np.minimum(fine, end - fine) / 0.5, 0, 1)
        return np.interp(t, fine, np.cumsum(speed) * 0.001)

    def start(self, task: str) -> None:
        super().start(task)
        self._given, self._plan, self._next = 0, None, None

    def step(self, seen, t, behind=0):
        if self._steps % self.PLAN_EVERY == 0:
            came = np.degrees(seen["observation.state"][0]) - self.START[0]
            fine = np.arange(0, self.DISTANCE_DEG / self.SPEED_DEG_S + 0.5, 0.001)
            now = np.interp(came, self.recorded(fine) + 1e-9 * fine, fine) + self.LEAD_S
            way = self.recorded(now + np.arange(50) / self.fps)
            self._next = way, max(0, self._given - behind), self._steps + self.LATE_STEPS
        self._steps += 1
        if self._next and self._steps > self._next[2]:
            self._plan, self._next = self._next[:2], None
        if self._plan is None:
            return None
        way, first = self._plan
        self._given += 1
        far = way[self._given - 1 - first]
        return np.append(np.radians(self.START + far * self.WAY), 0.0 if far > 10 else 1.0)
