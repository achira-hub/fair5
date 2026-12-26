"""The calibration: three poses, and each one in small stages with a picture. First the UR3 is
brought into the pose, then the FR5, and then the person compares the real arms.

The program only reads. The first two poses give sign and offset of every joint, the third one
checks them. What counts is always that the real arms look the same. Whoever only made the numbers
equal would get "sign +1, offset 0" for every pair of arms, right or wrong. So the third pose shows
no arrows and no numbers for the FR5.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..calibrate import (
    ASKED_MOVE_DEG,
    MIN_MOVE_DEG,
    CalibrationError,
    compare,
    read_still,
    save,
    unusual,
)
from ..interfaces import Array
from ..mapping import JointLimits, JointMapping
from .arms import NAMES, Arms
from .setup import Bench
from .talk import Status, Talk, Verdict

POSE_DEG = (0.0, -90.0, 90.0, -90.0, -90.0, 0.0)
"""Pose 1 in the pictures: upper arm up, forearm level, tool down. Joint 1 stays where it points,
because only the person knows where there is room."""
STEPS_DEG = (
    (30.0, -30.0, -30.0, 30.0, 30.0, 30.0),
    (-30.0, 30.0, -60.0, -30.0, -30.0, -30.0),
)
"""From pose 1 to poses 2 and 3. On the way, no part of either arm comes closer to the table or to
its own base than it is in pose 1."""
CLOSE_DEG = {"ur3": 8.0, "fr5": 3.0}
"""The arm stands like the picture. Rough for the UR3, which is moved by hand: only the FR5 has to
be brought to where the UR3 is."""
STANDS_S, MOVING_DEG = 1.0, 1.0
EYE_DEG, WRONG_DEG = 5.0, 10.0
"""How well two arms can be brought into the same pose by eye, and what is more than that."""
POSES = 3
OTHER_POSE = "Is something in the way? Choose another pose, then press the button."

Pose = tuple[Array, Array]


def calibration(b: Bench, talk: Talk) -> Verdict:
    """Two poses give sign and offset of every joint. A third one checks them."""
    with Arms(b.config) as arms:
        guide = _Guide(b, talk, arms)
        while True:
            guide.done.clear()
            guide.next_pose()
            guide.next_pose()
            ur3, fr5 = (np.array(rows) for rows in zip(*guide.done, strict=True))
            try:
                found = compare(ur3, fr5, bool(b.params.get("exact")))
            except CalibrationError as e:
                talk.choose("This does not fit yet", str(e), {"again": "Start again"})
                continue
            table = vars(found)
            talk.live(calibration=table)
            answer = talk.choose(
                "Do these values look right?",
                "Sign +1 and offset 0 are normal for most joints. Look twice at any other value.",
                {
                    "save": "Yes. Check them with a third pose",
                    "again": "Start again",
                    "drop": "Stop, and save nothing",
                },
            )
            if answer == "drop":
                talk.result("Calibration", "skip", "not saved")
                return talk.verdict(calibration=table)
            if answer == "save" and (odd := unusual(found)):
                sure = talk.choose(
                    "Look at these joints once more", f"{odd} Turn each of them on both arms, and "
                    "watch from behind each base.",
                    {"sure": "I have checked them. Go on", "again": "Start again"},
                )  # fmt: skip
                answer = "save" if sure == "sure" else "again"
            if answer == "save":
                break

        # Not saved yet: a wrong one would replace the one that worked until now.
        mapping = JointMapping(np.array(found.sign, float), np.array(found.offset_deg, float))
        ur3_deg, fr5_deg = guide.next_pose()
        error = mapping.to_follower_deg(np.radians(ur3_deg)) - fr5_deg
        for i, deg in enumerate(error):
            status: Status = "ok" if abs(deg) <= EYE_DEG else "warn"
            text = f"{deg:+.1f} deg apart"
            if abs(deg) > WRONG_DEG:
                status, text = "fail", f"{text}. Its sign or offset is wrong. Calibrate again"
            talk.result(f"J{i + 1}", status, text)
    if (abs(error) > WRONG_DEG).any():
        talk.result("Calibration", "fail", "not saved. The one from before is still in its file")
    else:
        b.calibration.parent.mkdir(parents=True, exist_ok=True)
        save(found, b.calibration)
        far = float(found.leftover_deg.max())
        talk.result("Calibration", "ok", f"saved. The first two poses agreed within {far:.1f} deg")
    return talk.verdict(calibration=table, error_deg=error)


class _Guide:
    """Leads through one pose after the other, one arm at a time."""

    def __init__(self, b: Bench, talk: Talk, arms: Arms) -> None:
        self.b, self.talk, self.arms = b, talk, arms
        self.limits = JointLimits.from_config(b.config.limits)
        self.done: list[Pose] = []

    @property
    def number(self) -> int:
        return len(self.done) + 1

    @property
    def check(self) -> bool:
        """The last pose checks the others, so nothing may help to make it fit."""
        return self.number == POSES

    def next_pose(self) -> Pose:
        note = ""
        while True:
            goal = self._goal(self.arms.q_deg("ur3"))
            self._bring("ur3", goal, note)
            if note := self._too_near(self.arms.q_deg("ur3"), 0):
                continue
            self._bring("fr5", None, "")
            pose = self._compare()
            if not (note := self._too_near(pose[0], 0) or self._too_near(pose[1], 1)):
                self.done.append(pose)
                return pose

    def _goal(self, ur3: Array) -> Array:
        """Where the picture shows the UR3. It fits on the FR5 too."""
        if not self.done:
            goal = np.array(POSE_DEG)
            # Joint 1 stays, but with room for the other poses. After a full turn it goes back.
            room = abs(STEPS_DEG[0][0]) + 5
            low, high = self.limits.low[0] + room, self.limits.high[0] - room
            goal[0] = np.clip((ur3[0] + 180) % 360 - 180, low, high)
            return goal
        first = self.done[0][0]
        goal = first.copy()
        for j, step in enumerate(STEPS_DEG[self.number - 2]):
            # Somebody who chose another pose 1 may stand near a limit. Then turn the other way.
            for x in (step, -step, *(k * ASKED_MOVE_DEG for k in (1, -1, 2, -2))):
                at = first[j] + x
                free = min(abs(at - pose[0][j]) for pose in self.done) >= ASKED_MOVE_DEG * 0.8
                if self.limits.low[j] <= at <= self.limits.high[j] and free:
                    goal[j] = at
                    break
        return goal

    def _fr5_goal(self, ur3: Array) -> Array:
        """The same pose, in the angles of the FR5: as far from the pose before as the UR3 is."""
        if not self.done:
            return ur3
        return self.done[-1][1] + ur3 - self.done[-1][0]

    def _too_near(self, q: Array, arm: int) -> str:
        """Pose 2 and 3 must differ from those before. Only then a wrong sign shows."""
        if not self.done:
            return ""
        near = np.min([abs(q - pose[arm]) for pose in self.done], axis=0)
        if not (same := np.flatnonzero(near < MIN_MOVE_DEG)).size:
            return ""
        return (
            f"{('UR3', 'FR5')[arm]} {', '.join(f'J{i + 1}' for i in same)}: still almost as in an "
            f"earlier pose. Turn by at least {MIN_MOVE_DEG:g} degrees more. "
        )

    # --- one stage each

    def _bring(self, arm: str, goal: Array | None, note: str) -> None:
        """The person moves this arm. Goes on by itself, because nobody has a hand free then."""
        by_eye = self.check and arm == "fr5"
        began: tuple[float, Array] | None = None
        moved = False
        """An arm that stands there already must not make the picture flash by unseen."""

        def look() -> bool | None:
            nonlocal began, moved
            now = self.arms.read()
            q = now[arm]["q_deg"]
            to = goal
            if to is None and now["ur3"]["q_deg"] is not None:
                ur3 = now["ur3"]["q_deg"]
                to = ur3 if by_eye else self._fr5_goal(ur3)
            if q is None or to is None:
                self._show(now, arm, {})
                began = None
                return None
            turn = to - q
            far = np.flatnonzero(np.abs(turn) > CLOSE_DEG[arm])
            help_ = {} if by_eye else {
                "turn": turn, "close": CLOSE_DEG[arm], "joint": int(far[0]) if far.size else None,
            }  # fmt: skip
            self._show(now, arm, {"goal": to, **help_})
            moved |= bool(far.size)
            if by_eye or far.size or not moved or now[arm]["problem"]:
                began = None
                return None
            if began is None or np.abs(q - began[1]).max() > MOVING_DEG:
                began = time.monotonic(), q
            return True if time.monotonic() - began[0] > STANDS_S else None

        real = {
            "ur3": "Hold the freedrive button on the back of its pendant, and move it by hand. ",
            "fr5": "Use its pendant at low speed, or its drag button. Look at the arm while it "
            "moves, not at this page. ",
        }[arm]
        colour = {"ur3": "blue", "fr5": "orange"}[arm]
        how = self.b.how(real, f"Use the {colour} sliders at the bottom. ")
        if by_eye:
            title = f"{self._pose}: now the FR5, by eye"
            text = (
                f"{how}Make it look like the UR3. This is the check, so there are no arrows and no "
                "numbers."
            )
        else:
            title = f"{self._pose}: {'move the UR3' if arm == 'ur3' else 'now the FR5'} like this"
            text = (
                f"{how}Follow the arrow until the arm stands like the pale one. The page then goes "
                f"on by itself. {OTHER_POSE}"
            )
        self.talk.pressed()
        self.talk.now(title, note + text, {"next": f"The {NAMES[arm]} is in place"})
        self.talk.wait(look)

    def _compare(self) -> Pose:
        """Your eyes decide, and not the numbers."""
        title, note = f"{self._pose}: do both arms look the same?", ""
        text = self.b.how(
            "Let go of both arms. Look at the real arms, not at this page. Stand behind each base, "
            "one after the other. Do they point the same way? Is every joint bent the same way?",
            "With real robots, you now stand behind each base and compare the real arms. Here, "
            "compare the two drawings.",
        )
        buttons = {"same": "Yes, both look the same", "different": "No, they look different"}
        while True:
            answer = self.talk.choose(title, note + text, buttons, meanwhile=self._both)
            if answer == "different":
                title = f"{self._pose}: turn the FR5 until both look the same"
                text = (
                    "Trust your eyes, not the picture. Go through the joints one by one, from the "
                    "base to the tool. A joint may turn the other way than you expect. This "
                    "calibration finds that out."
                )
                buttons, note = {"same": "Now both look the same"}, ""
                continue
            assert self.arms.leader and self.arms.follower
            try:
                return read_still(self.arms.leader, self.arms.follower, self.b.config)
            except CalibrationError as e:
                note = f"{e} "

    # --- what the page draws

    @property
    def _pose(self) -> str:
        return f"Pose {self.number} of {POSES}"

    def _show(self, now: dict[str, Any], stage: str, guide: dict[str, Any]) -> None:
        live = self.arms.live(now)
        guide = {"stage": stage, "pose": self.number, "poses": POSES, **guide}
        if stage == "fr5" and self.check and self.b.panel is None:
            live.pop("fr5", None)  # by eye
        self.talk.live(**live, guide=guide)

    def _both(self) -> None:
        """Both arms as they should look. In practice, as they stand: there is no other arm."""
        now = self.arms.read()
        looks = {"ur3": now["ur3"]["q_deg"], "fr5": now["ur3"]["q_deg"]}
        if self.b.panel is not None:
            looks["fr5"] = now["fr5"]["q_deg"]
        live = {"arms": self.arms.live(now)["arms"]}
        looks = {arm: q for arm, q in looks.items() if q is not None}
        guide = {"stage": "compare", "pose": self.number, "poses": POSES}
        self.talk.live(**live, **looks, guide=guide)
