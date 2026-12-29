"""The hardware tests, done by a made-up person with the practice arms."""

import contextlib
import itertools
import re
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import pytest
from made_up_person import Person, bench, hold, put

from vla_fr5.bench import calibration, data, motion, safety, setup, tests
from vla_fr5.bench.arms import session_live
from vla_fr5.bench.history import History
from vla_fr5.bench.paths import back_and_forth, travel_s
from vla_fr5.bench.talk import Stopped
from vla_fr5.config import ConfigError, load_config
from vla_fr5.controller import State
from vla_fr5.loop import SNAPSHOT
from vla_fr5.practice import Panel, with_screen_pedal
from vla_fr5.replay import ReplayError
from vla_fr5.session import TeleopSession
from vla_fr5.web.jobs import attempt


def until(look, longest_s=10):
    end = time.monotonic() + longest_s
    while not look():
        assert time.monotonic() < end
        time.sleep(0.02)


def test_connections(tmp_path):
    b, panel = bench(tmp_path, seconds=1)
    # A computer that runs many tests at once has gaps, which are not the subject here.
    slack = replace(b.config.safety, leader_max_age_s=0.1, follower_max_age_s=0.2)
    b = replace(b, config=replace(b.config, safety=slack))

    def press(p):
        for _ in range(3):
            put(pedal=1, squeeze=1)(p)
            put(pedal=0, squeeze=0)(p)

    person = Person(panel, [("Press and release", press)])
    assert setup.connections(b, person).status == "ok", person.results
    assert (
        person.status("UR3") == person.status("FR5 data") == person.status("camera wrist") == "ok"
    )


def test_a_robot_that_is_not_there(tmp_path):
    b, panel = bench(tmp_path, seconds=0.3)
    panel["fr5_cable"] = 0
    person = Person(panel, [])
    verdict = setup.connections(b, person)
    assert verdict.status == "fail" and "FR5" in verdict.summary
    assert person.status("UR3") == "ok"


def test_computer(tmp_path):
    b, panel = bench(tmp_path, seconds=1.5)
    person = Person(panel, [])
    verdict = setup.computer(b, person)
    assert person.status("Rate") == "ok" and len(verdict.data["late_ms"]) > 50


@pytest.mark.parametrize(("answer", "status"), [("same", "ok"), ("different", "fail")])
def test_state(tmp_path, answer, status):
    b, panel = bench(tmp_path)
    person = Person(panel, [("watch the arms", answer)])
    assert setup.state(b, person).status == status
    assert set(person.seen) >= {"ur3", "fr5", "arms"}


def test_state_shows_a_stop(tmp_path):
    b, panel = bench(tmp_path)
    panel["fr5_stop"] = 1
    person = Person(panel, [("watch the arms", "end")])
    assert setup.state(b, person).status == "fail"
    assert "emergency stop" in person.text("FR5 state")


def turn_joint(person):
    arm, j = re.search(r"joint (\d) of the (\w+)", person.titles[-1]).group(2, 1)
    now = person.panel.arm(arm.lower())
    now[int(j) - 1] += 20
    person.turn(arm.lower(), now, 0.2)


def test_joint_by_joint(tmp_path):
    b, panel = bench(tmp_path, arms=[])
    person = Person(panel, [("Turn joint", turn_joint)])
    assert setup.joints(b, person).status == "ok"
    assert len(person.results) == 12


def test_a_joint_that_turns_on_is_not_another_one(tmp_path):
    """It counts from 15 degrees on, but nobody stops there. The rest of the turn belongs to it."""
    b, panel = bench(tmp_path, arms=["ur3"])

    def far(person):
        j = int(re.search(r"joint (\d)", person.titles[-1]).group(1))
        now = person.panel.arm("ur3")
        now[j - 1] += 60
        person.turn("ur3", now, 1.2)

    person = Person(panel, [("Turn joint", far), ("stand still", lambda p: None)])
    assert setup.joints(b, person).status == "ok"
    assert not [t for t in person.titles if "sees joint" in t]
    assert any("stand still" in t for t in person.titles)  # and the page says what it waits for


def test_a_joint_that_is_another_one(tmp_path):
    b, panel = bench(tmp_path, arms=["ur3"])

    def wrong(person):
        now = person.panel.arm("ur3")
        now[4] += 20
        person.turn("ur3", now, 0.2)

    rules = [("Turn joint 4", wrong), ("Turn joint", "skip"), ("sees joint 5", "sure")]
    person = Person(panel, rules)
    assert setup.joints(b, person).status == "fail"
    assert "saw J5" in person.text("UR3 J4")


READY = np.array([0.0, -90, 90, -90, -90, 0])


def test_calibration_shows_every_stage(tmp_path):
    """Somebody who only follows the picture gets through, and never needs a button for an arm."""
    b, panel = bench(tmp_path)
    b = replace(b, panel=None)  # as with real robots
    panel.set_arm("ur3", READY + [10, 20, -15, 0, 0, 12])
    panel.set_arm("fr5", READY + [-20, 0, 10, 0, 8, 0])
    seen = []

    def follow(p):
        title, end = p.titles[-1], time.monotonic() + 5
        arm = "ur3" if "UR3" in title else "fr5"
        while not p.seen.get("guide") or p.seen["guide"]["stage"] != arm:
            time.sleep(0.01)
        seen.append((p.seen["guide"]["pose"], arm, dict(p.seen)))
        # One joint after the other, in the direction of the arrow.
        while p.titles[-1] == title and time.monotonic() < end:
            guide = p.seen["guide"]
            if guide["stage"] == arm and (j := guide["joint"]) is not None:
                q = p.panel.arm(arm)
                q[j] += np.clip(guide["turn"][j], -6, 6)
                p.panel.set_arm(arm, q)
            time.sleep(0.03)

    def by_eye(p):
        time.sleep(0.2)
        guide = p.seen["guide"]
        seen.append((guide["pose"], "fr5", dict(p.seen)))
        p.turn("fr5", p.panel.arm("ur3"), 0.2)
        p._keys.append((time.monotonic(), "next"))

    def compare(p):
        time.sleep(0.2)
        seen.append((p.seen["guide"]["pose"], "compare", dict(p.seen)))
        p._keys.append((time.monotonic(), "same"))

    rules = [("by eye", by_eye), ("like this", follow), ("look the same", compare),
             ("right", "save"), ("", "nobody knows")]  # fmt: skip
    person = Person(panel, rules)
    person.real = True
    assert calibration.calibration(b, person).status == "ok", person.results
    assert [s[:2] for s in seen] == [(n, s) for n in (1, 2, 3) for s in ("ur3", "fr5", "compare")]
    for pose, stage, live in seen:
        guide = live["guide"]
        if stage == "compare":  # only how it should look: the real arms are what counts
            assert np.array_equal(live["ur3"], guide["goal"]) and "fr5" not in live
        elif (pose, stage) == (3, "fr5"):  # nothing that would help to make the numbers equal
            assert "goal" in guide and "fr5" not in live and "turn" not in guide
        else:
            assert np.allclose(guide["goal"], live[stage] + guide["turn"])
    saved = load_config(None, (), b.calibration).mapping
    assert saved.sign == (1,) * 6 and saved.offset_deg == (0,) * 6


# The published lengths of both arms in m, as in arms.js.
LENGTHS = {
    "fr5": ([0, -0.425, -0.395, 0, 0, 0], [0.152, 0, 0, 0.102, 0.102, 0.1]),
    "ur3": ([0, -0.24365, -0.21325, 0, 0, 0], [0.1519, 0, 0, 0.11235, 0.08535, 0.0819]),
}


def skeleton(arm, q_deg):
    a, d = LENGTHS[arm]
    m, points = np.eye(4), [np.zeros(3)]
    for i, (cos_a, sin_a) in enumerate([(0, 1), (1, 0), (1, 0), (0, 1), (0, -1), (1, 0)]):
        c, s = np.cos(np.radians(q_deg[i])), np.sin(np.radians(q_deg[i]))
        points.append(m[:3, 3] + d[i] * m[:3, 2])
        m = m @ np.array([
            [c, -s * cos_a, s * sin_a, a[i] * c], [s, c * cos_a, -c * sin_a, a[i] * s],
            [0, sin_a, cos_a, d[i]], [0, 0, 0, 1],
        ])  # fmt: skip
        points.append(m[:3, 3].copy())
    return np.array(points)


def between(a, b, c, d):
    t = np.linspace(0, 1, 15)[:, None]
    return np.linalg.norm((a + (b - a) * t)[:, None] - (c + (d - c) * t)[None], axis=2).min()


@pytest.mark.parametrize("arm", ["ur3", "fr5"])
def test_the_calibration_poses_have_room(arm):
    """On the whole way, nothing comes closer to the table or to the arm itself than in pose 1."""

    def room(q):
        p = skeleton(arm, q)
        wrist = [(p[i - 1], p[i]) for i in range(8, 13)]
        body = [(p[0], p[1]), (p[1], p[2]), (p[3], p[4])]
        return p[4:, 2].min(), min(between(*w, *part) for w in wrist for part in body)

    first = np.array(calibration.POSE_DEG)
    poses = [first, *(first + step for step in calibration.STEPS_DEG)]
    height, gap = room(first)
    assert height > 0.3 and gap > 0.1
    for a, b in itertools.pairwise(poses):
        for share in np.linspace(0, 1, 25):
            above, away = room(a + (b - a) * share)
            assert above > height - 0.005 and away > gap - 0.005
    # Every joint turns far enough each time. Otherwise its sign would not be seen.
    for k, pose in enumerate(poses):
        assert all((abs(pose - other) >= 30).all() for other in poses[:k])


@pytest.mark.parametrize("first", [READY + [170, 0, 0, 0, 0, 0], READY + [-400, 0, 0, 0, 0, 0],
                                   np.array([160.0, -200, 150, -230, 160, 160])])  # fmt: skip
def test_the_picture_never_asks_for_a_pose_outside_the_limits(tmp_path, first):
    b, panel = bench(tmp_path)
    guide = calibration._Guide(b, Person(panel, []), None)
    now = first
    for number in range(3):
        goal = guide._goal(now)
        if number == 0:
            assert np.array_equal(goal[1:], READY[1:])
            goal = goal if abs(first[1] + 90) < 1 else first  # or somebody chose another pose
        assert (goal >= guide.limits.low).all() and (goal <= guide.limits.high).all()
        assert all((abs(goal - ur3) >= 24).all() for ur3, _ in guide.done)
        guide.done.append((goal, goal))
        now = goal


def test_calibration(tmp_path):
    """The practice UR3 has a joint that turns the other way, and one that begins elsewhere."""
    b, panel = bench(tmp_path)
    sign, offset = np.array([1, 1, 1, 1, 1, -1]), np.array([90.0, 0, 0, 0, 0, 0])

    def turns(arm, away, eye=0.0):
        def act(p):
            fr5 = READY + away
            p.turn(arm, fr5 if arm == "fr5" else (fr5 - offset) / sign + eye, 0.2)
            p._keys.append((time.monotonic() + 0.1, "next"))

        return act

    def same(p):
        time.sleep(0.7)
        p._keys.append((time.monotonic(), "same"))

    def rules(third, eye=0.0):
        thirds = [third] if np.any(eye) else [third * [1, 1, 1, 1, 1, 0.1], third]
        return [
            ("Pose 1.*UR3", turns("ur3", 0, 1.5)), ("Pose 1.*FR5 like", turns("fr5", 0)),
            ("Pose 2.*UR3", turns("ur3", 30)), ("Pose 2.*FR5 like", turns("fr5", 30)),
            # First, joint 6 is still where it was in pose 1.
            ("Pose 3.*UR3", lambda p: turns("ur3", thirds.pop(0) if thirds[1:] else third, eye)(p)),
            ("Pose 3.*FR5, by", turns("fr5", third)),
            ("look the same", same), ("right", "save"), ("Look at these joints", "sure"),
        ]  # fmt: skip

    far = np.array([58, -20, -30, 60, -25, -60])
    person = Person(panel, rules(far))
    assert calibration.calibration(b, person).status == "ok", person.results
    assert sum("Pose 3 of 3: move the UR3" in t for t in person.titles) == 2  # it was done again
    assert sum("Look at these joints" in t for t in person.titles) == 1
    saved = load_config(None, (), b.calibration).mapping
    assert saved.sign == tuple(sign) and saved.offset_deg == tuple(offset) and saved.calibrated

    # A third pose that does not fit shows that something is wrong. The good one stays.
    wrong = np.array([-90, -90, -90, -90, -90, -130])
    before = b.calibration.read_text()
    person = Person(panel, rules(far, wrong))
    assert calibration.calibration(b, person).status == "fail"
    assert "not saved" in person.text("Calibration") and b.calibration.read_text() == before
    b.calibration.unlink()
    assert calibration.calibration(b, Person(panel, rules(far, wrong))).status == "fail"
    assert not b.calibration.exists()


@pytest.mark.parametrize("joint", range(6))
def test_whoever_says_yes_by_habit_gets_no_wrong_direction_saved(tmp_path, joint):
    """This joint of the FR5 looks right in pose 1, but turns the other way. The person follows the
    picture and says yes in poses 1 and 2. In pose 3 they look. That has to be enough."""
    b, panel = bench(tmp_path)
    first = np.array(calibration.POSE_DEG)

    def bring_ur3(p):
        time.sleep(0.05)
        p.turn("ur3", p.seen["guide"]["goal"], 0.1)
        p._keys.append((time.monotonic() + 0.05, "next"))

    def as_drawn(p):
        time.sleep(0.05)
        p.turn("fr5", p.seen["guide"]["goal"], 0.1)
        p._keys.append((time.monotonic() + 0.05, "next"))

    def as_it_is(p):
        right = p.panel.arm("ur3")
        right[joint] = 2 * first[joint] - right[joint]
        p.turn("fr5", right, 0.1)
        p._keys.append((time.monotonic() + 0.1, "next"))

    def same(p):
        time.sleep(0.65)
        p._keys.append((time.monotonic(), "same"))

    rules = [("move the UR3", bring_ur3), ("FR5 like this", as_drawn), ("by eye", as_it_is),
             ("look the same", same), ("right", "save")]  # fmt: skip
    person = Person(panel, rules)
    panel.set_arm("ur3", first)
    panel.set_arm("fr5", first)
    assert calibration.calibration(b, person).status == "fail"
    assert "the other way" in person.text(f"J{joint + 1}") and not b.calibration.exists()
    assert sum("Pose 3 of 3: move the UR3" in t for t in person.titles) == 1  # never sent back


@pytest.mark.parametrize("offset", [140.0, 100.0, 37.0])
@pytest.mark.parametrize("turns", [1, -1])
def test_a_turned_base_hides_no_wrong_direction_of_joint_1(tmp_path, offset, turns):
    """The person says yes by habit in poses 1 and 2, and looks only when there is no arrow. At one
    angle, half of the offset, joint 1 then looks right although it turns the other way. The third
    pose may be just there: here it is at 70 degrees, for an offset of 140."""
    b, panel = bench(tmp_path, exact=True)

    def bring_ur3(p):
        time.sleep(0.05)
        goal = p.seen["guide"]["goal"].copy()
        goal[0] = {1: 40.0, 2: 100.0, 3: 70.0}.get(p.seen["guide"]["pose"], -turns * goal[0])
        goal[0] *= -turns  # the FR5 stands between 0 and 100 degrees both times
        p.turn("ur3", goal, 0.1)
        p._keys.append((time.monotonic() + 0.05, "next"))

    def fr5(right):
        def act(p):
            time.sleep(0.05)
            q = p.panel.arm("ur3") if right else p.seen["guide"]["goal"].copy()
            if right:
                q[0] = turns * q[0] + offset
            p.turn("fr5", q, 0.1)
            p._keys.append((time.monotonic() + 0.1, "next"))

        return act

    def same(p):
        time.sleep(0.65)
        p._keys.append((time.monotonic(), "same"))

    rules = [("move the UR3", bring_ur3), ("FR5 like this", fr5(turns == 1)),
             ("by eye", fr5(True)), ("look the same", same), ("right", "save"),
             ("Look at these joints", "sure")]  # fmt: skip
    person = Person(panel, rules)
    panel.set_arm("ur3", READY + [-40 * turns, 0, 0, 0, 0, 0])
    verdict = calibration.calibration(b, person)
    assert any("Pose 4 of 4: now the FR5, by eye" in t for t in person.titles)
    if turns == 1:
        assert verdict.status == "ok", person.results
        saved = load_config(None, (), b.calibration).mapping
        assert saved.offset_deg == (offset, 0, 0, 0, 0, 0) and saved.sign == (1,) * 6
    else:
        assert verdict.status == "fail" and person.status("J1") == "fail"
        assert not b.calibration.exists()


def test_the_fourth_pose_turns_only_joint_1(tmp_path):
    b, panel = bench(tmp_path, exact=True)
    guide = calibration._Guide(b, Person(panel, []), None)
    now = guide._goal(READY)
    for _ in range(3):
        guide.done.append((now, now + [60, 0, 0, 0, 0, 0]))
        now = guide._goal(now)
    third = guide.done[-1][0]
    assert abs(now[0] - third[0]) >= 24 and np.array_equal(now[1:], third[1:])
    assert guide.limits.low[0] <= now[0] + 60 <= guide.limits.high[0]
    assert "J1" in guide._useless(third + [19, 0, 0, 0, 0, 0])
    assert not guide._useless(third + [21, 0, 0, 0, 0, 0])


def test_a_last_pose_that_would_show_nothing_is_not_taken(tmp_path):
    """At a multiple of 45 degrees, both directions give the same angle."""
    b, panel = bench(tmp_path)
    guide = calibration._Guide(b, Person(panel, []), None)
    start = np.array([115.0, -90, 90, -90, -90, 30])
    second = start + [30, -30, -30, 30, 30, 30]
    guide.done = [(start, start), (second, second)]
    goal = guide._goal(start)
    assert (calibration._from_blind(goal) >= 14.5).all() and not guide._useless(goal)
    assert "J6" in guide._useless(np.array([-30.0, -60, 30, -120, -120, 2]))
    guide.done.pop()  # in pose 2 it does not matter
    assert not guide._useless(np.array([0.0, -60, 0, -120, -120, 0]))


@pytest.mark.parametrize(("turned", "ur3"), [(180, -20), (90, 70), (-90, -70)])
def test_the_arrow_never_leads_the_fr5_past_its_limit(tmp_path, turned, ur3):
    """The bases look in different directions, so the FR5 stands elsewhere in joint 1."""
    b, panel = bench(tmp_path)
    guide = calibration._Guide(b, Person(panel, []), None)
    now = guide._goal(READY + [ur3, 0, 0, 0, 0, 0])
    for _ in range(2):
        guide.done.append((now, now + [turned, 0, 0, 0, 0, 0]))
        now = guide._goal(now)
        assert guide.limits.low[0] <= now[0] + turned <= guide.limits.high[0]


@pytest.mark.parametrize("turns", [1, -1])
def test_both_arms_can_reach_every_calibration_pose(tmp_path, turns):
    """Joint 1 of the FR5 turns the other way, and its base looks elsewhere. The fourth pose then
    asked for 185 degrees, and its limit is 175."""
    b, panel = bench(tmp_path, exact=True)
    guide = calibration._Guide(b, Person(panel, []), None)
    low, high = guide.limits.low, guide.limits.high
    tried = 0
    for offset, start in itertools.product(range(-180, 180, 5), range(-140, 141, 20)):
        guide.done.clear()
        now = READY + [start, 0, 0, 0, 0, 0]
        for number in range(4):
            now = guide._goal(now)
            fr5 = now.copy()
            fr5[0] = turns * now[0] + offset
            if number == 0:  # the FR5 counts only between -180 and 180
                around = 360 * np.round(fr5[0] / 360)
            fr5[0] -= around
            if number == 0 and (note := guide._no_room((now, fr5))):
                assert "FR5 J1: so close to its limit" in note
                break  # the person chooses another first pose
            where = f"offset {offset}, start {start}, pose {number + 1}"
            assert ((low <= now) & (now <= high) & (low <= fr5) & (fr5 <= high)).all(), where
            if number:
                assert not guide._useless(now), where
            guide.done.append((now, fr5))
        tried += len(guide.done) == 4
    assert tried > 700


@pytest.mark.parametrize("way", [1, -1])
def test_near_a_limit_the_direction_that_was_seen_counts(tmp_path, way):
    """There is no place that the FR5 could reach both ways."""
    b, panel = bench(tmp_path, exact=True)
    guide = calibration._Guide(b, Person(panel, []), None)
    first, turn = READY.copy(), np.array(calibration.STEPS_DEG[0])
    fr5, by = first + [150, 0, 0, 0, 0, 0], np.array([-30.0, *turn[1:]])
    moved = by * [way, 1, 1, 1, 1, 1]
    if way < 0:  # joint 1 of the FR5 turns the other way
        by[0], moved[0] = 30, -30
    guide.done = [(first, fr5), (first + by, fr5 + moved)]
    goal = guide._goal(first + by)
    assert -170 <= 150 + way * (goal[0] - first[0]) <= 170


def test_the_first_pose_takes_the_short_way(tmp_path):
    b, panel = bench(tmp_path)
    guide = calibration._Guide(b, Person(panel, []), None)
    for at in (190, 200, 350, -200):
        assert abs(guide._goal(READY + [at, 0, 0, 0, 0, 0])[0] - at) <= abs(at) - 100


def test_a_calibration_pose_that_looks_different_is_corrected_by_eye(tmp_path):
    b, panel = bench(tmp_path)

    def shaking(p):  # it still moves when the button is pressed, so it has to be asked again
        p._keys.append((time.monotonic() + 0.1, "same"))
        p.turn("fr5", READY + [0, 0, 0, 5, 0, 0], 0.6)

    rules = [("move the UR3|now the FR5", "next"), ("do both arms", "different"),
             ("turn the FR5 until", shaking)]  # fmt: skip
    person = Person(panel, rules, 3)
    with pytest.raises(AssertionError, match="too slow"):  # it goes on asking
        calibration.calibration(b, person)
    asked = [i for i, t in enumerate(person.titles) if "turn the FR5 until" in t]
    assert len(asked) >= 2 and "still moving" in person.texts[asked[1]]


def test_what_the_page_says_when_the_pedal_came_too_early(tmp_path):
    b, panel = bench(tmp_path)
    panel.set_arm("ur3", READY + 10)
    seen = []

    def early(p):
        if seen:
            return  # the title comes again when the next thing was seen
        seen.append(None)
        hold(p)
        time.sleep(0.6)
        seen.append(p.seen)
        p.turn("ur3", p.panel.arm("fr5"), 0.2)
        time.sleep(0.6)
        seen.append(p.seen)
        p.panel["pedal"] = 0
        time.sleep(0.4)
        seen.append(p.seen)
        p._stop = True

    rules = [("Hold the UR3", "go"), ("Hold the pedal and move", early), ("", lambda p: None)]
    with contextlib.suppress(Exception):
        safety.rehearsal(b, Person(panel, rules))
    _, apart, lined_up, released = seen
    assert "not lined up" in apart["why"] and apart["apart"] and apart["again"]
    assert "lined up now" in lined_up["why"] and not lined_up["apart"] and lined_up["again"]
    assert not released["again"]


def test_the_practice_camera_is_ready_when_it_is_connected(tmp_path):
    """OpenCV loads with the first picture. Later, it would look like a slow camera."""
    program = """
import sys
from vla_fr5.config import load_config
from vla_fr5 import drivers
from vla_fr5.practice import new_panel, with_practice
from pathlib import Path
config = with_practice(load_config(), new_panel(Path(sys.argv[1])).path)
camera = drivers.make_cameras(config)["overhead"]
assert "cv2" not in sys.modules, "loaded already"
camera.connect()
assert "cv2" in sys.modules
camera.close()
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True, timeout=60)


def cover(number):
    return lambda p: put(covered=number)(p)


def test_cameras(tmp_path):
    b, panel = bench(tmp_path)
    rules = [("Cover the overhead", cover(1)), ("Cover the wrist", cover(2)),
             ("Take your hand", put(covered=0)), ("every picture", "good"),
             ("Remember", "save")]  # fmt: skip
    person = Person(panel, rules)
    assert setup.cameras(b, person).status == "ok", person.results
    assert person.shown == ["overhead", "wrist"]

    person = Person(panel, rules)
    assert setup.cameras(b, person).status == "ok", person.results
    assert "where it was" in person.text("wrist place")

    import cv2

    file = str(b.references / "wrist.png")  # as if the camera had been turned
    cv2.imwrite(file, np.roll(cv2.imread(file), 25, axis=1))
    swapped = [("Cover the overhead", cover(2)), *rules[1:]]
    person = Person(panel, swapped)
    assert setup.cameras(b, person).status == "fail"
    assert "25 pixels" in person.text("wrist place")
    assert "'wrist' went dark" in person.text("overhead")


def press_then_pull(p):
    """The page asks again once it has seen the pedal pressed."""
    time.sleep(0.3)
    p.panel["pedal_cable" if p.panel["pedal"] else "pedal"] = 1 - p.panel["pedal"]


def test_stops_and_cables(tmp_path):
    b, panel = bench(tmp_path)

    def presses(p):
        for _ in range(3):
            time.sleep(0.1)
            p.panel["pedal"] = 1
            time.sleep(0.1)
            p.panel["pedal"] = 0

    rules = [
        ("Press and release the pedal 3", presses), ("Press and release", lambda p: None),
        ("Does a cable go", "cable"),
        ("pull out its plug", press_then_pull),
        ("Did the page notice", "once"), ("Plug the pedal", put(pedal=0, pedal_cable=1)),
        ("Press the emergency stop of the FR5", put(fr5_stop=1)),
        ("beside FR5", put(fr5_stop=0)),
        ("Press the emergency stop of the UR3", put(ur3_stop=1)),
        ("beside UR3", put(ur3_stop=0)),
        ("network cable of the UR3", put(ur3_cable=0)),
        ("network cable of the FR5", put(fr5_cable=0)),
        ("Plug the cable", put(ur3_cable=1, fr5_cable=1)),
    ]  # fmt: skip
    person = Person(panel, rules)
    assert safety.stops(b, person).status == "ok", person.results
    assert len(person.results) == 6


def test_the_short_version_is_only_for_today(tmp_path):
    b, panel = bench(tmp_path, what="daily")

    def presses(p):
        for _ in range(3):
            time.sleep(0.1)
            p.panel["pedal"] = 1
            time.sleep(0.1)
            p.panel["pedal"] = 0

    rules = [
        ("Press and release the pedal 3", presses), ("Press and release", lambda p: None),
        ("Does a cable go", "cable"),
        ("pull out its plug", press_then_pull),
        ("Did the page notice", "once"), ("Plug the pedal", put(pedal=0, pedal_cable=1)),
        ("Press the emergency stop of the FR5", put(fr5_stop=1)),
        ("beside FR5", put(fr5_stop=0)),
        ("Press the emergency stop of the UR3", put(ur3_stop=1)),
        ("beside UR3", put(ur3_stop=0)),
    ]  # fmt: skip
    person = Person(panel, rules)
    verdict = attempt("stops", b, person)
    assert verdict.status == "ok" and "work today" in verdict.summary
    assert not any("cable go" in title for title in person.titles)  # once is enough for that
    assert verdict.data["part"] == "daily"  # so that it never replaces the whole test
    assert {r["name"] for r in person.results if r["status"] == "ok"} >= set(tests.DAILY)


def test_stops_that_nobody_tried_are_not_passed(tmp_path):
    b, panel = bench(tmp_path)
    person = Person(panel, [("", "skip")])
    assert safety.stops(b, person).status == "skip"


@pytest.mark.parametrize(
    ("title", "result"),
    [("Press the emergency stop of the FR5", "FR5 emergency stop"),
     ("network cable of the UR3", "UR3 network cable"), ("pull out its plug", "Pedal unplugged")],
)  # fmt: skip
def test_a_stop_that_is_not_noticed_is_a_failure(tmp_path, title, result):
    """Without a button for it, one could only skip it, and it would look like not tested yet."""
    b, panel = bench(tmp_path)

    def presses(p):
        for _ in range(3):
            put(pedal=1)(p)
            put(pedal=0)(p)

    person = Person(panel, [("Press and release the pedal 3", presses), (title, "nothing"),
                            ("Does a cable go", "cable"),
                            ("Press and release", lambda p: None), ("", "skip")])  # fmt: skip
    assert safety.stops(b, person).status == "fail"
    assert person.status(result) == "fail" and "was not noticed" in person.text(result)


def three_presses(p):
    """Once, although the page repeats its instruction after every press."""
    if getattr(p, "has_pressed", False):
        return
    p.has_pressed = True
    for _ in range(3):
        put(pedal=1)(p)
        put(pedal=0)(p)


THREE = [("Press and release the pedal 3", three_presses), ("Press and release", lambda p: None)]


def test_a_plug_pulled_from_a_pedal_that_was_not_pressed_proves_nothing(tmp_path):
    b, panel = bench(tmp_path)
    person = Person(panel, [*THREE, ("Does a cable go", "cable"),
                            ("pull out its plug", put(pedal_cable=0)), ("", "skip")])  # fmt: skip
    assert safety.stops(b, person).status == "skip"
    assert person.status("Pedal unplugged") == "skip"
    assert "not held down" in person.text("Pedal unplugged")


@pytest.mark.parametrize(("foot", "status"), [("yes", "ok"), ("no", "skip")])
def test_a_pedal_that_seems_released_while_its_plug_comes_out(tmp_path, foot, status):
    """Some do, and that is right. But a foot that has just left the pedal looks the same."""
    b, panel = bench(tmp_path)

    def pull(p):
        if not p.panel["pedal"] and p.panel["pedal_cable"]:
            put(pedal=1)(p)
            put(pedal=0)(p)
            time.sleep(0.1)  # or the page never sees it released
            p.panel["pedal_cable"] = 0

    person = Person(panel, [*THREE, ("Does a cable go", "cable"), ("pull out its plug", pull),
                            ("Was your foot", foot), ("Did the page notice", "once"),
                            ("", "skip")])  # fmt: skip
    safety.stops(b, person)
    assert person.status("Pedal unplugged") == status


@pytest.mark.parametrize("arm", ["ur3", "fr5"])
def test_another_kind_of_stop_is_no_emergency_stop(tmp_path, monkeypatch, arm):
    """A protective stop, closed brakes or a door: the program notices them too, but they say
    nothing about the red button."""
    from vla_fr5 import practice

    name = "PracticeLeader" if arm == "ur3" else "PracticeFollower"
    read = getattr(practice, name).read

    def other(self):
        now = read(self)
        changed = {"emergency_stop": False}
        if arm == "fr5":
            changed["safety_stop"] = now.emergency_stop
        return replace(now, **changed)

    monkeypatch.setattr(getattr(practice, name), "read", other)
    b, panel = bench(tmp_path, what="daily")
    ARM = arm.upper()
    person = Person(panel, [
        (f"Press the emergency stop of the {ARM}", put(**{f"{arm}_stop": 1})), ("", "skip"),
    ])  # fmt: skip
    assert safety.stops(b, person).status == "fail"
    assert person.status(f"{ARM} emergency stop") == "fail"
    assert "something else was noticed" in person.text(f"{ARM} emergency stop")


def test_a_pedal_by_radio_is_refused(tmp_path):
    b, panel = bench(tmp_path)
    person = Person(panel, [*THREE, ("Does a cable go", "radio"), ("", "skip")])
    assert safety.stops(b, person).status == "fail"
    assert "battery" in person.text("Pedal")


def test_a_driver_with_an_error_of_its_own_can_pass_the_pedal_test(tmp_path, monkeypatch):
    """As in the example of `Button`, but without turning the OSError into a DriverError."""
    from vla_fr5.practice import PracticePedal

    b, panel = bench(tmp_path)
    real = PracticePedal.read

    def read(self):
        if not panel["pedal_cable"]:
            raise OSError(19, "No such device")
        return real(self)

    monkeypatch.setattr(PracticePedal, "read", read)
    person = Person(panel, [*THREE, ("Does a cable go", "cable"),
                            ("pull out its plug", press_then_pull), ("Did the page notice", "once"),
                            ("Plug the pedal", put(pedal=0, pedal_cable=1)),
                            ("", "skip")])  # fmt: skip
    safety.stops(b, person)
    assert person.status("Pedal unplugged") == "ok"


def test_a_pedal_that_answers_late_is_a_failure(tmp_path, monkeypatch):
    """Its last sign of life is what counts, also when each answer looks fresh."""
    from vla_fr5.interfaces import ButtonSample
    from vla_fr5.practice import PracticePedal

    b, panel = bench(tmp_path)
    real = PracticePedal.read
    monkeypatch.setattr(
        PracticePedal, "read", lambda self: ButtonSample(real(self).pressed, time.monotonic() - 0.3)
    )

    def presses(p):
        for _ in range(3):
            put(pedal=1)(p)
            put(pedal=0)(p)

    person = Person(panel, [("Press and release the pedal 3", presses), ("", "skip"),
                            ("Press and", lambda p: None)])  # fmt: skip
    assert safety.stops(b, person).status == "fail" and "ms old" in person.text("Pedal")


def test_a_short_gap_is_no_pulled_cable(tmp_path):
    b, panel = bench(tmp_path)

    def loose_plug(p):
        for _ in range(3):
            put(ur3_cable=0)(p)
            put(ur3_cable=1)(p)
        p._keys.append((time.monotonic(), "nothing"))

    person = Person(panel, [("network cable of the UR3", loose_plug)])
    safety._cable(b, person, "ur3", "UR3")
    assert person.status("UR3 network cable") == "fail"


def test_a_computer_that_was_in_a_fault_does_not_pass(tmp_path, monkeypatch):
    """The loop ran punctually, but its FR5 stood still because of a fault."""
    from vla_fr5 import drivers

    b, panel = bench(tmp_path, seconds=1.5)
    mocks = drivers.with_mocks(b.config)
    for change, why in (
        ({"leader": replace(mocks.leader, driver="spy:SpyLeader",
                            options={"stops_after_s": 1.0})}, "stopped with a fault"),
        ({"inputs": replace(mocks.inputs, hold=replace(mocks.inputs.hold,
                                                       options={"held_s": []}))}, "never followed"),
    ):  # fmt: skip
        monkeypatch.setattr(setup.drivers, "with_mocks", lambda _, c=change: replace(mocks, **c))
        person = Person(panel, [])
        assert setup.computer(b, person).status == "fail"
        assert why in person.text("Control loop")


def test_rehearsal(tmp_path):
    b, panel = bench(tmp_path)
    before = panel.arm("fr5")

    def steer(p):
        hold(p)
        for i in range(12):
            p.turn("ur3", READY + 1.5 * (i + 1), 0.25)
        p.panel["pedal"] = 0

    def apart(p):
        time.sleep(1)
        p.turn("ur3", READY + 25, 0.2)
        hold(p)
        time.sleep(0.5)
        p.panel["pedal"] = 0

    rules = [("Hold the UR3", "go"), ("Hold the pedal and move", steer),
             ("Release the pedal", lambda p: None), ("Move the arms", apart),
             ("Everything was seen", "end"), ("same way", "yes")]  # fmt: skip
    person = Person(panel, rules)
    verdict = safety.rehearsal(b, person)
    assert verdict.status in ("ok", "warn"), (person.results, person.said)
    for name in ("Follows", "Stops", "Refuses", "Direction"):
        assert person.status(name) == "ok"
    assert np.array_equal(panel.arm("fr5"), before)  # it is only a rehearsal


def test_a_rehearsal_needs_every_joint(tmp_path):
    b, panel = bench(tmp_path)

    def steer(p):
        hold(p)
        for i in range(8):
            p.turn("ur3", READY + 1.5 * (i + 1) * np.array([1, 1, 1, 1, 1, 0]), 0.25)
        p.panel["pedal"] = 0
        time.sleep(0.3)
        p._keys.append((time.monotonic(), "end"))

    person = Person(panel, [("Hold the UR3", "go"), ("Hold the pedal and move", steer),
                            ("same way", "yes"), ("", lambda p: None)])  # fmt: skip
    verdict = tests.completed(tests.BY_NAME["rehearsal"], b, person, safety.rehearsal(b, person))
    assert person.status("Follows") == "ok"
    assert verdict.status == "skip" and "Every joint" in verdict.summary


def test_every_way_to_stop(tmp_path):
    b, panel = bench(tmp_path, speed=10)

    def again(p):
        """Both arms are lined up, and nothing is held."""
        p.panel["pedal"] = 0
        time.sleep(0.2)
        p.panel.set_arm("ur3", p.panel.arm("fr5"))
        p._keys.append((time.monotonic() + 0.2, "go"))

    def turning(p):
        hold(p)
        title, end = p.titles[-1], time.monotonic() + 15
        while time.monotonic() < end and (p.titles[-1] == title or "while joint 6" in p.titles[-1]):
            q = p.panel.arm("ur3")
            q[5] += 12 / 60
            p.panel.set_arm("ur3", q)
            time.sleep(1 / 60)

    rules = [
        ("in five ways", "go"), ("^Next", again), ("Hold the pedal and turn", turning),
        ("^Release the pedal", put(pedal=0)),
        ("^Press the emergency stop", put(fr5_stop=1)), ("stop. beside FR5", put(fr5_stop=0)),
        ("^Pull out .* UR3", put(ur3_cable=0)), ("cable. beside UR3", put(ur3_cable=1)),
        ("^Pull out .* FR5", put(fr5_cable=0)), ("cable. beside FR5", put(fr5_cable=1)),
        ("stand still now", "yes"),
    ]  # fmt: skip
    person = Person(panel, rules, 100)
    verdict = motion.every_stop(b, person)
    assert verdict.status == "ok", (person.results, person.said)
    must = [*tests.BY_NAME["every_stop"].must, "Counts for"]
    assert [r["name"] for r in person.results] == must
    assert verdict.data["tested"] == {6: 10.0}
    for name, seen in (
        ("Pedal", "released"),
        ("Emergency stop", "emergency stop"),
        ("UR3 cable", "leader"),
    ):
        assert seen in person.text(name)


def test_a_stop_counts_only_for_the_speed_that_was_really_stopped(monkeypatch, tmp_path):
    """The limit was 10, but the hand was slow in one of the five ways."""
    b, panel = bench(tmp_path, speed=10)
    given = iter([10.0, 9.0, 4.25, 8.5, 9.5])

    def once(b, talk, config, name, do, text, wanted, speeds):
        talk.result(name, "ok", "")
        speeds.append(next(given))
        return "done"

    monkeypatch.setattr(motion, "_stop_once", once)
    monkeypatch.setattr(motion, "_wait_until_both_run", lambda *_: None)
    verdict = motion.every_stop(b, Person(panel, [("in five ways", "go")]))
    assert verdict.data["tested"] == {6: pytest.approx(4.25 / motion.REACHED)}
    assert verdict.status == "warn"  # it was passed, but not for the speed that was asked for


def test_the_speed_of_joint_6_is_measured_at_the_fr5():
    def rows(speed, state=State.FOLLOWING):
        found = np.zeros(40, SNAPSHOT)
        found["follower_t"] = np.arange(40) * 0.008
        found["follower_deg"][:, 5] = speed * found["follower_t"]
        found["state"] = state
        return list(found)

    assert motion._turning_speed(rows(-7.0)) == pytest.approx(7)
    assert motion._turning_speed([*rows(7.0)[:20], *rows(0.0, State.STOPPING)[20:]]) == (
        pytest.approx(7)
    )
    assert motion._turning_speed(rows(7.0, State.FAULT)) == 0 == motion._turning_speed([])


def test_a_way_to_stop_that_does_not_stop_ends_the_test(tmp_path):
    b, panel = bench(tmp_path, speed=10)

    def turning(p):
        hold(p)
        for i in range(400):
            p.panel.set_arm("ur3", READY + [0, 0, 0, 0, 0, i / 5])
            time.sleep(1 / 60)

    rules = [("in five ways", "go"), ("^Next", "go"), ("Hold the pedal and turn", turning),
             ("^Release the pedal", "nothing")]  # fmt: skip
    person = Person(panel, rules)
    verdict = motion.every_stop(b, person)
    assert verdict.status == "fail" and verdict.data["tested"] == {}
    assert [r["name"] for r in person.results] == ["Pedal"]


GO = ("", "go")


def test_one_joint(tmp_path):
    b, panel = bench(tmp_path, joint=6, angle=6.0, speed=10.0, times=1)
    person = Person(
        panel, [("Joint 6 of the FR5", "go"), ("Hold the pedal", hold), ("Was it", "yes")]
    )
    verdict = motion.one_joint(b, person)
    assert verdict.status == "ok", person.results
    assert "FR5" in " ".join(motion.BEFORE) and person.status("Delay") == "ok"
    moved = np.ptp(verdict.data["curve"]["measured"])
    assert moved == pytest.approx(6, abs=0.2)
    assert np.allclose(panel.arm("fr5"), READY, atol=0.3)  # it came back


def test_the_first_movement_asks_to_measure_the_tool(tmp_path):
    """A wrong length of the tool can be typed in and saved. Only a ruler shows it."""
    table = ["workspace.enabled=true", "workspace.tool_offset_mm=[0, 0, 150]",
             "workspace.min_tool_height_mm=20"]  # fmt: skip
    b, panel = bench(tmp_path, *table, joint=6, angle=6.0, speed=10.0, times=1)
    ticks = []
    rules = [
        ("Joint 6 of the FR5", (lambda p: ticks.extend(p.checks), "go")),
        ("Hold the pedal", hold), ("Was it", "yes"),
    ]  # fmt: skip
    assert motion.one_joint(b, Person(panel, rules)).status == "ok"
    # Its flange is 477 mm above the base in this pose, and the tool points straight down.
    assert any("tip of the tool is about 327 mm above the base" in t for t in ticks), ticks
    assert any("lets it go 307 mm lower than that" in t for t in ticks), ticks


def test_a_movement_beyond_the_limits_is_refused_before_anything_moves(tmp_path):
    b, panel = bench(tmp_path, joint=2, angle=30.0, speed=5.0, times=1)
    panel.set_arm("fr5", [0, 60, 90, -90, -90, 0])
    with pytest.raises(ReplayError, match="J2 goes from"):
        motion.one_joint(b, Person(panel, []))


@pytest.mark.parametrize(
    ("name", "params"),
    [("one_joint", {"joint": 6, "angle": 6}), ("stopping", {"joint": 6}), ("repeatability", {})],
)
def test_an_fr5_that_was_moved_during_the_checklist_does_not_start(tmp_path, name, params):
    """Its way was checked from where it stood. Joint 2 would have gone back first, by itself."""
    b, panel = bench(tmp_path, times=3, **params)

    def move_it(p):
        p.panel.set_arm("fr5", READY + [0, 2, 0, 0, 0, 0])
        p._keys.append((time.monotonic() + 0.2, "go"))

    person = Person(panel, [("of the FR5|will swing|second pose", move_it), ("", hold)])
    with pytest.raises(ConfigError, match="J2 of the FR5 was moved"):
        getattr(motion, name)(b, person)
    assert not b.moved and np.allclose(panel.arm("fr5"), READY + [0, 2, 0, 0, 0, 0])


def test_only_the_tested_joint_can_move(tmp_path, monkeypatch):
    b, panel = bench(tmp_path, joint=3, angle=6.0, times=1)
    seen = []

    def play(config, *_, **__):
        seen.append(config.motion.joints)
        raise ConfigError("enough")

    monkeypatch.setattr(motion, "play", play)
    for test in (motion.one_joint, motion.stopping):
        with pytest.raises(ConfigError, match="enough"):
            test(b, Person(panel, [("of the FR5|will swing", "go"), ("", lambda p: None)]))
    assert seen == [(3,), (3,)]


@pytest.mark.parametrize(
    "name", ["one_joint", "follow", "every_stop", "stopping", "repeatability", "record",
             "test_recording"]
)  # fmt: skip
def test_every_movement_says_first_how_fast_it_will_be(tmp_path, name):
    b, panel = bench(tmp_path, folder="cubes")
    run = getattr(motion, name, None) or getattr(data, name)

    class Careful(Person):
        def choose(self, title, text, *_, **__):
            self.texts.append(text)
            raise ConfigError("not today")

    person = Careful(panel, [])
    with pytest.raises(ConfigError, match="not today"):
        run(b, person)
    assert re.search(r"[\d.]+ degrees a second", person.texts[-1])


@pytest.mark.parametrize("wrong", [{"fr5_cable": 0}, {"fr5_stop": 2}], ids=["cable", "collision"])
def test_what_else_stops_the_fr5_is_no_emergency_stop(tmp_path, wrong):
    """The FR5 stands still then too, but nobody knows yet whether its emergency stop works."""
    b, panel = bench(tmp_path, speed=10)
    answers = iter(["other", "yes"])

    def again(p):
        p.panel["pedal"] = 0
        time.sleep(0.2)
        p.panel.set_arm("ur3", p.panel.arm("fr5"))
        p._keys.append((time.monotonic() + 0.2, "go"))

    def turning(p):
        hold(p)
        title, end = p.titles[-1], time.monotonic() + 15
        while time.monotonic() < end and (p.titles[-1] == title or "while joint 6" in p.titles[-1]):
            q = p.panel.arm("ur3")
            q[5] += 12 / 60
            p.panel.set_arm("ur3", q)
            time.sleep(1 / 60)

    def stop(p):
        put(**(wrong if p.titles.count(p.titles[-1]) == 1 else {"fr5_stop": 1}))(p)

    def judge(p):
        p._keys.append((time.monotonic() + 0.05, next(answers)))

    rules = [("^Next", again), ("Hold the pedal and turn", turning), ("^Press", stop),
             ("stand still now", judge)]  # fmt: skip
    person = Person(panel, rules)
    way = next(w for w in motion.WAYS if w[0] == "Emergency stop")
    config = replace(b.config, motion=replace(b.config.motion, joints=(6,)))
    assert motion._stop_once(b, person, config, *way[:4], []) == ""
    assert "Did you really" in person.texts[-1] and not person.results
    panel["fr5_cable"], panel["fr5_stop"] = 1, 0
    assert motion._stop_once(b, person, config, *way[:4], []) == "done"
    assert "Did you really" not in person.texts[-1] and person.status("Emergency stop") == "ok"


def test_the_picture_is_live_while_the_arms_are_lined_up(tmp_path):
    b, panel = bench(tmp_path)

    def look(p):
        assert p.checks == (motion.HOLD_NOW,)  # not with the second half of a double click
        for angle in (1, 5):
            p.panel.set_arm("ur3", READY + angle)
            time.sleep(0.4)
            seen.append(p.seen["ur3"][0])
        p.panel["fr5_cable"] = 0
        time.sleep(1)
        seen.append(p.seen["arms"]["fr5"])
        p._stop = True

    seen = []
    with contextlib.suppress(Stopped):
        motion._stop_once(b, Person(panel, [("^Next", look)]), b.config, *motion.WAYS[0][:4], [])
    assert seen[:2] == [pytest.approx(READY[0] + 1, abs=0.1), pytest.approx(READY[0] + 5, abs=0.1)]
    assert seen[2]["stale"] and "no new data" in seen[2]["problem"]


def test_an_fr5_that_is_lost_while_it_follows_is_shown_as_lost(tmp_path):
    b, panel = bench(tmp_path)
    with TeleopSession(b.config, enable_motion=True) as session:
        until(lambda: session.control.snapshot() is not None)
        now = session_live(b.config, session.control.snapshot(), 0.0)
        assert "arms" not in now
        panel["fr5_cable"] = 0
        time.sleep(1)
        lost = session_live(b.config, session.control.snapshot(), 0.0)
        assert lost["arms"]["fr5"]["stale"]


def test_a_stop_counts_in_the_rehearsal_only_if_the_ur3_was_moving(tmp_path):
    b, panel = bench(tmp_path)

    def steer(p):
        if p.titles.count(p.titles[-1]) > 1:  # the same instruction with a newer text
            return
        hold(p)
        for i in range(9):
            p.turn("ur3", READY + 1.5 * (i + 1), 0.25)
        time.sleep(0.6)  # it stands still
        p.panel["pedal"] = 0
        time.sleep(0.6)
        told.append((p.titles[-1], p.texts[-1], [r["name"] for r in p.results]))
        hold(p)  # the arm on the screen stands where the UR3 is
        for i in range(9):
            p.turn("ur3", READY + 1.5 * (8 - i), 0.25)
        p.panel["pedal"] = 0
        time.sleep(0.6)
        p._keys.append((time.monotonic(), "end"))

    told = []
    person = Person(panel, [("Hold the UR3", "go"), ("Hold the pedal and move", steer),
                            ("same way", "yes"), ("", lambda p: None)])  # fmt: skip
    safety.rehearsal(b, person)
    title, text, names = told[0]
    assert title.startswith("Release the pedal while") and "stood still" in text
    assert "Follows" in names and "Stops" not in names
    assert person.status("Stops") == "ok"


def test_follow(tmp_path):
    b, panel = bench(tmp_path, joint=6, speed=10.0)

    def steer(p):
        hold(p)
        for i in range(10):
            p.turn("ur3", READY + [0, 0, 0, 0, 0, i + 1], 0.2)
        p.panel["pedal"] = 0
        time.sleep(0.5)
        p._keys.append((time.monotonic(), "end"))

    person = Person(panel, [("copy the UR3", "go"), ("Hold the pedal", steer), ("same way", "yes")])
    assert motion.follow(b, person).status == "ok", person.results
    assert person.status("Other joints") == "ok"


def test_stopping_distance(tmp_path):
    b, panel = bench(tmp_path, joint=6, angle=20.0, speed=10.0, times=2)
    asked = []

    def swing(p):
        hold(p)
        asked.append(1)
        before, even = p.panel.arm("fr5")[5], 0
        for _ in range(400):
            time.sleep(0.05)
            now = p.panel.arm("fr5")[5]
            speed, before = abs(now - before) / 0.05, now
            even = even + 1 if speed > 9 else 0
            # The first time much too early, which must not count.
            if even > 5 or (len(asked) == 1 and 1 < speed < 6):
                break
        p.panel["pedal"] = 0

    person = Person(panel, [("Joint 6 will", "go"), ("Hold the pedal, and", swing)])
    verdict = motion.stopping(b, person)
    assert verdict.status == "ok", person.results
    assert len(asked) == 3 and len(verdict.data["stops"]) == 2
    for stop in verdict.data["stops"]:
        assert 8.7 < stop["speed"] < 11 and 0.1 < stop["seconds"] < 0.6 and 0.3 < stop["deg"] < 4
    assert verdict.data["tested"] == {6: 10.0}


def test_a_stop_counts_only_for_the_speed_that_it_was_measured_at(tmp_path):
    """The arm is stretched, so its tool is at its own limit while J1 turns slowly. Bent, J1 may
    turn at full speed, and then the way to a standstill is longer."""
    b, panel = bench(tmp_path, joint=1, angle=30.0, speed=60.0, times=1)
    b.config = replace(
        b.config,
        motion=replace(b.config.motion, max_speed_deg_s=60.0, max_accel_deg_s2=150.0,
                       fault_decel_deg_s2=300.0),
    )  # fmt: skip
    fast = 0.9 * motion._swing(b.config, READY, 1, 30.0)[1]

    def swing(p):
        hold(p)
        before, even = p.panel.arm("fr5")[0], 0
        for _ in range(400):
            time.sleep(0.05)
            now = p.panel.arm("fr5")[0]
            speed, before = abs(now - before) / 0.05, now
            even = even + 1 if speed > fast else 0
            if even > 5:
                break
        p.panel["pedal"] = 0

    person = Person(panel, [("Joint 1 will", "go"), ("Hold the pedal, and", swing)])
    verdict = motion.stopping(b, person)
    assert verdict.status == "ok", person.results
    assert verdict.data["stops"][0]["speed"] <= verdict.data["tested"][1] < 40
    assert "bend the arm" in person.text("Counts for")


def test_a_swing_that_cannot_reach_its_speed_is_refused(tmp_path):
    b, panel = bench(tmp_path, joint=6, angle=3.0, speed=10.0, times=2)
    with pytest.raises(ConfigError, match=r"too short to reach 9.7 deg/s. Swing by at least"):
        motion.stopping(b, Person(panel, []))


def test_repeatability(tmp_path):
    b, panel = bench(tmp_path, times=3, angle=3.0, speed=20.0, joint=0)
    b.config = load_faster(b.config)
    person = Person(panel, [("second pose", "go"), ("Hold the pedal until", hold)])
    verdict = motion.repeatability(b, person)
    assert verdict.status == "ok", person.results
    assert person.text("Rounds") == "3 of 3"
    assert len(verdict.data["poses"]["A"]["off_mm"]) == 3
    assert verdict.data["poses"]["B"]["rp_mm"] < 0.05


def load_faster(config):
    from dataclasses import replace

    return replace(config, motion=replace(config.motion, max_speed_deg_s=20.0))


def test_repeatability_after_iso_9283():
    # Four arrivals, each 1 mm from their middle: no spread of that distance, so RP is 1.
    points = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    assert motion.pose_repeatability(points) == pytest.approx(1)
    # The formula written out for uneven ones.
    points = np.random.default_rng(1).normal(0, 0.02, (30, 3))
    away = np.sqrt(((points - points.mean(0)) ** 2).sum(1))
    s = np.sqrt(((away - away.mean()) ** 2).sum() / 29)
    assert motion.pose_repeatability(points) == pytest.approx(away.mean() + 3 * s)


def test_gripper(tmp_path):
    b, panel = bench(tmp_path, times=2)
    person = Person(panel, [("will close and open", "go"), ("Closing|Opening", lambda p: None),
                            ("Did it close", "yes")])  # fmt: skip
    assert motion.gripper(b, person).status == "ok", person.results
    assert "0.4" in person.text("Closing") or "0.5" in person.text("Closing")


def test_a_part_that_was_skipped_does_not_count():
    """The whole list: whatever a test must show has to be there before it counts."""
    talk = Person(None, [])
    for test in tests.TESTS:
        if not test.must:
            continue
        config = load_config(None, REAL)
        b = setup.Bench(config, {})
        talk.results = [{"name": n, "status": "ok", "text": ""} for n in test.must]
        assert tests.completed(test, b, talk, talk.verdict()).status == "ok"
        for i, name in enumerate(test.must):
            lines = [{"name": n, "status": "ok", "text": ""} for n in test.must]
            for part in (lines[:i] + lines[i + 1 :], [*lines, {**lines[i], "status": "skip"}]):
                talk.results = [x for x in part if x["name"] != name or x["status"] == "skip"]
                verdict = tests.completed(test, b, talk, talk.verdict())
                assert verdict.status == "skip"
                assert name in verdict.summary or len(test.must) == 1, test.name


def test_what_a_movement_counts_for(config):
    from vla_fr5.motion_log import Motion

    def seen(moved, fastest, tool=0.0):
        by_joint = np.eye(6)[0] * tool  # joint 1 swings the whole arm
        m = Motion(np.array(moved, float), np.array(fastest, float), tool, by_joint,
                   *[None] * 3, 0, 0, False)  # fmt: skip
        return motion.covered(config, m, list(range(6)))

    limit = config.motion.max_speed_deg_s
    assert seen([0] * 6, [0] * 6) == {}
    # Joint 2 hardly turned, and joint 3 turned slowly.
    found = seen([20, 1, 20, 20, 20, 20], [limit, limit, limit / 4, limit, limit, limit * 0.9])
    assert set(found) == {1, 3, 4, 5, 6} and found[1] == found[6] == limit
    assert found[3] == pytest.approx(limit / 4 / motion.REACHED)
    # The tool was at its own limit, so joint 1 cannot get faster in this pose. That says nothing
    # about the others, which only turned slowly.
    found = seen([20] * 6, [2] * 6, config.motion.max_tool_speed_mm_s)
    assert found[1] == limit
    assert [found[j] for j in range(2, 7)] == [pytest.approx(2 / motion.REACHED)] * 5


# --- the path and the rules -----------------------------------------------------------------------


def test_a_swing_keeps_its_speed():
    path = motion.swinging(READY, 20 * np.eye(6)[5], 10, 30, 2)
    v = np.diff(path.episode.action[:, 5]) * 50
    assert np.abs(v).max() <= 10.001 and np.abs(np.diff(v) * 50).max() < 31
    assert (np.abs(v) > 9.99).mean() > 0.6
    with pytest.raises(ValueError, match="too short"):
        motion.swinging(READY, np.eye(6)[5], 10, 30, 2)


def test_a_path_never_breaks_its_speed_and_acceleration():
    for angle, speed in ((1, 5), (10, 10), (60, 60)):
        path = back_and_forth(READY, angle * np.eye(6)[2], speed, 50, 2)
        q = path.episode.action[:, 2]
        v = np.diff(q) * 50
        assert np.abs(v).max() <= speed * 1.001
        assert np.abs(np.diff(v) * 50).max() <= 50
        assert [name for name, _, _ in path.rests] == ["A", "B", "A", "B", "A"]
        for name, a, z in path.rests:
            rest = q[round(a * 50) : round(z * 50) + 1]
            assert np.allclose(rest, 90 + (angle if name == "B" else 0))
    assert travel_s(0.01, 60, 50) == 0.2


REAL = ("leader.ip=192.0.2.10", "follower.ip=192.0.2.11")


@pytest.mark.parametrize("name", [t.name for t in tests.TESTS if t.moves])
def test_no_test_can_move_the_real_fr5(tmp_path, name):
    """Phase 4 is not approved. And without --enable-motion, not even the lock is asked."""
    params = tests.read_params(
        tests.BY_NAME[name],
        {"folder": "x", "results": "x", "episode": 0},
    )
    b = setup.Bench(load_config(None, REAL), params, motion=True, history=History(tmp_path / "h"))
    with pytest.raises(ConfigError, match="locked until Phase 4"):
        tests.run(name, b, Person(None, []))
    b.motion = False
    with pytest.raises(ConfigError, match="--enable-motion"):
        tests.run(name, b, Person(None, []))


def test_a_pedal_on_the_screen_never_moves_a_real_fr5(tmp_path, monkeypatch):
    """Not even once phase 4 is approved."""
    from vla_fr5 import drivers
    from vla_fr5.practice import new_panel
    from vla_fr5.process import ControlProcess

    config = with_screen_pedal(load_config(None, REAL), new_panel(tmp_path).path)
    monkeypatch.setattr(drivers, "check_motion_lock", lambda *_: None)
    with pytest.raises(ConfigError, match=r"inputs.hold.driver is a mock"):
        ControlProcess(config, enable_motion=True)


def test_values_from_the_page_are_checked():
    test = tests.BY_NAME["one_joint"]
    good = tests.read_params(test, {"joint": "3", "angle": "7", "other": "x"})
    assert good == {"joint": 3, "angle": 7.0, "speed": 5.0, "times": 2.0}
    for bad in ({"joint": 7}, {"angle": 400}, {"speed": "fast"}, {"speed": "nan"}):
        with pytest.raises(ConfigError):
            tests.read_params(test, bad)
    with pytest.raises(ConfigError, match="still empty"):
        tests.read_params(tests.BY_NAME["record"], {})


def test_the_panel_is_shared(tmp_path):
    from vla_fr5.practice import new_panel

    a = new_panel(tmp_path)
    b = Panel(a.path)
    b.set_arm("ur3", READY + 1)
    b["pedal"] = 1
    assert np.array_equal(a.arm("ur3"), READY + 1) and a["pedal"] == 1
    assert a.all()["fr5_cable"] == 1


def test_the_page_says_that_the_fr5_must_be_enabled_again(tmp_path, monkeypatch):
    """After an emergency stop. Otherwise the test would wait for ever without a word."""
    from vla_fr5.practice import PracticeFollower

    b, panel = bench(tmp_path)
    enabled = []
    read = PracticeFollower.read
    monkeypatch.setattr(
        PracticeFollower, "read", lambda self: replace(read(self), ready=bool(enabled))
    )
    texts = []

    class Reader(Person):
        def now(self, title, text="", buttons=None, checks=()):
            texts.append(text)
            if "not enabled" in text:
                enabled.append(True)

    motion._wait_until_both_run(b, Reader(panel, [], 20), "Release the emergency stop")
    assert "Enable it on its pendant" in texts[-2]
