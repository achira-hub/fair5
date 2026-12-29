"""The loop with mocks and a made-up clock: servo mode always ends, whatever goes wrong."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from vla_fr5.controller import Reason, State
from vla_fr5.dry_run import DryRunFollower
from vla_fr5.interfaces import ButtonSample, DriverError
from vla_fr5.loop import ControlLoop
from vla_fr5.mocks import MockFollower, MockLeader
from vla_fr5.process import HoldInput


class Bench:
    def __init__(self, config, dry_run=False):
        self.now = 1000.0
        clock = lambda: self.now  # noqa: E731
        self.leader = MockLeader(wave_deg=4, clock=clock)
        self.robot = MockFollower(clock=clock)
        self.snapshots: list[dict] = []
        self.events: dict[int, object] = {}
        self.hold_from, self.end_at = 5, 400
        for device in (self.leader, self.robot):
            device.connect()
        self.loop = ControlLoop(
            config,
            self.leader,
            DryRunFollower(self.robot) if dry_run else self.robot,
            read_hold=lambda _: self.cycle >= self.hold_from,
            publish=lambda **s: self.snapshots.append(s),
            dry_run=dry_run,
            clock=clock,
            wait=self._wait,
        )

    @property
    def cycle(self) -> int:
        return len(self.snapshots)

    def _wait(self, due):
        self.now = max(self.now, due)
        if self.cycle in self.events:
            self.events.pop(self.cycle)()

    def run(self):
        self.loop.run(should_stop=lambda: self.cycle >= self.end_at)
        return self.snapshots[-1]


@pytest.fixture
def bench(config):
    return Bench(config)


def set_later(bench, cycle, target, name, value):
    bench.events[cycle] = lambda: setattr(target, name, value)


def test_normal_run_ends_servo_mode_once_without_an_emergency_stop(bench):
    last = bench.run()
    assert bench.robot.calls == ["connect", "servo_start", "servo_end"]
    assert last["state"] == State.IDLE and last["reason"] == Reason.SHUTDOWN
    assert len(bench.robot.sent) > 390


def test_commands_are_sent_every_8_ms(bench):
    bench.run()
    times = np.array([t for t, _ in bench.robot.sent])
    np.testing.assert_allclose(np.diff(times), 0.008, atol=1e-9)


def test_the_second_command_comes_in_time(bench, monkeypatch):
    """The FR5 counts from the first one. Writing it down may take a moment, and then the second one
    came late, and the FR5 jerked."""
    send, times = bench.robot.servo_send, []

    def slowly_after_the_first(q):
        times.append(bench.now)
        send(q)

    monkeypatch.setattr(bench.robot, "servo_send", slowly_after_the_first)
    report = bench.loop._report

    def slow_report(*args):
        report(*args)
        bench.now += 0.004 * (len(times) == 1)

    monkeypatch.setattr(bench.loop, "_report", slow_report)
    bench.run()
    assert len(times) > 3 and times[1] - times[0] == pytest.approx(0.008, abs=1e-6)


def test_dry_run_never_reaches_the_robot(config):
    bench = Bench(config, dry_run=True)
    start = bench.robot.q_deg.copy()
    bench.run()
    assert bench.robot.calls == ["connect"]
    assert bench.robot.sent == []
    np.testing.assert_array_equal(bench.robot.q_deg, start)
    moved = np.array([s["follower_deg"] for s in bench.snapshots])
    assert np.ptp(moved, axis=0).max() > 1  # the pretend FR5 did follow


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        ("send_error", DriverError("SDK error"), Reason.FOLLOWER_ERROR),
        ("read_error", DriverError("socket closed"), Reason.FOLLOWER_ERROR),
        ("read_error", ValueError("anything at all"), Reason.FOLLOWER_ERROR),
        ("frozen", True, Reason.FOLLOWER_STALE),
        ("stuck", True, Reason.TRACKING),
        ("status", {"collision": True}, Reason.FOLLOWER_FAULT),
        ("status", {"ready": False}, Reason.FOLLOWER_NOT_READY),
    ],
)
def test_follower_trouble_leaves_servo_mode_and_stops(config, name, value, reason):
    bench = Bench(config)
    bench.leader.wave_deg = 20
    set_later(bench, 100, bench.robot, name, value)
    last = bench.run()
    assert last["state"] == State.FAULT and last["reason"] == reason
    assert bench.robot.calls == ["connect", "servo_start", "stop", "servo_end"]
    assert not bench.robot.in_servo


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        ("frozen", True, Reason.LEADER_STALE),
        ("error", OSError("cable out"), Reason.LEADER_FAULT),
        ("ok", False, Reason.LEADER_FAULT),
    ],
)
def test_leader_trouble_slows_down_and_leaves_servo_mode(bench, name, value, reason):
    set_later(bench, 100, bench.leader, name, value)
    last = bench.run()
    assert last["state"] == State.FAULT and last["reason"] == reason
    assert bench.robot.calls == ["connect", "servo_start", "servo_end"]


def test_an_unexpected_error_still_leaves_servo_mode(bench):
    def explode():
        raise KeyboardInterrupt

    bench.events[100] = explode
    with pytest.raises(KeyboardInterrupt):
        bench.run()
    assert bench.robot.calls == ["connect", "servo_start", "stop", "servo_end"]


def test_failed_servo_start_is_followed_by_servo_end(bench, monkeypatch):
    def fail():
        raise DriverError("refused")

    monkeypatch.setattr(bench.robot, "servo_start", fail)
    assert bench.run()["reason"] == Reason.FOLLOWER_ERROR
    assert bench.robot.calls == ["connect", "stop", "servo_end"]


def test_the_way_out_of_servo_mode_is_repeated_until_the_fr5_confirms_it(bench, monkeypatch):
    end, tries = bench.robot.servo_end, []

    def refuses():
        tries.append(bench.now)
        if len(tries) < 4:
            raise DriverError("not now")
        end()

    monkeypatch.setattr(bench.robot, "servo_end", refuses)
    set_later(bench, 100, bench.robot, "status", {"collision": True})
    last = bench.run()
    assert last["state"] == State.FAULT
    assert len(tries) == 4 and not bench.robot.in_servo and not bench.loop.leaving
    assert np.diff(tries).min() > 0.4  # it does not flood the FR5
    assert bench.robot.calls.count("stop") == 4  # only the stop command clears its queue


def test_an_fr5_that_never_confirms_is_reported_and_stays_locked(bench, monkeypatch):
    def refuses():
        raise DriverError("never")

    monkeypatch.setattr(bench.robot, "servo_end", refuses)
    set_later(bench, 100, bench.robot, "status", {"collision": True})
    bench.events[150] = lambda: bench.robot.status.clear()
    bench.loop.run(lambda: bench.cycle >= bench.end_at, should_reset=lambda: bench.cycle > 200)
    assert bench.loop.leaving
    assert bench.snapshots[-1]["state"] == State.FAULT  # a reset must not hide it


def test_the_stop_comes_before_anything_is_written_down(bench, monkeypatch):
    """Writing waits if the terminal is paused. The FR5 must have its stop command by then."""
    seen = []
    write = lambda *_, **__: seen.append(bench.robot.calls[:])  # noqa: E731
    monkeypatch.setattr("vla_fr5.loop.log.error", write)
    bench.events[100] = lambda: setattr(bench.robot, "send_error", DriverError("SDK error"))
    bench.run()
    assert seen and all(calls[-2:] == ["stop", "servo_end"] for calls in seen)


def test_a_failed_servo_end_leaves_no_way_to_start_again(bench, monkeypatch):
    """`in_servo` of the FR5 is unknown then."""
    failures = [DriverError("first"), DriverError("second")]
    end = bench.robot.servo_end

    def sometimes():
        if failures:
            raise failures.pop()
        end()

    monkeypatch.setattr(bench.robot, "servo_end", sometimes)
    bench.loop._read_hold = lambda _: 5 <= bench.cycle < 100 or bench.cycle > 130
    bench.run()
    starts = [i for i, call in enumerate(bench.robot.calls) if call == "servo_start"]
    assert len(starts) == 1  # the fault stays until somebody resets it


def test_long_pause_is_a_fault_and_causes_no_burst_of_commands(bench):
    bench.events[100] = lambda: setattr(bench, "now", bench.now + 0.2)
    assert bench.run()["reason"] == Reason.DEADLINE
    times = np.array([t for t, _ in bench.robot.sent])
    assert np.diff(times).min() > 0.0079


def test_snapshot_holds_only_commands_that_were_really_sent(bench):
    bench.events[100] = lambda: setattr(bench.robot, "send_error", DriverError("SDK error"))
    bench.run()
    assert not any(s["command_valid"] for s in bench.snapshots[: bench.hold_from])
    np.testing.assert_array_equal(bench.snapshots[-1]["command_deg"], bench.robot.sent[-1][1])


def test_state_and_action_are_never_the_same_reading(bench):
    bench.run()
    pairs = [s for s in bench.snapshots if s["servo_on"]][20:200]
    gaps = [np.abs(s["command_deg"] - s["follower_deg"]).max() for s in pairs]
    assert np.median(gaps) > 0.01  # the FR5 trails its command, as it will in the real data


# --- a computer that hangs or sleeps ------------------------------------------------------------


def sent_after(bench, cycle: int, monkeypatch) -> list:
    """What was sent from this cycle on."""
    send, sent = bench.robot.servo_send, []

    def note(q):
        sent.append((bench.cycle, q))
        send(q)

    monkeypatch.setattr(bench.robot, "servo_send", note)
    bench.run()
    assert any(at < cycle for at, _ in sent)
    return [q for at, q in sent if at >= cycle]


def test_a_position_is_not_sent_after_the_computer_hung_in_the_middle_of_a_cycle(
    bench, monkeypatch
):
    """The robots were read and the clock was looked at. Then it hangs, and somebody moves the FR5
    with its pendant."""
    step = bench.loop.controller.step

    def slow_step(*args):
        out = step(*args)
        if bench.cycle == 100:
            bench.now += 60
        return out

    monkeypatch.setattr(bench.loop.controller, "step", slow_step)
    assert sent_after(bench, 100, monkeypatch) == []
    assert bench.snapshots[100]["reason"] is Reason.DEADLINE
    assert bench.robot.calls[-2:] == ["stop", "servo_end"]


@pytest.mark.parametrize("moment", ["before the cycle", "in the middle of the cycle"])
def test_nothing_is_sent_after_the_computer_slept(bench, monkeypatch, moment):
    """Its usual clock stood still, so nothing looks late or old."""
    asleep = iter([0.0] * 1000)
    calls = {"before the cycle": 1, "in the middle of the cycle": 2}[moment]
    asked = {}

    def slept():
        asked[bench.cycle] = asked.get(bench.cycle, 0) + 1
        return 30.0 if (bench.cycle, asked[bench.cycle]) == (100, calls) else next(asleep)

    monkeypatch.setattr(bench.loop, "_slept", slept)
    assert sent_after(bench, 100, monkeypatch) == []
    assert bench.snapshots[100]["reason"] is Reason.SLEPT
    assert bench.robot.calls[-2:] == ["stop", "servo_end"]


def test_sleep_is_a_fault_also_while_nothing_moves(bench, monkeypatch):
    """Otherwise a pedal that is pressed at once would start from an old position."""
    bench.hold_from, bench.end_at = 20, 60
    monkeypatch.setattr(bench.loop, "_slept", lambda: 30.0 if bench.cycle == 19 else 0.0)
    assert bench.run()["reason"] is Reason.SLEPT
    assert "servo_start" not in bench.robot.calls


def test_the_fr5_was_moved_while_it_entered_servo_mode(bench, monkeypatch):
    start = bench.robot.servo_start

    def slow_start(period_s):
        bench.now += 5
        bench.robot.q_deg = bench.robot.q_deg + [0, 0, 0, 0, 0, 3.0]
        start(period_s)

    monkeypatch.setattr(bench.robot, "servo_start", slow_start)
    assert sent_after_start(bench, monkeypatch) == []
    assert bench.snapshots[-1]["reason"] is Reason.TRACKING


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"emergency_stop": True}, Reason.FOLLOWER_FAULT),
        ({"fault_main": 1}, Reason.FOLLOWER_FAULT),
        ({"ready": False}, Reason.FOLLOWER_NOT_READY),
        ({"queue_len": 1}, Reason.QUEUE),
        ({"t": 1e9}, Reason.FOLLOWER_STALE),
        ({"t": float("nan")}, Reason.FOLLOWER_STALE),
        ({"q_deg": np.full(6, np.nan)}, Reason.FOLLOWER_FAULT),
    ],
)
def test_something_happens_while_the_fr5_enters_servo_mode(bench, monkeypatch, change, reason):
    """Entering can take seconds. Nothing may be sent to an FR5 that was stopped meanwhile."""
    start, read = bench.robot.servo_start, bench.robot.read
    began = []
    monkeypatch.setattr(bench.robot, "servo_start", lambda period_s: began.append(start(period_s)))
    monkeypatch.setattr(bench.robot, "read", lambda: replace(read(), **change) if began else read())
    assert sent_after_start(bench, monkeypatch) == []
    first = next(s for s in bench.snapshots if s["state"] is State.FAULT)
    assert first["reason"] is reason
    assert bench.robot.calls[1:4] == ["servo_start", "stop", "servo_end"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda b: setattr(b.loop, "_read_hold", lambda _: False), Reason.RELEASED),
        (lambda b: setattr(b, "end_at", 0), Reason.SHUTDOWN),
        (lambda b: setattr(b.leader, "wanted", False), Reason.NOT_WANTED),
    ],
)
def test_nobody_wants_to_move_any_more_when_servo_mode_is_ready(bench, monkeypatch, change, reason):
    """The foot may leave the pedal while the FR5 takes its time. The arm has sagged a little, so
    even the first position, where it stood before, would move it."""
    start, read = bench.robot.servo_start, bench.leader.read
    bench.leader.wanted, bench.end_at = True, 60
    monkeypatch.setattr(bench.leader, "read", lambda: replace(read(), wanted=bench.leader.wanted))

    def slow_start(period_s):
        start(period_s)
        bench.now += 0.3
        bench.robot.q_deg = bench.robot.q_deg + [0, 0.4, 0, 0, 0, 0]
        bench.robot._goal = bench.robot.q_deg.copy()
        change(bench)

    monkeypatch.setattr(bench.robot, "servo_start", slow_start)
    assert sent_after_start(bench, monkeypatch) == []
    assert bench.robot.calls == ["connect", "servo_start", "servo_end"]
    last = bench.snapshots[-1]
    assert last["state"] is State.IDLE and last["reason"] is reason  # no fault: it may try again


def test_what_the_fr5_follows_is_lost_while_it_enters_servo_mode(bench, monkeypatch):
    start = bench.robot.servo_start

    def slow_start(period_s):
        start(period_s)
        bench.leader.read()
        bench.leader.frozen = True
        bench.now += 0.3

    monkeypatch.setattr(bench.robot, "servo_start", slow_start)
    assert sent_after_start(bench, monkeypatch) == []
    assert bench.snapshots[-1]["reason"] is Reason.LEADER_STALE


@pytest.mark.parametrize(
    ("hand_deg", "reason"),
    [(2.9, Reason.SHUTDOWN), (3.1, Reason.MISALIGNED), (12.0, Reason.MISALIGNED)],
)
def test_the_hand_goes_on_while_the_fr5_enters_servo_mode(bench, monkeypatch, hand_deg, reason):
    """The arms were lined up at the press. The FR5 may close at most 3 degrees by itself."""
    start = bench.robot.servo_start
    bench.leader.wave_deg = 0

    def slow_start(period_s):
        start(period_s)
        bench.now += 0.3
        bench.leader.pose_deg[0] += hand_deg

    monkeypatch.setattr(bench.robot, "servo_start", slow_start)
    last = bench.run()
    assert last["state"] is State.IDLE and last["reason"] is reason
    assert bool(bench.robot.sent) is (reason is Reason.SHUTDOWN)
    assert bench.robot.calls == ["connect", "servo_start", "servo_end"]  # and no second try
    assert last["target_deg"][0] - last["follower_deg"][0] == pytest.approx(
        0 if bench.robot.sent else hand_deg, abs=0.05
    )


def test_the_tool_would_leave_the_joint_limits_when_servo_mode_is_ready(bench, monkeypatch):
    start = bench.robot.servo_start
    bench.leader.wave_deg = 0
    limits = bench.loop.controller.limits

    def slow_start(period_s):
        start(period_s)
        limits.high[0] = bench.robot.q_deg[0] - 1

    monkeypatch.setattr(bench.robot, "servo_start", slow_start)
    assert sent_after_start(bench, monkeypatch) == []
    assert bench.snapshots[-1]["reason"] is Reason.TARGET_OUTSIDE


# --- the foot, with the real reader of the pedal between it and the loop


class Foot:
    """Gives the readings of a pedal to `HoldInput` at moments that the test chooses."""

    def __init__(self, bench, monkeypatch):
        self.bench, self._sample = bench, None
        monkeypatch.setattr("time.monotonic", lambda: bench.now)
        bench.loop._slept = lambda: 0.0  # it compares the clock with another one
        self.hold = HoldInput(SimpleNamespace(read=lambda: self._sample), max_age_s=0.1)
        self.moves = lambda now: self.reads(now, bench.cycle >= 5)
        bench.loop._read_hold = self._look

    def reads(self, t, pressed):
        self._sample = ButtonSample(pressed, t)
        self.hold._read()

    def _look(self, now):
        self.moves(now)
        return self.hold.held(now)


@pytest.mark.parametrize("what", ["short release", "old press after a release", "steady release"])
def test_no_release_is_ever_missed(bench, monkeypatch, what):
    """The loop looks every 8 ms, and the pedal is read every 5 ms. Once the foot was up, the FR5
    stops and waits for a new press, whatever the pedal says next."""
    foot = Foot(bench, monkeypatch)

    def moves(now):
        if bench.cycle < 40:
            foot.reads(now, bench.cycle >= 5)
        elif what == "short release":
            if bench.cycle == 40:
                foot.reads(now - 0.005, False)
            foot.reads(now, True)
        else:
            foot.reads(now, False)
            if what == "old press after a release":
                foot.reads(now - 0.03, True)

    foot.moves = moves
    last = bench.run()
    assert last["state"] is State.IDLE and last["reason"] is Reason.RELEASED
    assert bench.robot.calls == ["connect", "servo_start", "servo_end"]
    assert len(bench.robot.sent) < 80


def test_a_new_press_after_a_short_release_goes_on(bench, monkeypatch):
    foot = Foot(bench, monkeypatch)
    foot.moves = lambda now: foot.reads(now, not (bench.cycle < 5 or 40 <= bench.cycle < 120))
    bench.run()
    assert bench.robot.calls.count("servo_start") == 2


@pytest.mark.parametrize("back", [True, False])
def test_a_pedal_that_was_silent_while_servo_mode_began_needs_a_new_press(bench, monkeypatch, back):
    foot, start = Foot(bench, monkeypatch), bench.robot.servo_start

    def slow_start(period_s):
        start(period_s)
        bench.now += 0.3
        foot.reads(bench.now, back)
        foot.moves = lambda now: foot.reads(now, back)

    monkeypatch.setattr(bench.robot, "servo_start", slow_start)
    assert sent_after_start(bench, monkeypatch) == []
    assert bench.robot.calls == ["connect", "servo_start", "servo_end"]
    assert bench.snapshots[-1]["state"] is State.IDLE


def test_a_program_that_no_longer_looks_stops_the_fr5(bench):
    """It would not notice a fault, Ctrl+C or `kill` either."""
    bench.loop._watched = lambda now: not 100 <= bench.cycle < 200
    last = bench.run()
    assert last["reason"] is Reason.NOT_WATCHED and last["state"] is State.IDLE
    assert bench.robot.calls == ["connect", "servo_start", "servo_end"]  # and needs a new press
    assert 90 < len(bench.robot.sent) < 150


def test_nobody_looks_when_servo_mode_is_ready(bench, monkeypatch):
    start = bench.robot.servo_start

    def slow_start(period_s):
        start(period_s)
        bench.loop._watched = lambda now: False

    monkeypatch.setattr(bench.robot, "servo_start", slow_start)
    assert sent_after_start(bench, monkeypatch) == []
    assert bench.snapshots[-1]["reason"] is Reason.NOT_WATCHED


def sent_after_start(bench, monkeypatch) -> list:
    sent = []
    monkeypatch.setattr(bench.robot, "servo_send", sent.append)
    bench.run()
    assert "servo_start" in bench.robot.calls
    return sent


def test_hanging_while_the_robots_are_read_is_not_blamed_on_the_ur3(bench, monkeypatch):
    read = bench.robot.read

    def slow_read():
        sample = read()
        bench.now += 0.2 * (bench.cycle == 100)
        return sample

    monkeypatch.setattr(bench.robot, "read", slow_read)
    bench.run()
    assert bench.snapshots[100]["reason"] is Reason.DEADLINE


def test_the_watch_sees_sleep_and_nothing_else(monkeypatch):
    from vla_fr5 import clocks

    now = {"usual": 50.0, "always": 900.0}
    monkeypatch.setattr(clocks.time, "monotonic", lambda: now["usual"])
    monkeypatch.setattr(clocks.time, "clock_gettime", lambda _: now["always"])
    watch = clocks.SleepWatch()
    for name in now:
        now[name] += 3.0  # a busy computer, but awake
    assert watch.slept() == 0
    now["always"] += 40.0
    assert watch.slept() == pytest.approx(40)
    assert watch.slept() == 0


def test_the_watch_works_with_the_clocks_of_this_computer():
    from vla_fr5.clocks import SleepWatch

    watch = SleepWatch()
    assert max(watch.slept() for _ in range(20_000)) < 0.001
