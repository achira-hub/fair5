import numpy as np
import pytest

from vla_fr5.trajectory import LowPass, MotionLimiter

DT = 0.008


def travel(limiter, targets):
    return np.array([limiter.follow(t) for t in targets])


@pytest.mark.parametrize(("speed", "accel"), [(10, 50), (60, 300), (60, 20), (1, 300)])
def test_random_targets_never_break_speed_or_acceleration(speed, accel):
    rng = np.random.default_rng(0)
    limiter = MotionLimiter(speed, accel, DT)
    limiter.reset(np.zeros(6))
    targets = np.repeat(rng.uniform(-40, 40, (60, 6)), rng.integers(1, 80, 60), axis=0)
    q = np.vstack([np.zeros((1, 6)), travel(limiter, targets)])
    v = np.diff(q, axis=0) / DT
    assert np.abs(v).max() <= speed + 1e-6
    assert np.abs(np.diff(v, axis=0)).max() <= accel * DT + 1e-6
    # Braking always ends inside the range of the targets, so joint limits hold too.
    assert np.abs(q).max() <= 40 + 1e-9


def test_reaches_a_fixed_target_exactly_without_overshoot():
    limiter = MotionLimiter(60, 300, DT)
    limiter.reset(np.zeros(6))
    target = np.array([0.001, 0.5, 5, -5, 33.3, -90])
    q = travel(limiter, [target] * 400)
    np.testing.assert_allclose(q[-1], target, atol=1e-9)
    assert (np.abs(q) <= np.abs(target) + 1e-9).all()


@pytest.mark.parametrize("wall", [np.inf, 6.0])
@pytest.mark.parametrize("decel", [300, 450])
def test_the_braking_path_is_the_way_that_braking_really_takes(wall, decel):
    """Also when one joint is close to its limit and must brake harder than the others."""
    limiter = MotionLimiter(60, 300, DT, -wall, wall)
    limiter.reset(np.zeros(6))
    travel(limiter, [np.array([90, -90, 5, 1, 0, 40]).clip(-wall, wall)] * 18)
    path = limiter.braking_path(decel)
    really, speeds = [limiter.position], [limiter.velocity]
    while not limiter.stopped:
        really.append(limiter.brake(decel))
        speeds.append(limiter.velocity)
    np.testing.assert_allclose(really[: len(path)], path, atol=1e-9)
    np.testing.assert_allclose(really[-1], path[-1], atol=1e-9)
    assert np.abs(path).max() <= wall and 3 < len(path) < 60
    assert np.abs(np.diff(speeds, axis=0)).max() <= decel * DT + 1e-9


def test_while_braking_all_joints_keep_their_proportions():
    """Otherwise the tool leaves its path, and may even become faster."""
    limiter = MotionLimiter(60, 300, DT)
    limiter.reset(np.zeros(6))
    travel(limiter, [np.array([90, -90, 5, 1, 0, 40])] * 20)
    before = limiter.velocity.copy()
    limiter.brake(300)
    limiter.brake(300)
    share = limiter.velocity[before != 0] / before[before != 0]
    np.testing.assert_allclose(share, share[0])
    limiter.halt()
    assert limiter.stopped and len(limiter.braking_path(300)) == 1


def test_low_pass_settles_without_overshoot_and_can_be_off():
    smooth = LowPass(5, DT)
    smooth.reset(np.zeros(6))
    q = np.array([smooth.update(np.ones(6)) for _ in range(200)])
    assert (np.diff(q[:, 0]) >= 0).all() and q[-1, 0] <= 1
    assert q[-1, 0] == pytest.approx(1, abs=1e-3)
    off = LowPass(0, DT)
    off.reset(np.zeros(6))
    np.testing.assert_allclose(off.update(np.ones(6)), 1)
