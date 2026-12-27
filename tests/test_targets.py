import multiprocessing as mp

import numpy as np
import pytest

from vla_fr5.shared import SharedRecord
from vla_fr5.targets import TARGET, TargetLeader


@pytest.fixture
def world():
    now = [10.0]
    record = SharedRecord(mp.get_context("spawn"), TARGET)
    leader = TargetLeader(record, 0.1, clock=lambda: now[0])

    def give(value, ok=True, go=True):
        record.write(t=now[0], q_rad=np.full(6, value), ok=ok, go=go)

    return now, give, leader


def test_it_glides_evenly_from_one_target_to_the_next(world):
    now, give, leader = world
    give(1.0)
    assert leader.read().q_rad == pytest.approx(np.full(6, 1.0))  # nothing to glide from
    now[0] = 10.2
    give(2.0)
    values = []
    for t in (10.2, 10.225, 10.25, 10.3, 10.4):
        now[0] = t
        values.append(leader.read().q_rad[3])
    assert values == pytest.approx([1.0, 1.25, 1.5, 2.0, 2.0])


def test_a_target_that_comes_early_does_not_make_it_jump(world):
    now, give, leader = world
    give(0.0)
    leader.read()
    now[0] += 0.2
    give(1.0)
    leader.read()
    now[0] += 0.05
    give(-1.0)
    assert leader.read().q_rad[0] == pytest.approx(0.5)
    now[0] += 0.05
    assert leader.read().q_rad[0] == pytest.approx(-0.25)


def test_its_age_is_the_age_of_the_target(world):
    now, give, leader = world
    assert not np.isfinite(leader.read().q_rad).any()  # so the FR5 cannot start
    assert leader.read().t == -np.inf
    give(1.0)
    now[0] += 5
    assert leader.read().t == 10.0


def test_it_passes_on_whether_motion_is_wanted(world):
    now, give, leader = world
    assert not leader.read().wanted  # nobody has asked for anything yet
    give(1.0)
    assert leader.read().wanted
    now[0] += 0.01
    give(1.0, go=False)
    assert not leader.read().wanted


def test_it_passes_on_that_the_model_failed(world):
    now, give, leader = world
    give(1.0)
    assert leader.read().ok
    now[0] += 0.01
    give(1.0, ok=False)
    assert not leader.read().ok
