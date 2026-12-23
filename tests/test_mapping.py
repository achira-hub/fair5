import math

import numpy as np
import pytest

from vla_fr5.config import load_config
from vla_fr5.mapping import JointLimits, JointMapping


def test_radians_become_degrees(config):
    mapping = JointMapping.from_config(config.mapping)
    q = [0, math.pi / 2, -math.pi / 2, math.pi, 0.1, -0.1]
    np.testing.assert_allclose(
        mapping.to_follower_deg(q), [0, 90, -90, 180, 5.729578, -5.729578], atol=1e-6
    )


def test_sign_and_offset():
    config = load_config(
        overrides=["mapping.sign=[1,-1,1,1,1,1]", "mapping.offset_deg=[0,10,0,0,0,-90]"]
    )
    mapping = JointMapping.from_config(config.mapping)
    np.testing.assert_allclose(
        mapping.to_follower_deg(np.radians([5, 30, 0, 0, 0, 0])), [5, -20, 0, 0, 0, -90]
    )


def test_full_turns_are_never_wrapped(config):
    mapping = JointMapping.from_config(config.mapping)
    q = mapping.to_follower_deg(np.radians([350, 0, 0, 0, 0, -350]))
    np.testing.assert_allclose(q[[0, 5]], [350, -350])
    limits = JointLimits.from_config(config.limits)
    assert limits.outside(q).tolist() == [True, False, False, False, False, True]


def test_margin_is_taken_off_both_ends(config):
    limits = JointLimits.from_config(config.limits)
    np.testing.assert_allclose(limits.low, [-170, -260, -155, -260, -170, -170])
    np.testing.assert_allclose(limits.high, [170, 80, 155, 80, 170, 170])


def test_limit_edges_clamping_and_nan(config):
    limits = JointLimits.from_config(config.limits)
    assert not limits.outside(limits.high).any()
    assert limits.outside(limits.high + 0.001).all()
    assert limits.outside(np.full(6, math.nan)).all()
    np.testing.assert_allclose(limits.clamp(np.full(6, 999)), limits.high)


def test_controller_limits_can_only_tighten(config):
    limits = JointLimits.from_config(config.limits)
    tight = limits.tightened([-90] * 6, [400] * 6, margin_deg=5)
    np.testing.assert_allclose(tight.low, [-85] * 6)
    np.testing.assert_allclose(tight.high, limits.high)
    with pytest.raises(ValueError, match="no usable range"):
        limits.tightened([100] * 6, [105] * 6, margin_deg=5)
