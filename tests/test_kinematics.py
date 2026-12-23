import numpy as np
import pytest

from vla_fr5.config import load_config
from vla_fr5.kinematics import Workspace, flange_pose, identify

# Joint and pose pairs (mm, degrees) copied from the example programs in FAIRINO's Python SDK.
# A fifth pair there does not match: its J5 reads -91.964, and only -92.964 gives its pose.
VENDOR_PAIRS = [
    ([75.019, -84.624, 111.369, -118.036, -95.126, 98.303],
     [-38.513, -503.946, 300.078, -175.114, 2.014, 66.745]),
    ([101.209, -84.627, 111.374, -118.037, -95.195, 98.303],
     [187.759, -469.194, 300.098, -175.045, 2.026, 92.939]),
    ([117.408, -86.777, 81.499, -87.788, -92.964, 92.959],
     [327.359, -420.973, 518.377, -177.199, 3.209, 114.449]),
    ([89.281, -102.959, 81.527, -69.955, -86.755, 92.958],
     [102.939, -378.069, 613.165, 176.687, 1.217, 86.329]),
]  # fmt: skip


def rotation(rx, ry, rz):
    (a, b, c), (d, e, f) = np.cos(np.radians([rx, ry, rz])), np.sin(np.radians([rx, ry, rz]))
    x = np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
    y = np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
    z = np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
    return z @ y @ x


@pytest.mark.parametrize(("joints", "pose"), VENDOR_PAIRS)
def test_matches_the_vendor_examples(joints, pose):
    result = flange_pose(joints)
    np.testing.assert_allclose(result[:3, 3], pose[:3], atol=0.03)
    np.testing.assert_allclose(result[:3, :3], rotation(*pose[3:]), atol=5e-4)


def test_arm_stretched_out_at_zero():
    np.testing.assert_allclose(flange_pose(np.zeros(6))[:3, 3], [-820, -202, 50], atol=1e-9)


def test_workspace_box_height_and_tool_offset():
    pose = VENDOR_PAIRS[0][0]  # flange at about z = 300, pointing down
    on = "workspace.enabled=true"
    assert Workspace.from_config(load_config().workspace) is None
    assert Workspace.from_config(load_config(overrides=[on]).workspace).contains(pose)
    low = load_config(overrides=[on, "workspace.min_tool_height_mm=310"])
    assert not Workspace.from_config(low.workspace).contains(pose)
    tool = [on, "workspace.min_tool_height_mm=200", "workspace.tool_offset_mm=[0,0,150]"]
    assert not Workspace.from_config(load_config(overrides=tool).workspace).contains(pose)


@pytest.mark.parametrize("generation", ["V5.0", "V6.0"])
def test_generation_is_recognised_from_the_controllers_answers(generation):
    def controller(q):
        return flange_pose(q, generation)[:3, 3] + 0.5  # a calibrated arm differs a little

    assert identify(controller) == generation


def test_unknown_arm_or_active_tool_is_refused():
    with pytest.raises(ValueError, match="tool 0"):
        identify(lambda q: flange_pose(q)[:3, 3] + [0, 0, 120])


def test_workspace_uses_the_generation_of_the_arm():
    config = load_config(None, ["workspace.enabled=true"]).workspace
    old, new = (Workspace.from_config(config, g) for g in ("V5.0", "V6.0"))
    q = [20.0, -80.0, 90.0, -100.0, -90.0, 0.0]
    assert np.linalg.norm(old.tool_point(q) - new.tool_point(q)) == pytest.approx(28.0)
