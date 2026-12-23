"""Builds the 3D scene from the makers' own robot models.

The FR5 stands at the origin of a table, the UR3 beside it. Link shapes, masses, joint limits and
torque limits come from Universal Robots and FAIRINO. The gripper, table, cube and bowl are generic.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml
from numpy.typing import ArrayLike

ASSETS = Path(__file__).parents[3] / "third_party"
TIMESTEP_S = 0.002
FR5_JOINTS = [f"fr5_j{i}" for i in range(1, 7)]
UR3_JOINTS = [f"ur3_j{i}" for i in range(1, 7)]
UR3_POSITION = (0.0, -1.1, 0.0)
FLANGE_OFFSET_M = 0.1  # the FR5 flange, from its last joint
TOOL_LENGTH_M = 0.15  # from the FR5 flange to the point between the fingertips
GRIPPER_KG = 0.7
CUBE_M = 0.04
CUBE_START = (-0.45, -0.16, CUBE_M / 2)
BOWL_POSITION = (-0.45, 0.10, 0.0)

_COLLIDES = {"contype": 1, "conaffinity": 1}
_VISIBLE_ONLY = {"contype": 0, "conaffinity": 0}


def assets_present() -> bool:
    return (ASSETS / "ur_description").is_dir() and (ASSETS / "frcobot_ros2").is_dir()


def rotation(rpy: ArrayLike) -> np.ndarray:
    """Quaternion for the fixed-axis roll, pitch, yaw that robot description files use."""
    quat = np.empty(4)
    mujoco.mju_euler2Quat(quat, np.asarray(rpy, float), "XYZ")
    return quat


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def _add_mesh(spec: mujoco.MjSpec, name: str, file: Path) -> None:
    mesh = spec.add_mesh()
    mesh.name, mesh.file = name, str(file)


def _set_inertia(body, mass: float, com: ArrayLike, inertia: ArrayLike) -> None:
    body.explicitinertial = True
    body.mass, body.ipos = mass, np.asarray(com, float)
    body.fullinertia = np.asarray(inertia, float)  # xx, yy, zz, xy, xz, yz


def _add_ur3(spec: mujoco.MjSpec) -> None:
    folder = ASSETS / "ur_description"

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("!degrees", lambda ld, node: np.radians(float(node.value)))

    def load(name: str) -> dict:
        with open(folder / f"config/ur3/{name}.yaml") as f:
            return yaml.load(f, Loader)

    kinematics = load("default_kinematics")["kinematics"]
    physical = load("physical_parameters")["inertia_parameters"]
    visual = load("visual_parameters")["mesh_files"]
    limits = load("joint_limits")["joint_limits"]
    xyz, rpy = ("x", "y", "z"), ("roll", "pitch", "yaw")

    base = spec.worldbody.add_body(name="ur3_base", pos=UR3_POSITION)

    def shape(body, link: str) -> None:
        name = f"ur3_{link}"
        _add_mesh(spec, name, folder / f"meshes/ur3/collision/{link.replace('_', '')}.stl")
        offset = visual[link]["mesh_offset"]
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            pos=[offset[k] for k in xyz],
            quat=rotation([offset[k] for k in rpy]),
            rgba=(0.62, 0.68, 0.74, 1),
            **_COLLIDES,
        )

    shape(base, "base")
    body = base
    links = ["shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3"]
    joints = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    for i, (link, joint) in enumerate(zip(links, joints, strict=True)):
        origin = kinematics[link]
        parent = body
        body = parent.add_body(
            name=f"ur3_link{i + 1}",
            pos=[origin[k] for k in xyz],
            quat=rotation([origin[k] for k in rpy]),
            gravcomp=1,  # what freedrive does, if the payload is set correctly on the robot
        )
        com = physical["center_of_mass"][f"{link}_cog"]
        about = physical["rotation"][link]
        turn = np.empty(9)
        mujoco.mju_quat2Mat(turn, rotation([about[k] for k in rpy]))
        turn = turn.reshape(3, 3)
        t = physical["tensor"][link]
        full = turn @ np.diag([t["ixx"], t["iyy"], t["izz"]]) @ turn.T
        _set_inertia(
            body,
            physical[f"{link}_mass"],
            [com[k] for k in xyz],
            [full[0, 0], full[1, 1], full[2, 2], full[0, 1], full[0, 2], full[1, 2]],
        )
        limit = limits[f"{joint}_joint"]
        body.add_joint(
            name=UR3_JOINTS[i],
            axis=(0, 0, 1),
            limited=limit["has_position_limits"],  # the last wrist joint turns without end
            range=np.degrees([limit.get("min_position", 0), limit.get("max_position", 0)]),
            armature=0.1 if i < 3 else 0.02,  # motor and gear, an estimate
            damping=1.0 if i < 3 else 0.3,  # how heavy freedrive feels, an estimate
            frictionloss=0.8 if i < 3 else 0.2,
        )
        shape(body, link)
        spec.add_exclude(bodyname1=parent.name, bodyname2=body.name)
    body.add_site(name="ur3_tool")

    # The operator's hand: it holds the tool through a soft connection and is moved by `World`.
    hand = spec.worldbody.add_body(name="hand", mocap=True)
    hand.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.035, 0, 0), rgba=(0.9, 0.7, 0.55, 0.6),
        **_VISIBLE_ONLY,
    )  # fmt: skip
    grip = spec.add_equality(name="hand_grip", type=mujoco.mjtEq.mjEQ_WELD)
    grip.objtype = mujoco.mjtObj.mjOBJ_BODY
    grip.name1, grip.name2 = "hand", body.name
    grip.data[:] = 0
    grip.data[6] = 1  # no rotation between hand and tool
    grip.data[10] = 0.3  # how firmly the hand turns the tool, compared with pushing it
    grip.solref = (0.03, 1.0)
    grip.solimp = (0.9, 0.95, 0.001, 0.5, 2)


def _add_fr5(spec: mujoco.MjSpec) -> None:
    folder = ASSETS / "frcobot_ros2/fairino_description"
    urdf = ET.parse(folder / "urdf/fairino5_v6.urdf").getroot()
    links = {link.get("name"): link for link in urdf.iter("link")}

    def numbers(element: ET.Element | None, key: str) -> list[float]:
        assert element is not None
        return [float(x) for x in element.get(key, "0 0 0").split()]

    def fill(body, link: ET.Element, moving: bool) -> None:
        name = f"fr5_{link.get('name')}"
        mesh = link.find("visual/geometry/mesh")
        assert mesh is not None
        file = mesh.get("filename", "").rpartition("/")[2]
        _add_mesh(spec, name, folder / "meshes/fairino5_v6" / file)
        origin = link.find("visual/origin")
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            pos=numbers(origin, "xyz"),
            quat=rotation(numbers(origin, "rpy")),
            rgba=(0.93, 0.93, 0.91, 1),
            **_COLLIDES,
        )
        if moving:
            inertial = link.find("inertial")
            assert inertial is not None
            mass, tensor = inertial.find("mass"), inertial.find("inertia")
            assert mass is not None and tensor is not None
            _set_inertia(
                body,
                float(mass.get("value", 0)),
                numbers(inertial.find("origin"), "xyz"),
                [float(tensor.get(k, 0)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")],
            )

    body = spec.worldbody.add_body(name="fr5_base")
    fill(body, links["base_link"], moving=False)
    joints = [j for j in urdf.iter("joint") if j.get("type") == "revolute"]
    for i, joint in enumerate(joints):
        child, limit, axis = joint.find("child"), joint.find("limit"), joint.find("axis")
        assert child is not None and limit is not None
        origin = joint.find("origin")
        parent = body
        body = parent.add_body(
            name=f"fr5_link{i + 1}",
            pos=numbers(origin, "xyz"),
            quat=rotation(numbers(origin, "rpy")),
            gravcomp=1,  # the robot's controller cancels its own weight, but not what it carries
        )
        effort = float(limit.get("effort", 0))
        body.add_joint(
            name=FR5_JOINTS[i],
            axis=numbers(axis, "xyz"),
            limited=True,
            range=np.degrees([float(limit.get("lower", 0)), float(limit.get("upper", 0))]),
            armature=0.5 if i < 3 else 0.1,  # motor and gear, an estimate
            damping=5.0 if i < 3 else 1.0,
        )
        stiffness, damping = (8000.0, 400.0) if i < 3 else (1500.0, 60.0)
        motor = spec.add_actuator(name=FR5_JOINTS[i], target=FR5_JOINTS[i])
        motor.trntype = mujoco.mjtTrn.mjTRN_JOINT
        motor.set_to_position(kp=stiffness, kv=damping)
        motor.forcelimited, motor.forcerange = True, (-effort, effort)
        fill(body, links[child.get("link")], moving=True)
        spec.add_exclude(bodyname1=parent.name, bodyname2=body.name)
    body.add_site(name="fr5_flange", pos=(0, 0, FLANGE_OFFSET_M))
    _add_gripper(spec, body)


def _add_gripper(spec: mujoco.MjSpec, wrist) -> None:
    """A generic two-finger gripper with a wrist camera beside it."""
    box = mujoco.mjtGeom.mjGEOM_BOX
    hand = wrist.add_body(name="gripper", pos=(0, 0, FLANGE_OFFSET_M), gravcomp=1)
    hand.add_geom(
        name="gripper", type=box, size=(0.03, 0.055, 0.035), pos=(0, 0, 0.035),
        mass=GRIPPER_KG, rgba=(0.2, 0.2, 0.22, 1), **_COLLIDES,
    )  # fmt: skip
    for side, sign in (("left", 1), ("right", -1)):
        finger = hand.add_body(name=f"{side}_finger", pos=(0, sign * 0.033, 0.07), gravcomp=1)
        finger.add_joint(
            name=side, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(0, sign, 0),
            limited=True, range=(-0.028, 0.0), damping=20, armature=0.05,
        )  # fmt: skip
        finger.add_geom(
            name=f"{side}_finger", type=box, size=(0.011, 0.005, 0.045), pos=(0, 0, 0.045),
            mass=0.05, friction=(1.5, 0.05, 0.001), condim=4, rgba=(0.1, 0.1, 0.1, 1), **_COLLIDES,
        )  # fmt: skip
        motor = spec.add_actuator(name=side, target=side)
        motor.trntype = mujoco.mjtTrn.mjTRN_JOINT
        motor.set_to_position(kp=1500, kv=30)
        motor.forcelimited, motor.forcerange = True, (-40, 40)
    hand.add_site(name="fr5_tool", pos=(0, 0, TOOL_LENGTH_M))
    hand.add_camera(name="wrist", pos=(-0.08, 0, 0.0), xyaxes=(0, 1, 0, 0.9, 0, -0.44), fovy=70)
    for a in ("gripper", "left_finger", "right_finger"):
        spec.add_exclude(bodyname1=wrist.name, bodyname2=a)
    spec.add_exclude(bodyname1="gripper", bodyname2="left_finger")
    spec.add_exclude(bodyname1="gripper", bodyname2="right_finger")


def _add_table_and_objects(spec: mujoco.MjSpec) -> None:
    box, world = mujoco.mjtGeom.mjGEOM_BOX, spec.worldbody
    world.add_geom(
        name="table", type=box, size=(0.75, 1.0, 0.02), pos=(-0.2, -0.5, -0.021),
        rgba=(0.55, 0.42, 0.30, 1), friction=(0.8, 0.02, 0.001), **_COLLIDES,
    )  # fmt: skip
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(4, 4, 0.1), pos=(0, 0, -0.8),
        rgba=(0.32, 0.34, 0.37, 1), **_COLLIDES,
    )  # fmt: skip
    cube = world.add_body(name="cube", pos=CUBE_START)
    cube.add_freejoint(name="cube")
    cube.add_geom(
        name="cube", type=box, size=(CUBE_M / 2,) * 3, mass=0.05, condim=4,
        friction=(1.0, 0.02, 0.001), rgba=(0.85, 0.12, 0.10, 1), **_COLLIDES,
    )  # fmt: skip
    bowl = world.add_body(name="bowl", pos=BOWL_POSITION)
    blue = (0.15, 0.35, 0.80, 1)
    bowl.add_geom(
        name="bowl", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.07, 0.003, 0),
        pos=(0, 0, 0.003), rgba=blue, **_COLLIDES,
    )  # fmt: skip
    for k in range(16):  # the wall, as a ring of small boxes
        angle = 2 * np.pi * k / 16
        bowl.add_geom(
            type=box, size=(0.003, 0.0155, 0.02), rgba=blue,
            pos=(0.073 * np.cos(angle), 0.073 * np.sin(angle), 0.02),
            quat=rotation((0, 0, angle)), **_COLLIDES,
        )  # fmt: skip


def build() -> mujoco.MjModel:
    if not assets_present():
        raise FileNotFoundError("the robot models are missing: run sim/fetch.sh once")
    spec = mujoco.MjSpec()
    spec.modelname = "UR3 leads FR5"
    spec.compiler.degree = True
    spec.option.timestep = TIMESTEP_S
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10  # keeps a held object from slipping
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.ambient = (0.35, 0.35, 0.35)
    _add_table_and_objects(spec)
    _add_fr5(spec)
    _add_ur3(spec)
    world = spec.worldbody
    world.add_light(
        pos=(-1, -1.5, 2.5), dir=(0.3, 0.5, -1), castshadow=True, diffuse=(0.45, 0.45, 0.45)
    )
    world.add_light(
        pos=(-1.5, 1, 2.5), dir=(0.5, -0.4, -1), castshadow=False, diffuse=(0.2, 0.2, 0.2)
    )
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=256, height=256,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=(0.75, 0.8, 0.86), rgb2=(0.5, 0.55, 0.62),
    )  # fmt: skip
    world.add_camera(name="overhead", pos=(-0.45, 0.0, 1.15), xyaxes=(0, 1, 0, -1, 0, 0), fovy=58)
    world.add_camera(
        name="room", pos=(-1.75, -1.35, 1.05), xyaxes=(0.5, -0.87, 0, 0.35, 0.2, 0.91), fovy=48
    )
    return spec.compile()
