"""A whole demonstration in the 3D simulation: the hand guides the UR3, the FR5 picks up the cube.

    python -m vla_fr5.sim.pick VIDEO.mp4

The same control loop, limits and safety checks run here as on the real robots.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..config import Config, load_config
from ..controller import State
from ..interfaces import Array
from ..loop import ControlLoop
from .model import BOWL_POSITION, CUBE_M, CUBE_START, FR5_JOINTS, build
from .world import READY_DEG, HandPath, SimCamera, SimFollower, SimGripper, SimLeader, World

SETTINGS = [
    "motion.max_speed_deg_s=30",
    "motion.max_accel_deg_s2=150",
    "motion.fault_decel_deg_s2=300",
]
CLOSE_AT_S, OPEN_AT_S = 6.5, 13.5


def reach(model: mujoco.MjModel, start_deg: Array, tool_m: Array) -> Array:
    """FR5 joint angles (degrees) that put the tool point at `tool_m`, pointing down as in READY."""
    data = mujoco.MjData(model)
    q_at = [model.joint(n).qposadr[0] for n in FR5_JOINTS]
    v_at = [model.joint(n).dofadr[0] for n in FR5_JOINTS]
    site = model.site("fr5_tool").id
    data.qpos[q_at] = np.radians(READY_DEG)
    mujoco.mj_kinematics(model, data)
    upright = data.site_xmat[site].reshape(3, 3).copy()
    data.qpos[q_at] = np.radians(start_deg)
    move, turn = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(200):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        now = data.site_xmat[site].reshape(3, 3)
        twist = 0.5 * sum(np.cross(now[:, k], upright[:, k]) for k in range(3))
        error = np.concatenate([tool_m - data.site_xpos[site], twist])
        if np.max(np.abs(error)) < 1e-6:
            return np.degrees(data.qpos[q_at])
        mujoco.mj_jacSite(model, data, move, turn, site)
        jacobian = np.vstack([move, turn])[:, v_at]
        data.qpos[q_at] += np.linalg.lstsq(jacobian, error, rcond=None)[0]
    raise ValueError(f"the FR5 cannot reach {tool_m}")


def plan() -> HandPath:
    model = build()
    cube, bowl = np.array(CUBE_START), np.array(BOWL_POSITION)
    above = np.array([0, 0, 0.16])
    stops = [
        (2.0, READY_DEG),
        (4.5, cube + above),
        (6.0, cube),
        (7.5, cube),
        (9.0, cube + above),
        (11.5, bowl + above),
        (13.0, bowl + (0, 0, CUBE_M + 0.03)),
        (14.5, bowl + (0, 0, CUBE_M + 0.03)),
        (16.0, bowl + above),
        (18.5, READY_DEG),
    ]
    times, poses = [0.0], [READY_DEG]
    for t, goal in stops:
        times.append(t)
        poses.append(goal if len(goal) == 6 else reach(model, poses[-1], goal))
    return HandPath(times, poses)


def perform(
    config: Config, world: World, seconds: float = 19.0, on_step: Any = lambda: None
) -> list[dict[str, Any]]:
    """Run the control loop, and return what it reported in every cycle."""
    follower, gripper = SimFollower(world), SimGripper(world)
    rows: list[dict[str, Any]] = []

    def step() -> None:
        gripper.command(0.0 if CLOSE_AT_S <= world.clock() < OPEN_AT_S else 1.0)
        on_step()

    world.on_step = step
    ControlLoop(
        config,
        SimLeader(world),
        follower,
        read_hold=lambda now: 0.5 <= now < seconds - 0.3,
        publish=lambda **row: rows.append(row),
        dry_run=False,
        clock=world.clock,
        wait=world.wait,
    ).run(lambda: world.clock() >= seconds)
    return rows


def main(video: Path) -> None:
    import av

    config = load_config(None, SETTINGS)
    world = World(plan())
    cameras = [SimCamera(world, "room", 960, 720)]
    cameras += [SimCamera(world, name, 480, 360) for name in ("overhead", "wrist")]
    for camera in cameras:
        camera.connect()
    with av.open(str(video), "w") as file:
        stream = file.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 1440, 720, "yuv420p"
        frames = 0

        def film() -> None:
            nonlocal frames
            if world.clock() >= frames / 30:
                frames += 1
                room, overhead, wrist = (c.read().image for c in cameras)
                picture = np.hstack([room, np.vstack([overhead, wrist])])
                frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
                file.mux(stream.encode(frame))

        rows = perform(config, world, on_step=film)
        file.mux(stream.encode())
    for camera in cameras:
        camera.close()
    followed = sum(row["state"] == State.FOLLOWING for row in rows) / len(rows)
    distance = np.linalg.norm((world.position("cube") - BOWL_POSITION)[:2])
    print(f"Followed {followed:.0%} of the time. Cube to bowl centre: {distance * 1000:.0f} mm.")
    print(f"Video: {video}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
