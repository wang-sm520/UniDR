"""Render two G1 joint poses on one robot: solid = pose A, cyan ghost = pose B (same root).

    MUJOCO_GL=egl deploy/.venv/bin/python deploy/tools/render_pose_compare.py \
        --model scene_flat.xml --pose-a stand.npy --bundle FLIP_BUNDLE --output poses.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from unidr_g1_deploy.bundle import load_bundle
from unidr_g1_deploy.sim import SimRobot

GHOST_RGBA = np.array([0.1, 0.85, 0.95, 0.35], dtype=np.float32)


def lowest_foot(m, d) -> float:
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    zs = []
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if g != floor and m.geom_contype[g] and "foot" in name:
            r = (
                m.geom_size[g, 0]
                if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE)
                else 0
            )
            zs.append(d.geom_xpos[g, 2] - r)
    return min(zs)


def posed(robot: SimRobot, joints: np.ndarray, root_xy=(0.0, 0.0)) -> mujoco.MjData:
    m = robot.model
    d = mujoco.MjData(m)
    d.qpos[robot.root_q : robot.root_q + 3] = (*root_xy, 0.8)
    d.qpos[robot.root_q + 3 : robot.root_q + 7] = (1.0, 0.0, 0.0, 0.0)
    d.qpos[robot.qadr] = joints
    mujoco.mj_kinematics(m, d)
    d.qpos[robot.root_q + 2] -= lowest_foot(m, d)
    mujoco.mj_kinematics(m, d)
    return d


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--pose-a", type=Path, required=True, help=".npy, 29 SDK-ordered joint angles")
    p.add_argument("--bundle", type=Path, required=True, help="pose B = reference frame --frame")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=720)
    a = p.parse_args()

    robot = SimRobot(a.model)
    m = robot.model
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.size)
    m.vis.global_.offheight = max(m.vis.global_.offheight, a.size)
    pose_a = np.load(a.pose_a)
    pose_b = load_bundle(a.bundle).reference.joint_pos[a.frame]
    da, db = posed(robot, pose_a), posed(robot, pose_b)

    renderer = mujoco.Renderer(m, height=a.size, width=a.size)
    option, perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
    tiles = []
    for azimuth in (180.0, 90.0, 135.0):  # front (robot faces +x), side, three-quarter
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (0.0, 0.0, 0.62)
        cam.distance, cam.elevation, cam.azimuth = 2.3, -8.0, azimuth
        renderer.update_scene(da, cam)
        start = renderer.scene.ngeom
        mujoco.mjv_addGeoms(m, db, option, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene)
        for i in range(start, renderer.scene.ngeom):
            renderer.scene.geoms[i].rgba[:] = GHOST_RGBA
        tiles.append(renderer.render().copy())
    renderer.close()
    np.savez_compressed(
        a.output, tiles=np.stack(tiles), views=np.array(["front", "side", "three_quarter"])
    )
    print(a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
