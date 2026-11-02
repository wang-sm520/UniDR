"""Render a DDS bridge run (bridge.npz ground truth) to video at 50 FPS.

The cyan reference ghost is drawn only while the motion policy runs (detected from its PD
gains in the logged commands); it is placed at the robot's position/heading at the start of
the clip, as the runtime aligns the reference heading there.

    MUJOCO_GL=egl deploy/.venv/bin/python deploy/tools/render_bridge.py --bridge bridge.npz \
        --bundle B --view front --output video.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from sim2sim_video import GHOST_RGBA, ffmpeg_exe  # noqa: E402  (same tools dir)
from unidr_g1_deploy.bundle import load_bundle
from unidr_g1_deploy.math3d import quat_conj, quat_mul, yaw_quat
from unidr_g1_deploy.sim import SimRobot


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--view", choices=("front", "side"), default="front")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--start-time", type=float, default=0.0, help="controller time to start the video"
    )
    a = p.parse_args()

    log = np.load(a.bridge)
    meta = json.loads(str(log["meta"]))
    robot = SimRobot(meta["model"], actuation=meta["actuation"], timestep=meta["dt"])
    m = robot.model
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, 1280)
    m.vis.global_.offheight = max(m.vis.global_.offheight, 720)
    bundle = load_bundle(a.bundle)
    with np.load(bundle.root / "reference_motion.npz") as r:
        ref_pos, ref_quat = r["body_pos_w"][:, 1], r["body_quat_w"][:, 1]
    qpos, t_ctrl, kp = log["qpos"], log["controller_time"], log["cmd_kp"]
    mimic = np.all(np.isclose(kp, bundle.kp, atol=1e-6), axis=1)
    every = max(1, int(round(0.02 / meta["dt"])))
    frames = np.arange(0, len(qpos), every)
    frames = frames[t_ctrl[frames] >= a.start_time]
    starts = np.flatnonzero(mimic & ~np.r_[False, mimic[:-1]])
    data, ghost = mujoco.MjData(m), mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 2.8, -10.0
    q0 = qpos[frames[0], robot.root_q + 3 : robot.root_q + 7]
    yaw0 = 2 * np.arctan2(yaw_quat(q0)[3], yaw_quat(q0)[0])
    cam.azimuth = np.degrees(yaw0) + (180.0 if a.view == "front" else 90.0)
    option, perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
    proc = subprocess.Popen(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         "1280x720", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
         str(a.output)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    lookat = None
    for i in frames:
        data.qpos[:] = qpos[i]
        mujoco.mj_kinematics(m, data)
        target = qpos[i, robot.root_q : robot.root_q + 3].copy()
        target[2] = 0.8
        lookat = target if lookat is None else 0.9 * lookat + 0.1 * target
        cam.lookat[:] = lookat
        renderer.update_scene(data, cam)
        if mimic[i]:
            s = starts[starts <= i][-1]
            k = min(int(round((i - s) * meta["dt"] / 0.02)), len(ref_pos) - 1)
            root = qpos[s, robot.root_q : robot.root_q + 7]
            turn = quat_mul(yaw_quat(root[3:7]), quat_conj(yaw_quat(ref_quat[0])))
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, turn)
            offset = root[:3] - rot.reshape(3, 3) @ ref_pos[0]
            ghost.qpos[robot.root_q : robot.root_q + 3] = rot.reshape(3, 3) @ ref_pos[
                k
            ] + offset * [1, 1, 0]
            ghost.qpos[robot.root_q + 2] = ref_pos[k][2]
            ghost.qpos[robot.root_q + 3 : robot.root_q + 7] = quat_mul(turn, ref_quat[k])
            ghost.qpos[robot.qadr] = bundle.reference.joint_pos[
                min(k, bundle.reference.num_frames - 1)
            ]
            mujoco.mj_kinematics(m, ghost)
            n0 = renderer.scene.ngeom
            mujoco.mjv_addGeoms(
                m, ghost, option, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene
            )
            for g in range(n0, renderer.scene.ngeom):
                renderer.scene.geoms[g].rgba[:] = GHOST_RGBA
        proc.stdin.write(renderer.render().tobytes())
    proc.stdin.close()
    proc.wait()
    renderer.close()
    print(a.output, len(frames), "frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
