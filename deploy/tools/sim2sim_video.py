"""MuJoCo sim2sim video of an exported policy driven by the deploy runtime.

The deploy controller (manifest-driven observation, ONNX policy, PD targets) drives
``SimRobot`` built from a MuJoCo G1 scene, starting on the reference frame 0 like UniLab's
nominal reset (no FIXSTAND/gantry). The clip is followed by ``--hold`` seconds of its last
frame (zero velocity). The video shows the simulated robot and the reference as a cyan
ghost, one frame per policy step (50 FPS).

    MUJOCO_GL=egl deploy/.venv/bin/python deploy/tools/sim2sim_video.py --bundle B \
        --model src/unilab/assets/robots/g1/scene_flat.xml --view side --output OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from unidr_g1_deploy.bundle import OnnxPolicy, load_bundle
from unidr_g1_deploy.controller import ControllerConfig, Mode, MotionController
from unidr_g1_deploy.math3d import tilt_angle, yaw_quat
from unidr_g1_deploy.sim import SimRobot, reference_initial_state

GHOST_RGBA = np.array([0.1, 0.85, 0.95, 0.35], dtype=np.float32)
SHARED_FFMPEG = Path(
    "/home/wsm/wang-sm/UniDR/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/"
    "ffmpeg-linux-x86_64-v7.0.2"
)


def ffmpeg_exe() -> str:
    for candidate in (os.environ.get("FFMPEG"), shutil.which("ffmpeg"), str(SHARED_FFMPEG)):
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError("ffmpeg not found; set FFMPEG=/path/to/ffmpeg")


def disable_self_collision(model: mujoco.MjModel, floor: str = "floor") -> None:
    """Robot geoms keep colliding with the floor but not with each other (training sources)."""
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor)
    for g in range(model.ngeom):
        if g != floor_id and (model.geom_contype[g] or model.geom_conaffinity[g]):
            model.geom_contype[g] = 2
            model.geom_conaffinity[g] = 1
    model.geom_contype[floor_id] = 1
    model.geom_conaffinity[floor_id] = 3


def simulate(args):
    bundle = load_bundle(args.bundle, hold=args.hold if args.hold > 0 else None)
    clip_frames = int(bundle.manifest["reference"]["frames"])
    robot = SimRobot(args.model, actuation=args.actuation, timestep=args.dt)
    if not args.self_collision:
        disable_self_collision(robot.model)
    robot.reset(reference_initial_state(bundle.root / "reference_motion.npz", 0))
    config = ControllerConfig(
        tick_dt=args.dt,
        fixstand_duration=0.0,
        end_mode="passive",
        align_heading=True,
        max_tilt=None if args.max_tilt <= 0 else args.max_tilt,
        clip_targets=args.clip_targets,
    )
    controller = MotionController(bundle, OnnxPolicy(bundle), config)
    controller.tick(robot.state(0.0), 0.0)
    controller.request("stand")
    controller.tick(robot.state(0.0), 0.0)
    controller.request("start")
    cmd = controller.tick(robot.state(0.0), 0.0)
    qpos = [robot.data.qpos.copy()]
    t, tick = 0.0, 0
    while controller.mode is Mode.MIMIC:
        robot.command(cmd)
        robot.step()
        t += args.dt
        tick += 1
        cmd = controller.tick(robot.state(t), t)
        if tick % controller.decimation == 0:
            qpos.append(robot.data.qpos.copy())
    return bundle, controller, robot, np.asarray(qpos), clip_frames


def metrics(bundle, controller, robot, qpos, clip_frames) -> dict:
    log = controller.log.arrays()
    frames = log["frame"].astype(int)
    ref = bundle.reference
    in_clip = (frames >= 1) & (frames < clip_frames)
    err = log["joint_pos"][in_clip] - ref.joint_pos[frames[in_clip]]
    z = qpos[:, robot.root_q + 2]
    tilt = np.array([tilt_angle(q) for q in qpos[:, robot.root_q + 3 : robot.root_q + 7]])
    clip_end = min(clip_frames - 1, len(qpos) - 1)
    hold = slice(clip_end, None)
    return dict(
        task=bundle.task_name,
        checkpoint_sha256=bundle.checkpoint_sha256,
        obs_dim=bundle.obs_dim,
        policy_steps=int(len(frames)),
        clip_frames=clip_frames,
        completed=bool(controller.completed),
        final_mode=controller.mode.value,
        events=controller.log.events,
        joint_rms_clip_rad=float(np.sqrt(np.mean(err**2))) if err.size else None,
        min_pelvis_z_clip_m=float(z[:clip_end].min()),
        min_pelvis_z_hold_m=float(z[hold].min()),
        final_pelvis_z_m=float(z[-1]),
        max_tilt_hold_rad=float(tilt[hold].max()),
        final_tilt_rad=float(tilt[-1]),
        standing_at_end=bool(z[-1] > 0.6 and tilt[-1] < 0.5),
    )


def render(bundle, robot, qpos, path: Path, *, view: str, width: int, height: int) -> int:
    model = robot.model
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    data, ghost = mujoco.MjData(model), mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    with np.load(bundle.root / "reference_motion.npz") as r:
        ref_pos, ref_quat = r["body_pos_w"][:, 1], r["body_quat_w"][:, 1]
    ref = bundle.reference
    yaw0 = 2 * np.arctan2(yaw_quat(ref_quat[0])[3], yaw_quat(ref_quat[0])[0])
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.elevation = 2.8, -10.0
    camera.azimuth = np.degrees(yaw0) + (180.0 if view == "front" else 90.0)
    option, perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
    proc = subprocess.Popen(
        [
            ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", "50", "-i", "-", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-crf", "20", str(path),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    lookat = None
    for k, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        f = min(k, len(ref_pos) - 1)
        ghost.qpos[robot.root_q : robot.root_q + 3] = ref_pos[f]
        ghost.qpos[robot.root_q + 3 : robot.root_q + 7] = ref_quat[f]
        ghost.qpos[robot.qadr] = ref.joint_pos[ref.frame(k)]
        mujoco.mj_kinematics(model, ghost)
        target = data.qpos[robot.root_q : robot.root_q + 3].copy()
        target[2] = 0.8
        lookat = target if lookat is None else 0.9 * lookat + 0.1 * target
        camera.lookat[:] = lookat
        renderer.update_scene(data, camera)
        start = renderer.scene.ngeom
        mujoco.mjv_addGeoms(
            model, ghost, option, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene
        )
        for i in range(start, renderer.scene.ngeom):
            renderer.scene.geoms[i].rgba[:] = GHOST_RGBA
        proc.stdin.write(renderer.render().tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    renderer.close()
    return len(qpos)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--actuation", choices=("position", "torque"), default="position")
    p.add_argument("--hold", type=float, default=3.0, help="seconds of the last frame")
    p.add_argument("--max-tilt", type=float, default=0.0, help="rad; <= 0 disables")
    p.add_argument("--self-collision", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--clip-targets", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--view", choices=("front", "side"), default="front")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    bundle, controller, robot, qpos, clip_frames = simulate(args)
    result = metrics(bundle, controller, robot, qpos, clip_frames)
    result.update(
        model=str(args.model.resolve()),
        dt=args.dt,
        actuation=args.actuation,
        self_collision=args.self_collision,
        clip_targets=args.clip_targets,
        hold_s=args.hold,
        view=args.view,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    video = args.output / f"{args.view}-reference.mp4"
    result["video"] = str(video)
    result["video_frames"] = render(
        bundle, robot, qpos, video, view=args.view, width=args.width, height=args.height
    )
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "events"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
