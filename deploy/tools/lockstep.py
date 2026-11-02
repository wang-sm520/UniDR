"""Closed-loop deploy runtime vs the UniLab golden rollout, without DDS or wall-clock time.

The deploy controller (observation builder, ONNX policy, FSM, PD targets) drives the
standalone ``SimRobot`` built from the same UniLab MJCF, 4 x 5 ms substeps per policy step,
starting from the reference frame 0 like UniLab's nominal reset. If the runtime and the
simulator stand-in are faithful, the trajectory reproduces the golden rollout step by step
until chaotic divergence; the full-clip tracking result must match either way.

    deploy/.venv/bin/python deploy/tools/lockstep.py --bundle B --model scene_flat.xml \
        --golden golden.npz --output lockstep.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from unidr_g1_deploy.bundle import OnnxPolicy, load_bundle
from unidr_g1_deploy.controller import ControllerConfig, Mode, MotionController
from unidr_g1_deploy.math3d import quat_conj, quat_mul
from unidr_g1_deploy.sim import SimRobot, reference_initial_state


def run(
    bundle_dir: Path,
    model: Path,
    *,
    dt: float,
    actuation: str,
    steps: int,
    align: bool,
    unilab_timing: bool,
    settle=None,
    end_mode: str = "passive",
    tail: float = 0.0,
    clip_targets: bool = False,
):
    bundle = load_bundle(bundle_dir, settle=settle)
    robot = SimRobot(model, actuation=actuation, timestep=dt)
    robot.reset(reference_initial_state(bundle.root / "reference_motion.npz", 0))
    config = ControllerConfig(
        tick_dt=dt,
        fixstand_duration=0.0,
        end_frame=steps,
        end_mode=end_mode,
        align_heading=align,
        end_duration=1.0,
        clip_targets=clip_targets,
        max_tilt=None,
    )
    controller = MotionController(bundle, OnnxPolicy(bundle), config)
    robot.command(controller.tick(robot.state(0.0, unilab_imu_timing=unilab_timing), 0.0))
    controller.request("stand")
    robot.command(controller.tick(robot.state(0.0, unilab_imu_timing=unilab_timing), 0.0))
    controller.request("start")
    cmd = controller.tick(
        robot.state(0.0, unilab_imu_timing=unilab_timing), 0.0
    )  # MIMIC entered, policy step 0
    pelvis = []
    t = 0.0
    end_time = float("inf")
    while True:
        robot.command(cmd)
        robot.step()
        t += dt
        pelvis.append(robot.root_pos)
        cmd = controller.tick(robot.state(t, unilab_imu_timing=unilab_timing), t)
        if controller.mode is Mode.PASSIVE or (controller.completed and t >= end_time):
            break
        if controller.completed and end_time == float("inf"):
            end_time = t + tail
    return bundle, controller, np.asarray(pelvis)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--golden", type=Path, default=None)
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--actuation", choices=("position", "torque"), default="position")
    p.add_argument(
        "--steps", type=int, default=None, help="policy steps; default = whole (extended) clip"
    )
    p.add_argument("--settle", type=float, nargs=2, default=None, metavar=("BLEND_S", "HOLD_S"))
    p.add_argument("--end-mode", choices=("stand", "passive"), default="passive")
    p.add_argument(
        "--tail", type=float, default=0.0, help="seconds simulated after the clip/settle"
    )
    p.add_argument("--align-heading", action="store_true")
    p.add_argument("--clip-targets", action="store_true", help="opt-in soft-limit clipping")
    p.add_argument(
        "--unilab-imu-timing", action="store_true", help="parity: UniLab post-step IMU/body timing"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    bundle, controller, pelvis = run(
        args.bundle,
        args.model,
        dt=args.dt,
        actuation=args.actuation,
        steps=args.steps,
        align=args.align_heading,
        unilab_timing=args.unilab_imu_timing,
        settle=args.settle,
        clip_targets=args.clip_targets,
        end_mode=args.end_mode,
        tail=args.tail,
    )
    log = controller.log.arrays()
    ref = bundle.reference
    frames = log["frame"].astype(int)
    q = log["joint_pos"]
    # joint error of the state reached after step k against reference frame k (k >= 1)
    err = q[1:] - ref.joint_pos[frames[1:]]
    result = dict(
        model=str(args.model),
        dt=args.dt,
        actuation=args.actuation,
        unilab_imu_timing=args.unilab_imu_timing,
        clip_targets=args.clip_targets,
        policy_steps=int(len(frames)),
        completed=bool(controller.completed),
        settle=args.settle,
        end_mode=args.end_mode,
        tail_s=args.tail,
        final_mode=controller.mode.value,
        final_pelvis_height_m=float(pelvis[-1, 2]) if len(pelvis) else None,
        min_pelvis_height_after_clip_m=(
            float(pelvis[int(round(869 * 0.02 / args.dt)) :, 2].min())
            if len(pelvis) > 869 * 0.02 / args.dt
            else None
        ),
        events=controller.log.events,
        joint_rms_rad=float(np.sqrt(np.mean(err**2))),
        min_pelvis_height_m=float(pelvis[:, 2].min()) if len(pelvis) else None,
    )
    if args.golden is not None:
        with np.load(args.golden) as g:
            n = min(len(frames), len(g["frame"]))
            rel = quat_mul(quat_conj(g["pelvis_quat"][:n]), log["pelvis_quat"][:n])
            per_step = {
                "obs": np.abs(log["obs"][:n] - g["obs"][:n]).max(axis=1),
                "action": np.abs(log["action"][:n] - g["action"][:n]).max(axis=1),
                "joint_pos": np.abs(q[:n] - g["joint_pos"][:n]).max(axis=1),
                "pelvis_angle": 2 * np.arccos(np.clip(np.abs(rel[:, 0]), 0, 1)),
            }
            golden_err = g["joint_pos"][1:n] - ref.joint_pos[g["frame"][1:n]]
            result["golden"] = dict(
                steps_compared=n,
                frames_equal=bool(np.array_equal(frames[:n], g["frame"][:n])),
                joint_rms_rad=float(np.sqrt(np.mean(golden_err**2))),
                **{
                    f"max_{name}_diff_first_{w}": float(v[:w].max())
                    for name, v in per_step.items()
                    for w in (1, 10, 50, 200, n)
                },
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
