"""Does the flip depend on how the clip is started? Offline, deterministic MuJoCo variants.

ref        robot placed on reference frame 0 with its velocities (UniLab nominal reset)
rest       same pose, zero velocities
gantry     hardware-like: pinned pelvis, FIXSTAND to the frame-0 pose, release, settle, start

  deploy/.venv/bin/python deploy/tools/start_sensitivity.py --bundle B --model scene_flat.xml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from unidr_g1_deploy.bundle import OnnxPolicy, load_bundle
from unidr_g1_deploy.controller import ControllerConfig, Mode, MotionController
from unidr_g1_deploy.math3d import tilt_angle
from unidr_g1_deploy.sim import SimRobot, reference_initial_state


def run(
    bundle,
    model: Path,
    variant: str,
    *,
    dt: float,
    settle: float,
    release: float,
    gains: str,
    start_before_release: float = 0.0,
):
    robot = SimRobot(model, actuation="position", timestep=dt)
    init = reference_initial_state(bundle.root / "reference_motion.npz", 0)
    if variant != "ref":
        init.root_lin_vel[:] = 0.0
        init.root_ang_vel[:] = 0.0
        init.joint_vel[:] = 0.0
    robot.reset(init)
    cfg = ControllerConfig(
        tick_dt=dt,
        fixstand_duration=0.0 if variant != "gantry" else 3.0,
        end_mode="passive",
        max_tilt=None,
        align_heading=True,
    )
    if gains == "policy":
        cfg.fixstand_kp, cfg.fixstand_kd = bundle.kp.copy(), bundle.kd.copy()
    ctrl = MotionController(bundle, OnnxPolicy(bundle), cfg)
    policy = OnnxPolicy(bundle)
    ctrl.policy = policy
    t, z, tilt = 0.0, [], []
    start_at = 0.0 if variant != "gantry" else release + settle - start_before_release
    if variant == "gantry":
        robot.band = robot.root_pose
    ctrl.tick(robot.state(t), t)
    ctrl.request("stand")
    cmd = ctrl.tick(robot.state(t), t)  # FIXSTAND entered before any start request
    started = False
    while True:
        if variant == "gantry" and robot.band is not None and t >= release:
            robot.band = None
        if not started and t >= start_at:
            ctrl.request("start")
            started = True
        cmd = ctrl.tick(robot.state(t), t)
        if started and ctrl.mode is not Mode.MIMIC and ctrl.mode is not Mode.FIXSTAND:
            break
        robot.command(cmd)
        robot.step()
        t += dt
        if ctrl.mode is Mode.MIMIC:
            z.append(robot.root_pos[2])
            tilt.append(tilt_angle(robot.root_pose[3:7]))
        if t > start_at + 12.0:
            break
    z, tilt = np.asarray(z), np.asarray(tilt)
    return dict(
        variant=variant,
        gains=gains,
        settle_s=settle,
        start_before_release_s=start_before_release,
        prehold_frames=int(bundle.reference.num_frames),
        events=[e["reason"] for e in ctrl.log.events],
        max_z=float(z.max()) if len(z) else None,
        final_z=float(z[-1]) if len(z) else None,
        final_tilt=float(tilt[-1]) if len(tilt) else None,
        standing=bool(len(z) and z[-1] > 0.6 and tilt[-1] < 0.5),
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    bundle = load_bundle(args.bundle, hold=3.0)
    rows = [run(bundle, args.model, "rest", dt=args.dt, settle=0, release=0, gains="fixstand")]
    # 1) start the clip at the instant the gantry releases
    rows.append(
        run(bundle, args.model, "gantry", dt=args.dt, settle=0.0, release=3.5, gains="fixstand")
    )
    # 2) policy holds frame 0 (prehold) from before release, clip begins after the hold
    for pre in (1.0, 2.0):
        pb = load_bundle(args.bundle, hold=3.0)
        pb = type(pb)(**{**pb.__dict__, "reference": pb.reference.with_prehold(pre)})
        rows.append(
            run(
                pb,
                args.model,
                "gantry",
                dt=args.dt,
                settle=0.0,
                release=3.5,
                gains="fixstand",
                start_before_release=0.5,
            )
        )
    for r in rows:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
