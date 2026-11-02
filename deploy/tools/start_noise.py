"""Flip success vs. small joint-angle errors at the start (robot at rest on frame-0 pose, no gantry)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from unidr_g1_deploy.bundle import OnnxPolicy, load_bundle
from unidr_g1_deploy.controller import ControllerConfig, Mode, MotionController
from unidr_g1_deploy.math3d import tilt_angle
from unidr_g1_deploy.sim import SimRobot, reference_initial_state


def trial(bundle, model, noise, seed, dt=0.005):
    rng = np.random.default_rng(seed)
    robot = SimRobot(model, actuation="position", timestep=dt)
    init = reference_initial_state(bundle.root / "reference_motion.npz", 0)
    init.root_lin_vel[:] = 0.0
    init.root_ang_vel[:] = 0.0
    init.joint_vel[:] = 0.0
    init.joint_pos = init.joint_pos + rng.uniform(-noise, noise, size=29)
    robot.reset(init)
    cfg = ControllerConfig(
        tick_dt=dt,
        fixstand_duration=0.0,
        end_mode="passive",
        max_tilt=None,
        max_start_joint_error=1.0,
    )
    ctrl = MotionController(bundle, OnnxPolicy(bundle), cfg)
    ctrl.tick(robot.state(0.0), 0.0)
    ctrl.request("stand")
    ctrl.tick(robot.state(0.0), 0.0)
    ctrl.request("start")
    cmd = ctrl.tick(robot.state(0.0), 0.0)
    t = 0.0
    while ctrl.mode is Mode.MIMIC:
        robot.command(cmd)
        robot.step()
        t += dt
        cmd = ctrl.tick(robot.state(t), t)
    z = robot.root_pos[2]
    tilt = tilt_angle(robot.root_pose[3:7])
    return bool(z > 0.6 and tilt < 0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--trials", type=int, default=10)
    a = p.parse_args()
    bundle = load_bundle(a.bundle, hold=2.0)
    out = {}
    for noise in (0.0, 0.02, 0.05, 0.1):
        ok = [trial(bundle, a.model, noise, s) for s in range(a.trials)]
        out[noise] = sum(ok)
        print(f"joint noise ±{noise:.2f} rad: {sum(ok)}/{len(ok)} land and stand", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
