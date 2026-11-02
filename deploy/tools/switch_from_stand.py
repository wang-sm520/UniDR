"""Flip started from a locomotion-style standing pose (no gantry), offline MuJoCo.

  instant   robot at rest in the stand pose; the flip clip starts at frame 0 immediately
  blend S   reference is prefixed with S seconds blending stand pose -> frame 0 (smoothstep),
            so the policy first tracks the transition, then the clip

The stand pose comes from an .npy of 29 SDK-ordered joint angles (e.g. unitree_rl_lab's
velocity policy default pose). The pelvis is lowered so the lowest foot collision touches
the floor. Not a training condition: this measures how far the current policy is from it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from unidr_g1_deploy.bundle import OnnxPolicy, ReferenceMotion, load_bundle
from unidr_g1_deploy.controller import ControllerConfig, Mode, MotionController
from unidr_g1_deploy.g1 import NUM_JOINTS
from unidr_g1_deploy.math3d import quat_slerp, tilt_angle, yaw_quat
from unidr_g1_deploy.sim import SimRobot, reference_initial_state


def with_blend_prefix(ref: ReferenceMotion, stand: np.ndarray, seconds: float) -> ReferenceMotion:
    n = int(round(seconds * ref.fps))
    tau = np.arange(n) / max(n - 1, 1)
    s = (3 * tau**2 - 2 * tau**3)[:, None]
    pos = (1 - s) * stand + s * ref.joint_pos[0]
    vel = np.gradient(pos, axis=0) * ref.fps
    upright = yaw_quat(ref.pelvis_quat[0])
    anchor = quat_slerp(yaw_quat(ref.anchor_quat[0]), ref.anchor_quat[0], s[:, 0])
    pelvis = quat_slerp(upright, ref.pelvis_quat[0], s[:, 0])
    return ReferenceMotion(
        ref.fps,
        np.concatenate((pos, ref.joint_pos)),
        np.concatenate((vel, ref.joint_vel)),
        np.concatenate((pelvis, ref.pelvis_quat)),
        np.concatenate((anchor, ref.anchor_quat)),
        ref.anchor_body_index,
    )


def place_on_floor(robot: SimRobot) -> None:
    m, d = robot.model, robot.data
    mujoco.mj_forward(m, d)
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    lowest = min(
        d.geom_xpos[g, 2]
        - (m.geom_size[g, 0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else 0.0)
        for g in range(m.ngeom)
        if g != floor
        and m.geom_contype[g]
        and "foot" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
    )
    d.qpos[robot.root_q + 2] -= lowest
    mujoco.mj_forward(m, d)


def trial(
    bundle, model: Path, stand: np.ndarray, blend: float | None, noise: float, seed: int, dt=0.005
):
    rng = np.random.default_rng(seed)
    if blend:
        bundle = replace(bundle, reference=with_blend_prefix(bundle.reference, stand, blend))
    robot = SimRobot(model, actuation="position", timestep=dt)
    init = reference_initial_state(bundle.root / "reference_motion.npz", 0)
    init.root_quat = yaw_quat(init.root_quat)  # upright stance
    init.root_lin_vel[:] = 0.0
    init.root_ang_vel[:] = 0.0
    init.joint_vel[:] = 0.0
    init.joint_pos = stand + rng.uniform(-noise, noise, size=NUM_JOINTS)
    robot.reset(init)
    place_on_floor(robot)
    cfg = ControllerConfig(
        tick_dt=dt,
        fixstand_duration=0.0,
        end_mode="passive",
        max_tilt=None,
        max_start_joint_error=10.0,
        max_start_tilt=10.0,
    )
    ctrl = MotionController(bundle, OnnxPolicy(bundle), cfg)
    ctrl.tick(robot.state(0.0), 0.0)
    ctrl.request("stand")
    ctrl.tick(robot.state(0.0), 0.0)
    ctrl.request("start")
    cmd = ctrl.tick(robot.state(0.0), 0.0)
    t, zmax = 0.0, 0.0
    while ctrl.mode is Mode.MIMIC:
        robot.command(cmd)
        robot.step()
        t += dt
        zmax = max(zmax, robot.root_pos[2])
        cmd = ctrl.tick(robot.state(t), t)
    z, tilt = robot.root_pos[2], tilt_angle(robot.root_pose[3:7])
    return dict(
        standing=bool(z > 0.6 and tilt < 0.5),
        max_z=round(float(zmax), 3),
        final_z=round(float(z), 3),
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--stand", type=Path, required=True)
    p.add_argument("--trials", type=int, default=5)
    a = p.parse_args()
    stand = np.load(a.stand)
    bundle = load_bundle(a.bundle, hold=2.0)
    for blend in (None, 1.0, 2.0):
        for noise in (0.0, 0.03):
            runs = [
                trial(bundle, a.model, stand, blend, noise, s)
                for s in range(a.trials if noise else 1)
            ]
            ok = sum(r["standing"] for r in runs)
            label = "instant" if blend is None else f"blend {blend:.0f}s"
            print(
                json.dumps(
                    {
                        "start": label,
                        "joint_noise": noise,
                        "land_and_stand": f"{ok}/{len(runs)}",
                        "max_z": [r["max_z"] for r in runs],
                    }
                ),
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
