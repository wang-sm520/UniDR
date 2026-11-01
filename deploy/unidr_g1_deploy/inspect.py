"""Read-only hardware check: print joints, IMU and remote at 2 Hz; never publishes rt/lowcmd.

Use it first on every new robot/session, robot hanging in damping (official app, debug mode):
move each joint by hand and confirm name, sign and limits; tilt the robot and confirm the
IMU tilt/heading; press remote buttons and confirm they are decoded.

    python -m unidr_g1_deploy.inspect --bundle BUNDLE --interface enp3s0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .bundle import load_bundle
from .g1 import G1_29DOF_JOINT_NAMES
from .math3d import quat_normalize, quat_rotate_inverse, tilt_angle, yaw_quat
from .sdk_io import G1LowLevel, init_channels


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--domain", type=int, default=0)
    p.add_argument("--interface", default=None)
    p.add_argument("--seconds", type=float, default=float("inf"))
    args = p.parse_args(argv)

    bundle = load_bundle(args.bundle)
    limits = bundle.joint_limits
    init_channels(args.domain, args.interface)
    io = G1LowLevel(publish=False)
    io.wait_for_state()
    print(f"mode_machine={io.mode_machine} (G1 29-DoF reports 5)")
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        state, remote = io.latest()
        if state is not None:
            q = state.joint_pos
            quat = quat_normalize(state.pelvis_quat)
            gravity = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
            heading = 2 * np.arctan2(yaw_quat(quat)[3], yaw_quat(quat)[0])
            print("\033[2J\033[H", end="")
            print(
                f"pelvis tilt {tilt_angle(quat):6.3f} rad  heading {heading:6.3f} rad  "
                f"gravity_b {np.round(gravity, 3)}  gyro {np.round(state.gyro, 3)}"
            )
            print(f"remote: {sorted(remote.buttons) if remote else None}")
            temp = state.motor_temperature
            for i, name in enumerate(G1_29DOF_JOINT_NAMES):
                lo, hi = limits[i]
                flag = "  OUT OF LIMIT" if not lo <= q[i] <= hi else ""
                t = "" if temp is None else f" {temp[i]:4.0f}C"
                print(
                    f"{i:2d} {name:28s} q {q[i]:+7.3f}  dq {state.joint_vel[i]:+7.3f}  "
                    f"[{lo:+.2f},{hi:+.2f}] start {bundle.reference.joint_pos[0, i]:+.3f}{t}{flag}"
                )
        time.sleep(0.5)
    io.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
