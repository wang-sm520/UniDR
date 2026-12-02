"""Real-time DDS MuJoCo simulator: the deploy runtime talks to it exactly as to the robot.

Publishes ``rt/lowstate`` (unitree_hg) every physics step and applies the latest
``rt/lowcmd`` as per-substep motor PD (see ``sim.py``). The remote can be scripted
(``--remote-script '0.5:L2+up,5:R1+X'``) and a virtual gantry holds the pelvis until
``--band-release``. Ground truth is saved for offline metrics.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from .bundle import load_bundle
from .controller import MotorCommand
from .g1 import HG_MOTOR_SLOTS, NUM_JOINTS, RemoteState
from .sdk_io import TOPIC_LOWCMD, TOPIC_LOWSTATE, TOPIC_SECONDARY_IMU, init_channels
from .sim import SimRobot, reference_initial_state


def parse_remote_script(text: str | None) -> list[tuple[float, frozenset[str]]]:
    if not text:
        return []
    items = []
    for part in text.split(","):
        at, keys = part.split(":")
        items.append((float(at), frozenset(keys.split("+"))))
    return sorted(items, key=lambda item: item[0])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="MJCF scene with the G1 29-DoF")
    p.add_argument("--actuation", choices=("position", "torque"), default="position")
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--bundle", type=Path, required=True, help="initial pose = clip start frame")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument(
        "--band-release",
        type=float,
        default=None,
        help="s after controller online; omit = no gantry",
    )
    p.add_argument("--duration", type=float, default=40.0)
    p.add_argument(
        "--remote-script", default=None, help="'t:KEY+KEY,...', t in s after controller online"
    )
    p.add_argument("--press-time", type=float, default=0.2)
    p.add_argument(
        "--bemf-scale",
        type=float,
        default=None,
        help="Optional PMSM back-EMF no-load speed scale (e.g. 0.90; requires --actuation torque)",
    )
    p.add_argument(
        "--extra-torso-mass",
        type=float,
        default=0.0,
        help="Optional extra mass (kg) added to torso_link for hardware stress testing",
    )
    p.add_argument(
        "--gear-fric",
        type=float,
        default=0.0,
        help="Optional extra joint Coulomb friction (Nm) added to all 29 joints",
    )
    p.add_argument("--domain", type=int, default=1)
    p.add_argument("--interface", default="lo")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)

    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import (
        unitree_hg_msg_dds__IMUState_,
        unitree_hg_msg_dds__LowState_,
    )
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowCmd_, LowState_

    bundle = load_bundle(args.bundle)
    robot = SimRobot(
        args.model,
        actuation=args.actuation,
        timestep=args.dt,
        bemf_scale=args.bemf_scale,
        extra_torso_mass=args.extra_torso_mass,
        gear_fric=args.gear_fric,
    )
    init = reference_initial_state(bundle.root / "reference_motion.npz", args.start_frame)
    init.root_lin_vel[:] = 0.0  # a robot on a gantry starts at rest
    init.root_ang_vel[:] = 0.0
    init.joint_vel[:] = 0.0
    robot.reset(init)
    if args.band_release is not None:
        robot.band = robot.root_pose

    lock = threading.Lock()
    latest = {
        "cmd": MotorCommand(
            q=init.joint_pos.copy(), kp=np.zeros(NUM_JOINTS), kd=np.zeros(NUM_JOINTS)
        ),
        "count": 0,
    }

    def on_cmd(msg) -> None:
        m = msg.motor_cmd
        enabled = np.array([m[i].mode == 1 for i in range(NUM_JOINTS)], dtype=np.float64)
        cmd = MotorCommand(
            q=np.array([m[i].q for i in range(NUM_JOINTS)]),
            kp=enabled * np.array([m[i].kp for i in range(NUM_JOINTS)]),
            kd=enabled * np.array([m[i].kd for i in range(NUM_JOINTS)]),
            dq=np.array([m[i].dq for i in range(NUM_JOINTS)]),
            tau=enabled * np.array([m[i].tau for i in range(NUM_JOINTS)]),
        )
        with lock:
            latest["cmd"] = cmd
            latest["count"] += 1

    init_channels(args.domain, args.interface)
    pub = ChannelPublisher(TOPIC_LOWSTATE, LowState_)
    pub.Init()
    sec_pub = ChannelPublisher(TOPIC_SECONDARY_IMU, IMUState_)
    sec_pub.Init()
    sub = ChannelSubscriber(TOPIC_LOWCMD, LowCmd_)
    sub.Init(on_cmd, 10)
    msg = unitree_hg_msg_dds__LowState_()
    msg.mode_machine = 5  # G1 29-DoF
    sec_msg = unitree_hg_msg_dds__IMUState_()
    script = parse_remote_script(args.remote_script)

    log = {
        k: []
        for k in (
            "time",
            "controller_time",
            "qpos",
            "qvel",
            "cmd_q",
            "cmd_kp",
            "cmd_kd",
            "tau_applied",
            "cmd_count",
        )
    }
    steps = int(round(args.duration / args.dt))
    start = time.monotonic()
    online_at: float | None = None  # script/gantry clock starts with the first rt/lowcmd
    for step in range(steps):
        with lock:
            cmd, count = latest["cmd"], latest["count"]
        if online_at is None and count > 0:
            online_at = step * args.dt
        t = -1.0 if online_at is None else step * args.dt - online_at
        if robot.band is not None and online_at is not None and t >= args.band_release:
            robot.band = None
        robot.command(cmd)
        robot.step()
        state = robot.state(stamp=0.0)
        msg.tick = step
        msg.imu_state.quaternion = [float(v) for v in state.pelvis_quat]
        msg.imu_state.gyroscope = [float(v) for v in state.gyro]
        for i in range(HG_MOTOR_SLOTS):
            motor = msg.motor_state[i]
            motor.q = float(state.joint_pos[i]) if i < NUM_JOINTS else 0.0
            motor.dq = float(state.joint_vel[i]) if i < NUM_JOINTS else 0.0
            motor.tau_est = float(robot.last_tau[i]) if i < NUM_JOINTS else 0.0
        buttons = frozenset().union(*[b for at, b in script if 0 <= at <= t < at + args.press_time])
        msg.wireless_remote = RemoteState.encode(buttons)
        sec_msg.quaternion = [float(v) for v in state.torso_quat]
        sec_msg.gyroscope = [float(v) for v in state.torso_gyro]
        sec_pub.Write(sec_msg)
        pub.Write(msg)
        log["time"].append(robot.data.time)
        log["controller_time"].append(t)
        log["qpos"].append(robot.data.qpos.copy())
        log["qvel"].append(robot.data.qvel.copy())
        log["cmd_q"].append(cmd.q)
        log["cmd_kp"].append(cmd.kp)
        log["cmd_kd"].append(cmd.kd)
        log["tau_applied"].append(robot.last_tau.copy())
        log["cmd_count"].append(count)
        delay = start + (step + 1) * args.dt - time.monotonic()
        if delay > 0:
            time.sleep(delay)
    sub.Close()
    sec_pub.Close()
    pub.Close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(
        model=str(args.model.resolve()),
        actuation=args.actuation,
        dt=args.dt,
        bemf_scale=args.bemf_scale,
        extra_torso_mass=args.extra_torso_mass,
        gear_fric=args.gear_fric,
        start_frame=args.start_frame,
        band_release=args.band_release,
        remote_script=args.remote_script,
        qadr=robot.qadr.tolist(),
        root_q=robot.root_q,
        wall_time_s=time.monotonic() - start,
    )
    np.savez_compressed(
        args.output, meta=json.dumps(meta), **{k: np.asarray(v) for k, v in log.items()}
    )
    print(f"bridge log: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
