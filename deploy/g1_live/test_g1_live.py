"""Unit & real two-process DDS MuJoCo closed-loop verification for g1-live."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

LIVE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIVE_DIR))

from g1_live_controller import G1LiveController, OFFICIAL_FIXSTAND_POSE, _tilt_from_quat_tuple
from unidr_g1_deploy.g1 import NUM_JOINTS, RemoteState
from unidr_g1_deploy.observation import RobotState

SIM_BASE = Path("/Users/amiao/G1-Sim2Sim")
WALK_DIR = SIM_BASE / "policies" / "walk"
DANCE_DIR = SIM_BASE / "policies" / "dance"
FLIP_DIR = SIM_BASE / "policies" / "flip"


def make_state(q: np.ndarray, stamp: float, quat=(1.0, 0.0, 0.0, 0.0)) -> RobotState:
    return RobotState(
        pelvis_quat=np.array(quat, dtype=np.float64),
        gyro=np.zeros(3, dtype=np.float64),
        joint_pos=q.copy(),
        joint_vel=np.zeros(NUM_JOINTS, dtype=np.float64),
        stamp=stamp,
    )


def make_remote(buttons=(), lx=0.0, ly=0.0, rx=0.0, ry=0.0) -> RemoteState:
    return RemoteState(frozenset(buttons), lx, rx, ry, ly)


def test_unit_controller_safety_and_fast_hold():
    ctrl = G1LiveController(WALK_DIR, DANCE_DIR, FLIP_DIR, tick_dt=0.002, manage_gc=False)
    q0 = OFFICIAL_FIXSTAND_POSE.copy()
    t = 10.0

    # 1. Startup in PASSIVE, arm bindings with empty release.
    cmd, _, _ = ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.mode == "passive"
    assert np.all(cmd.kp == 0.0)

    # 2. L2+up enters FIXSTAND targeting OFFICIAL_FIXSTAND_POSE (NOT flip[0]!).
    t += 0.002
    cmd, _, _ = ctrl.step(t, t, make_remote(("L2", "up")), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.mode == "fixstand"
    assert np.allclose(ctrl.ctrl._interp_to, OFFICIAL_FIXSTAND_POSE), "FixStand must use official upright pose!"

    # Release buttons, wait 3.1s, press L1+up -> LOCO.
    t += 3.1
    ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    t += 0.002
    cmd0, _, ran = ctrl.step(t, t, make_remote(("L1", "up")), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.mode == "loco"
    assert ran is True

    # 3. Verify fast-hold path: ticks 1..9 MUST return exact same MotorCommand object & not call get_full_state!
    called = [0]
    def boom_state():
        called[0] += 1
        return make_state(q0, t)

    t += 0.002
    ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), boom_state)
    for k in range(2, 10):
        t += 0.002
        cmd_k, _, ran_k = ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), boom_state)
        assert cmd_k is cmd0, f"tick {k} should reuse cached MotorCommand"
        assert ran_k is False
    assert called[0] == 0, f"Fast hold ticks must not decode full state, called={called[0]}"

    # 4. Verify stick velocity mapping (+ly, -lx, -rx) on 50 Hz tick.
    t += 0.002  # tick 10 -> 50 Hz policy step
    ctrl.step(t, t, make_remote(lx=0.5, ly=1.0, rx=-0.5), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.gait.command[0] > 0.0, "forward +ly must give +lin_vel_x"
    assert ctrl.gait.command[1] < 0.0, "right +lx must give -lin_vel_y"
    assert ctrl.gait.command[2] > 0.0, "left -rx must give +ang_vel_z"

    # Center stick for 0.6s then trigger F1+A -> DANCE.
    t += 0.02
    ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    t += 0.6
    ctrl.step(t, t, make_remote(("F1", "A")), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.mode == "dance"

    # 5. Early abort DANCE -> LOCO via L1+up.
    t += 0.002
    ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    t += 0.002
    ctrl.step(t, t, make_remote(("L1", "up")), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.mode == "loco"
    assert np.allclose(ctrl.gait.command, 0.0)

    # 6. Center 0.6s, enter FLIP via F1+X, verify 180 deg inversion is ALLOWED during flip!
    t += 0.02
    ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    t += 0.6
    ctrl.step(t, t, make_remote(("F1", "X")), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.mode == "flip"
    inverted_quat = (0.0, 1.0, 0.0, 0.0)  # 180 deg pitch/roll
    assert abs(_tilt_from_quat_tuple(inverted_quat) - math.pi) < 1e-6
    for _ in range(25):
        t += 0.002
        ctrl.step(t, t, make_remote(), inverted_quat, lambda: make_state(q0, t, inverted_quat))
        assert ctrl.mode == "flip", "Inversion must be allowed during FLIP"

    # 7. L2+B mid-flip on an intermediate hold tick MUST immediately enter PASSIVE!
    t += 0.002
    cmd_stop, _, _ = ctrl.step(t, t, make_remote(("L2", "B")), inverted_quat, lambda: make_state(q0, t, inverted_quat))
    assert ctrl.mode == "passive"
    assert np.all(cmd_stop.kp == 0.0)

    # 8. After returning to LOCO (from flip), > 1.0 rad tilt MUST immediately drop to PASSIVE even on hold tick!
    t += 0.02
    ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    t += 0.002
    ctrl.step(t, t, make_remote(("L2", "up")), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    t += 3.1
    ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    t += 0.002
    ctrl.step(t, t, make_remote(("L1", "up")), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.mode == "loco"
    t += 0.002
    tilted = (math.cos(1.2 / 2), math.sin(1.2 / 2), 0.0, 0.0)  # 1.2 rad > 1.0 rad
    ctrl.step(t, t, make_remote(), tilted, lambda: make_state(q0, t, tilted))
    assert ctrl.mode == "passive", "Tilt > 1.0 rad in LOCO must drop to PASSIVE immediately on hold tick"

    # 9. Stale state (> 0.1s) drops to PASSIVE.
    t += 0.02
    ctrl.step(t, t, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    t += 0.002
    ctrl.step(t, t, make_remote(("L2", "up")), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t))
    assert ctrl.mode == "fixstand"
    t += 0.2
    ctrl.step(t, t - 0.15, make_remote(), (1.0, 0.0, 0.0, 0.0), lambda: make_state(q0, t - 0.15))
    assert ctrl.mode == "passive"

    print("UNIT_TESTS_PASSED", flush=True)


def test_real_dds_mujoco_closed_loop():
    """Two-process Unitree DDS closed-loop test: MuJoCo bridge + live_runner.py --sim."""
    import os

    out_dir = LIVE_DIR.parent / "mac-sim2sim-test"
    out_dir.mkdir(parents=True, exist_ok=True)
    bridge_npz = out_dir / "bridge.npz"

    env = os.environ.copy()
    deploy_pkg = "/Users/amiao/orca/workspaces/UniLab/unidr-dance-mimiclite-c5/deploy"
    env["PYTHONPATH"] = f"{LIVE_DIR}:{deploy_pkg}:{SIM_BASE / 'lib'}:{SIM_BASE / 'sdk'}"
    env["CYCLONEDDS_HOME"] = str(SIM_BASE / "runtime" / "dds")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env.pop("CYCLONEDDS_URI", None)

    py = str(SIM_BASE / ".venv" / "bin" / "python")
    # Sequence on real MuJoCo DDS bridge (domain 1, lo):
    # 0.5s: L2+up (FixStand official upright pose, 3s)
    # 4.0s: L1+up (LOCO balance)
    # 4.2s: band release (robot stands freely on MuJoCo floor!)
    # 6.0s: F1+A  (Dance 869 frames, 17.38s -> ends ~23.4s back in LOCO)
    # 25.5s: F1+X (Flip 224 frames, 4.48s -> ends ~30.0s back in LOCO)
    # 33.0s: quit -> 0.8s PASSIVE damping
    bridge_cmd = [
        py,
        "-m",
        "unidr_g1_deploy.bridge",
        "--model",
        str(SIM_BASE / "scene" / "scene_flat.xml"),
        "--bundle",
        str(DANCE_DIR),
        "--dt",
        "0.002",
        "--band-release",
        "4.3",
        "--duration",
        "35.0",
        "--remote-script",
        "0.5:L2+up,4.0:L1+up,6.0:F1+A,25.5:F1+X",
        "--domain",
        "1",
        "--interface",
        "lo0",
        "--output",
        str(bridge_npz),
    ]
    runner_cmd = [
        py,
        str(LIVE_DIR / "live_runner.py"),
        "--sim",
        "--walk",
        str(WALK_DIR),
        "--dance",
        str(DANCE_DIR),
        "--flip-bundle",
        str(FLIP_DIR),
        "--domain",
        "1",
        "--interface",
        "lo0",
        "--seconds",
        "33.5",
        "--no-keyboard",
        "--log-dir",
        str(out_dir / "logs"),
    ]

    bridge_proc = subprocess.Popen(
        bridge_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    time.sleep(1.2)
    runner_res = subprocess.run(
        runner_cmd, env=env, capture_output=True, text=True, timeout=60
    )
    bridge_out, _ = bridge_proc.communicate(timeout=20)

    (out_dir / "runner.log").write_text(runner_res.stdout + "\nSTDERR:\n" + runner_res.stderr)
    (out_dir / "bridge.log").write_text(bridge_out)

    assert runner_res.returncode == 0, f"runner failed:\n{runner_res.stdout}\n{runner_res.stderr}"
    assert bridge_proc.returncode == 0, f"bridge failed:\n{bridge_out}"

    summary_line = [ln for ln in runner_res.stdout.splitlines() if ln.startswith("SUMMARY ")][-1]
    summary = json.loads(summary_line.removeprefix("SUMMARY "))
    assert summary["lowcmd_writer"] is True
    assert summary["mimic_frames"] == {"dance": 869, "flip": 224}, f"Unexpected frames: {summary['mimic_frames']}"
    seq = [tr["to"] for tr in summary["transitions"]]
    assert seq == ["fixstand", "loco", "dance", "loco", "flip", "loco"], f"Unexpected transitions: {seq}"

    # Verify physical robot stayed upright after landing in LOCO (last 1s before quit: t=32.0..33.0)!
    data = np.load(bridge_npz)
    qpos = data["qpos"]
    ct = data["controller_time"]
    mask = (ct >= 31.5) & (ct <= 33.0)
    assert np.any(mask)
    pelvis_z = qpos[mask, 2]
    quats = qpos[mask, 3:7]
    tilts = [
        _tilt_from_quat_tuple((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        for q in quats
    ]
    min_z = float(np.min(pelvis_z))
    max_tilt = float(np.max(tilts))
    # Also check peak inversion during flip (25.5..30.0s)!
    flip_mask = (ct >= 25.5) & (ct <= 30.0)
    flip_tilts = [
        _tilt_from_quat_tuple((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        for q in qpos[flip_mask, 3:7]
    ]
    peak_flip_deg = float(np.degrees(np.max(flip_tilts)))

    result = {
        "dds_sim2sim_passed": True,
        "transitions": seq,
        "mimic_frames": summary["mimic_frames"],
        "dds_states": summary["dds_states"],
        "dds_cmds": summary["dds_cmds"],
        "peak_flip_tilt_deg": round(peak_flip_deg, 1),
        "post_landing_min_pelvis_z_m": round(min_z, 3),
        "post_landing_max_tilt_deg": round(math.degrees(max_tilt), 1),
        "policy_interval": summary["policy_interval"],
    }
    (out_dir / "dds-sim2sim-result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("DDS_SIM2SIM_RESULT", json.dumps(result, ensure_ascii=False), flush=True)
    assert peak_flip_deg > 160.0, f"Flip did not invert! peak={peak_flip_deg}"
    assert min_z > 0.65, f"Robot fell after landing! min_z={min_z}"
    assert math.degrees(max_tilt) < 20.0, f"Robot tilted after landing! max_tilt={math.degrees(max_tilt)}"


if __name__ == "__main__":
    test_unit_controller_safety_and_fast_hold()
    test_real_dds_mujoco_closed_loop()
