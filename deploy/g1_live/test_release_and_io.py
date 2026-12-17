"""Unit tests for g1_live_io.py (MotionSwitcher release, fast decode, CRC cache)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

LIVE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIVE_DIR))

from g1_live_io import (
    decode_remote_fast,
    decode_robot_state,
    gravity_angle_diff_deg,
    pelvis_from_torso_imu,
    pelvis_quat_from_torso_quat,
    release_motion_mode,
)
from unidr_g1_deploy.g1 import NUM_JOINTS, WAIST_PITCH, WAIST_ROLL, WAIST_YAW, RemoteState
from unidr_g1_deploy.math3d import quat_normalize, torso_quat


def test_decode_remote_and_state():
    payload = RemoteState.encode({"F1", "X", "L2"})
    import struct
    payload[4:16] = list(struct.pack("<3f", 0.25, -0.5, 0.1))
    payload[20:24] = list(struct.pack("<f", 0.75))
    r = decode_remote_fast(payload)
    assert r.buttons == frozenset({"F1", "X", "L2"})
    assert abs(r.lx - 0.25) < 1e-6
    assert abs(r.rx - (-0.5)) < 1e-6
    assert abs(r.ry - 0.1) < 1e-6
    assert abs(r.ly - 0.75) < 1e-6

    class FakeMotor:
        def __init__(self, i):
            self.q = float(i) * 0.01
            self.dq = -float(i) * 0.02
            self.temperature = [30 + i, 35 + i]
            self.tau_est = float(i) * 0.5

    class FakeImu:
        quaternion = [1.0, 0.0, 0.0, 0.0]
        gyroscope = [0.1, -0.2, 0.3]

    class FakeMsg:
        imu_state = FakeImu()
        motor_state = [FakeMotor(i) for i in range(35)]
        wireless_remote = payload

    st = decode_robot_state(FakeMsg(), 123.45)
    assert st.stamp == 123.45
    assert st.joint_pos.shape == (NUM_JOINTS,)
    assert abs(st.joint_pos[5] - 0.05) < 1e-9
    assert abs(st.motor_temperature[5] - 40.0) < 1e-9
    assert abs(st.motor_tau_est[4] - 2.0) < 1e-9


def test_release_motion_mode_retries():
    calls = {"check": 0, "release": 0}

    class FakeMSC:
        def SetTimeout(self, _t):
            pass

        def Init(self):
            pass

        def CheckMode(self):
            calls["check"] += 1
            if calls["check"] <= 2:
                return 0, {"form": "0", "name": "ai"}
            return 0, {"form": "0", "name": ""}

        def ReleaseMode(self):
            calls["release"] += 1
            return 0, None

    mod_name = "unitree_sdk2py.comm.motion_switcher.motion_switcher_client"
    saved = sys.modules.get(mod_name)
    fake_mod = types.ModuleType(mod_name)
    fake_mod.MotionSwitcherClient = FakeMSC
    sys.modules[mod_name] = fake_mod
    try:
        res = release_motion_mode(timeout=1.0, max_attempts=5, sleep_s=0.01)
        assert res["released"] is True
        assert res["attempts"] == 2
        assert res["initial"]["name"] == "ai"
        assert res["final"]["name"] == ""
        assert calls["release"] == 2
    finally:
        if saved is not None:
            sys.modules[mod_name] = saved
        else:
            sys.modules.pop(mod_name, None)

    print("IO_UNIT_TESTS_PASSED", flush=True)


def test_torso_imu_to_pelvis_ik_and_fail_closed():
    import math

    rng = np.random.default_rng(123)
    for _ in range(50):
        pq_true = rng.normal(size=4)
        pq_true /= np.linalg.norm(pq_true)
        wq = rng.uniform([-2.0, -0.5, -0.5], [2.0, 0.5, 0.5])
        wdq = rng.uniform(-12.0, 12.0, size=3)
        pw_true = rng.uniform(-12.0, 12.0, size=3)

        # Forward kinematics: pelvis -> torso
        tq_true = quat_normalize(torso_quat(pq_true, wq))
        wy, wr, wp = wq
        dwy, dwr, dwp = wdq
        cy, sy = math.cos(wy), math.sin(wy)
        cr, sr = math.cos(wr), math.sin(wr)
        w_waist_p = np.array([dwr * cy - dwp * sy * cr, dwr * sy + dwp * cy * cr, dwy + dwp * sr])
        # R_p2t^T * (pw + w_waist_p) = torso body-frame gyro
        from unidr_g1_deploy.math3d import quat_from_axis_angle, quat_mul, quat_rotate_inverse
        q_p2t = quat_mul(
            quat_mul(quat_from_axis_angle((0, 0, 1), wy), quat_from_axis_angle((1, 0, 0), wr)),
            quat_from_axis_angle((0, 1, 0), wp),
        )
        tw_true = quat_rotate_inverse(q_p2t, pw_true + w_waist_p)

        # Inverse kinematics: torso -> pelvis
        pq_rec, pw_rec = pelvis_from_torso_imu(tq_true, tw_true, wq, wdq)
        pq_fast = pelvis_quat_from_torso_quat(tq_true, tuple(wq))
        assert pq_fast is not None
        assert min(float(np.linalg.norm(pq_rec - pq_true)), float(np.linalg.norm(pq_rec + pq_true))) < 1e-12
        assert min(float(np.linalg.norm(np.array(pq_fast) - pq_true)), float(np.linalg.norm(np.array(pq_fast) + pq_true))) < 1e-12
        assert float(np.max(np.abs(pw_rec - pw_true))) < 1e-12
        assert gravity_angle_diff_deg(pq_rec, pq_true) < 1e-5

    # Fail-closed checks on NaN / zero-norm
    assert pelvis_quat_from_torso_quat([0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.0)) is None
    assert pelvis_quat_from_torso_quat([float("nan"), 0.0, 0.0, 0.0], (0.0, 0.0, 0.0)) is None
    try:
        pelvis_from_torso_imu([1.0, 0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], np.zeros(3), np.zeros(3))
        raise AssertionError("Expected ValueError on NaN torso gyro")
    except ValueError:
        pass

    # decode_robot_state with secondary_imu_msg overrides pelvis_quat/gyro & round-trips torso_quat
    class FakeMotor:
        def __init__(self, q=0.0, dq=0.0):
            self.q = q
            self.dq = dq
            self.temperature = [30.0, 30.0]
            self.tau_est = 0.0

    class FakeImu:
        def __init__(self, q, g):
            self.quaternion = q
            self.gyroscope = g

    motors = [FakeMotor() for _ in range(35)]
    motors[WAIST_YAW].q, motors[WAIST_ROLL].q, motors[WAIST_PITCH].q = 0.25, -0.15, 0.35
    motors[WAIST_YAW].dq, motors[WAIST_ROLL].dq, motors[WAIST_PITCH].dq = 1.0, -2.0, 3.0
    pq_true = quat_normalize(np.array([0.8, 0.1, -0.5, 0.3]))
    tq_true = quat_normalize(torso_quat(pq_true, np.array([0.25, -0.15, 0.35])))

    class FakeMsg:
        # Deliberately saturated/corrupted pelvis IMU
        imu_state = FakeImu([1.0, 0.0, 0.0, 0.0], [0.0, -8.725, 0.0])
        motor_state = motors
        wireless_remote = RemoteState.encode(set())

    sec_msg = FakeImu(tq_true.tolist(), [0.0, -11.5, 0.0])
    st = decode_robot_state(FakeMsg(), 5.0, secondary_imu_msg=sec_msg)
    assert gravity_angle_diff_deg(st.pelvis_quat, pq_true) < 1e-6
    assert gravity_angle_diff_deg(st.torso_quat, tq_true) < 1e-6
    assert st.torso_gyro is not None and abs(float(st.torso_gyro[1]) - (-11.5)) < 1e-9
    assert abs(st.gyro[1]) > 10.0  # unsaturated!


def test_resolve_site_bundles_v2_and_legacy():
    from live_runner import resolve_site_bundles

    site = Path("/home/unitree/unidr-deploy/site-20261130")
    for alias in (
        "v2-exp3-unidr",
        "v2-exp3-isaacsim",
        "v2-exp2-unidr",
        "v2-exp2-isaacsim",
        "v2-exp1-unidr",
        "v2-exp1-isaacsim",
    ):
        walk, dance, flip = resolve_site_bundles(site, None, None, None, alias)
        assert walk == site / "g1-field-20261130" / "loco-v0"
        assert dance == site / "dance-154" / "bundle"
        assert flip == site / "flip-v2" / f"{alias}-9999"

    _, _, legacy = resolve_site_bundles(site, None, None, None, "four-c5-s1")
    assert legacy == site / "g1-field-20261130" / "policies" / "four-c5-s1"


if __name__ == "__main__":
    test_decode_remote_and_state()
    test_torso_imu_to_pelvis_ik_and_fail_closed()
    test_resolve_site_bundles_v2_and_legacy()
    test_release_motion_mode_retries()
