"""FSM and safety behavior of the transport-independent controller (fake policy)."""

from __future__ import annotations

import numpy as np
import pytest
from unidr_g1_deploy.controller import ControllerConfig, Mode, MotionController
from unidr_g1_deploy.g1 import FIXSTAND_KP, PASSIVE_KD, RemoteState
from unidr_g1_deploy.observation import RobotState


class FakePolicy:
    def __init__(self, value: float = 0.0):
        self.calls = 0
        self.value = value

    def __call__(self, obs):
        assert obs.shape == (154,) and obs.dtype == np.float32
        self.calls += 1
        return np.full(29, self.value, dtype=np.float32)


def _state(bundle, q=None, stamp=0.0, quat=(1.0, 0.0, 0.0, 0.0)):
    return RobotState(
        pelvis_quat=np.array(quat, dtype=np.float64),
        gyro=np.zeros(3),
        joint_pos=bundle.reference.joint_pos[0].copy() if q is None else q,
        joint_vel=np.zeros(29),
        stamp=stamp,
    )


def _controller(bundle, policy=None, **kw):
    cfg = ControllerConfig(**{"fixstand_duration": 0.5, "end_frame": 20, **kw})
    return MotionController(bundle, policy or FakePolicy(), cfg)


def _run(ctrl, bundle, t0, t1, dt=0.002, **state_kw):
    t, cmd = t0, None
    while t < t1 - 1e-12:
        cmd = ctrl.tick(_state(bundle, stamp=t, **state_kw), t)
        t += dt
    return t, cmd


def test_starts_passive_with_damping(bundle):
    ctrl = _controller(bundle)
    cmd = ctrl.tick(_state(bundle), 0.0)
    assert ctrl.mode is Mode.PASSIVE
    assert np.all(cmd.kp == 0) and np.allclose(cmd.kd, PASSIVE_KD)


def test_full_sequence_and_policy_rate(bundle):
    policy = FakePolicy()
    ctrl = _controller(bundle, policy)
    ctrl.request("stand")
    t, cmd = _run(ctrl, bundle, 0.0, 1.0)
    assert ctrl.mode is Mode.FIXSTAND and np.allclose(cmd.kp, FIXSTAND_KP)
    ctrl.request("start")
    t, cmd = _run(ctrl, bundle, t, t + 0.1)
    assert ctrl.mode is Mode.MIMIC
    assert policy.calls == 5  # 50 Hz from 500 Hz ticks
    assert np.allclose(cmd.kp, bundle.kp) and np.allclose(cmd.q, bundle.default_joint_pos)
    t, _ = _run(ctrl, bundle, t, t + 0.5)
    assert ctrl.completed and ctrl.mode is Mode.END and policy.calls == 20


def test_start_refused_during_interpolation_or_far_from_pose(bundle):
    ctrl = _controller(bundle)
    ctrl.request("stand")
    t, _ = _run(ctrl, bundle, 0.0, 0.2)
    ctrl.request("start")
    _run(ctrl, bundle, t, t + 0.01)
    assert ctrl.mode is Mode.FIXSTAND
    far = bundle.reference.joint_pos[0] + 0.5
    ctrl.request("start")
    ctrl.tick(_state(bundle, q=far, stamp=2.0), 2.0)
    assert ctrl.mode is Mode.FIXSTAND
    assert "refused" in ctrl.log.events[-1]["reason"]


@pytest.mark.parametrize("fault", ["stale", "tilt", "nan_action", "operator"])
def test_faults_drop_to_passive(bundle, fault):
    policy = FakePolicy(np.nan if fault == "nan_action" else 0.0)
    ctrl = _controller(bundle, policy)
    ctrl.request("stand")
    t, _ = _run(ctrl, bundle, 0.0, 1.0)
    ctrl.request("start")
    if fault == "stale":
        ctrl.tick(_state(bundle, stamp=t - 1.0), t)
    elif fault == "tilt":
        half = 0.6
        ctrl.tick(_state(bundle, stamp=t), t)
        ctrl.tick(_state(bundle, stamp=t, quat=(np.cos(half), np.sin(half), 0, 0)), t + 0.002)
    elif fault == "operator":
        ctrl.tick(_state(bundle, stamp=t), t)
        ctrl.request("passive")
        ctrl.tick(_state(bundle, stamp=t), t + 0.002)
    else:
        ctrl.tick(_state(bundle, stamp=t), t)
    assert ctrl.mode is Mode.PASSIVE
    cmd = ctrl.tick(None, t + 0.004)
    assert np.all(cmd.kp == 0)


def test_targets_follow_policy_beyond_limits_by_default(bundle):
    """Like UniLab training, targets are not clipped unless explicitly requested."""
    for clip, expected in (
        (False, bundle.action_scale * 1e3 + bundle.action_offset),
        (True, bundle.joint_limits[:, 1]),
    ):
        ctrl = _controller(bundle, FakePolicy(1e3), clip_targets=clip)
        ctrl.request("stand")
        t, _ = _run(ctrl, bundle, 0.0, 1.0)
        ctrl.request("start")
        _, cmd = _run(ctrl, bundle, t, t + 0.01)
        assert np.allclose(cmd.q, expected)


def test_remote_roundtrip():
    payload = RemoteState.encode({"L2", "up"})
    state = RemoteState.decode(payload)
    assert state.pressed("L2", "up") and not state.pressed("R1")
    # unitree_mujoco layout: byte 2 = [0,0,L2,R2,select,start,L1,R1] (MSB first)
    assert payload[2] == 0b00100000 and payload[3] == 0b00010000


def test_settle_extension_returns_to_start_stance(bundle_dir):
    from unidr_g1_deploy.bundle import load_bundle
    from unidr_g1_deploy.math3d import quat_conj, quat_mul, yaw_quat

    plain = load_bundle(bundle_dir)
    ext = load_bundle(bundle_dir, settle=(1.0, 2.0))
    n = plain.reference.num_frames
    assert ext.reference.num_frames == n + 50 + 100
    assert np.array_equal(ext.reference.joint_pos[:n], plain.reference.joint_pos)
    assert np.allclose(ext.reference.joint_pos[-1], plain.reference.joint_pos[0])
    assert np.all(ext.reference.joint_vel[n + 50 :] == 0)
    # final torso: frame-0 orientation turned to the clip's final heading
    end_yaw = yaw_quat(plain.reference.anchor_quat[-1])
    final_yaw = yaw_quat(ext.reference.anchor_quat[-1])
    assert 1 - abs(quat_mul(quat_conj(end_yaw), final_yaw)[0]) < 1e-9
    step = np.abs(np.diff(ext.reference.joint_pos[n - 1 :], axis=0)).max()
    assert step < 0.1  # no jump at the junction (smoothstep over 50 frames)


def test_bridge_remote_script_parsing():
    from unidr_g1_deploy.bridge import parse_remote_script
    from unidr_g1_deploy.run import parse_script

    assert parse_remote_script("5:R1+X,0.5:L2+up") == [
        (0.5, frozenset({"L2", "up"})),
        (5.0, frozenset({"R1", "X"})),
    ]
    assert parse_script("1:stand,2:start,30:quit") == [
        (1.0, "stand"),
        (2.0, "start"),
        (30.0, "quit"),
    ]
    with pytest.raises(ValueError):
        parse_script("1:jump")


def test_torque_actuation_requires_small_timestep(g1_xml):
    from unidr_g1_deploy.sim import SimRobot

    scene = g1_xml.parent / "scene_flat.xml"
    with pytest.raises(ValueError, match="2 ms"):
        SimRobot(scene, actuation="torque", timestep=0.005)
    robot = SimRobot(scene, actuation="torque", timestep=0.002)
    assert np.all(robot.model.actuator_ctrlrange[robot.act, 1] == robot.effort)
    assert robot.effort.max() > 100  # knee/hip torque limits, not joint-angle ranges


def test_finish_to_loco_runs_loco_step_immediately_on_handover_tick(bundle):
    """Regression: clip end -> LOCO must compute loco's first target on the exact handover tick,
    never pairing the stale MIMIC target with loco's higher kp/kd for 20 ms."""

    class FakeLoco:
        def __init__(self):
            self.kp = np.full(29, 200.0)
            self.kd = np.full(29, 5.0)
            self.resets = 0
            self.steps = 0
            self.target = np.full(29, 0.123)

        def reset(self, state):
            self.resets += 1

        def step(self, state):
            self.steps += 1
            return self.target.copy()

    loco = FakeLoco()
    policy = FakePolicy(value=2.0)  # distinct non-zero mimic target
    cfg = ControllerConfig(tick_dt=0.010, fixstand_duration=0.02, end_frame=2, end_mode="loco")
    ctrl = MotionController(bundle, policy, cfg, locomotion=loco)
    ctrl.request("stand")
    ctrl.tick(_state(bundle, stamp=0.0), 0.0)
    ctrl.tick(_state(bundle, stamp=0.03), 0.03)
    ctrl.request("start")
    # Frame 0 (t=0.04, 0.05), Frame 1 (t=0.06, 0.07) -> _frame reaches end_frame=2
    for i in range(4):
        t = 0.04 + i * 0.01
        cmd = ctrl.tick(_state(bundle, stamp=t), t)
        assert ctrl.mode is Mode.MIMIC
        assert np.allclose(cmd.kp, bundle.kp)
    assert policy.calls == 2 and loco.steps == 0

    # Handover tick (t=0.08): MUST switch to LOCO and immediately run loco.step()!
    cmd_handover = ctrl.tick(_state(bundle, stamp=0.08), 0.08)
    assert ctrl.completed and ctrl.mode is Mode.LOCO
    assert loco.resets == 1 and loco.steps == 1
    assert np.allclose(cmd_handover.kp, loco.kp)
    assert np.allclose(cmd_handover.q, loco.target)

    # Next hold tick (t=0.09): holds loco.target without stepping again.
    cmd_hold = ctrl.tick(_state(bundle, stamp=0.09), 0.09)
    assert loco.steps == 1 and np.allclose(cmd_hold.q, loco.target)

    # Next policy tick (t=0.10, exactly 20 ms after handover): runs loco.step() #2!
    cmd_step2 = ctrl.tick(_state(bundle, stamp=0.10), 0.10)
    assert loco.steps == 2 and np.allclose(cmd_step2.q, loco.target)
