"""Known-pose and clip-boundary contracts for the 839-D mimic actor."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from unilab.tasks.motion_tracking.common import mimic_observations as mdp


@pytest.fixture
def reference(monkeypatch):
    q = np.zeros((10, 2, 4), dtype=np.float32)
    q[..., 0] = 1
    motion = SimpleNamespace(
        fps=50,
        clip_offsets=np.array([0, 5]),
        clip_end_frames=np.array([4, 9]),
        joint_pos=(100 * np.arange(10)[:, None] + np.arange(29)[None]).astype(np.float32),
        body_pos_w=np.zeros((10, 2, 3), dtype=np.float32),
        body_quat_w=q,
    )
    command = SimpleNamespace(
        motion=motion,
        sampler=SimpleNamespace(current_clip_indices=np.array([0, 1])),
        time_steps=np.array([0, 9]),
        cfg=SimpleNamespace(body_names=("torso_link", "pelvis")),
        anchor_body_idx=0,
        robot_body_quat_w=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (2, 2, 1)),
    )
    env = SimpleNamespace(num_envs=2, step_dt=0.02, rng=np.random.default_rng(42))
    monkeypatch.setattr(mdp, "_command", lambda owner, name: command)
    return env, command


def test_future_joint_windows_clamp_per_clip_and_flatten_step_first(reference) -> None:
    env, command = reference
    cfg = ObservationTermCfg(func=mdp.ref_joint_pos_future)
    term = mdp.ref_joint_pos_future(cfg, env)
    actual = term(env).reshape(2, 8, 29)
    expected_frames = np.array([[0, 0, 0, 0, 1, 2, 3, 4], [5, 5, 7, 9, 9, 9, 9, 9]])
    np.testing.assert_array_equal(actual, command.motion.joint_pos[expected_frames])
    assert actual.dtype == np.float32


def test_future_orientation_uses_current_robot_frame_and_unilab_rot6d(reference) -> None:
    env, command = reference
    half = np.sqrt(0.5)
    command.motion.body_quat_w[:, 1] = [half, 0, 0, half]  # Reference pelvis yaw +90.
    command.robot_body_quat_w[:, 1] = [half, half, 0, 0]  # Robot pelvis roll +90.
    term = mdp.ref_root_ori_future_b(ObservationTermCfg(func=mdp.ref_root_ori_future_b), env)
    # Rx(-90) @ Rz(+90), first two columns in row-major flatten order.
    expected = np.array([0, -1, 0, 0, -1, 0], dtype=np.float32)
    np.testing.assert_allclose(term(env).reshape(2, 8, 6), np.tile(expected, (2, 8, 1)), atol=2e-7)


def test_future_position_uses_reference_current_yaw_and_displacement(reference) -> None:
    env, command = reference
    half = np.sqrt(0.5)
    command.motion.body_quat_w[:, 1] = [half, 0, 0, half]
    command.motion.body_pos_w[:, 1, 0] = 10 + np.arange(10)
    command.motion.body_pos_w[:, 1, 1] = 20
    command.motion.body_pos_w[:, 1, 2] = 30 + np.arange(10) / 10
    cfg = ObservationTermCfg(func=mdp.ref_root_pos_future_local, params={"future_steps": [0, 1]})
    term = mdp.ref_root_pos_future_local(cfg, env)
    result = term(env).reshape(2, 2, 3)
    np.testing.assert_allclose(result[0], [[0, 0, 0], [0, -1, 0.1]], atol=2e-6)
    np.testing.assert_array_equal(result[1], 0)
    command.robot_body_quat_w[:] = [0, 1, 0, 0]
    np.testing.assert_array_equal(term(env), result.reshape(2, -1))


def test_actor_layout_is_839_and_preserves_sensor_action_reset_semantics(reference) -> None:
    env, _ = reference
    terms = {
        "ref_joint_pos_future": ObservationTermCfg(func=mdp.ref_joint_pos_future),
        "ref_root_ori_future_b": ObservationTermCfg(func=mdp.ref_root_ori_future_b),
        "ref_root_pos_future_local": ObservationTermCfg(func=mdp.ref_root_pos_future_local),
    }
    for name, width in (("gyro", 3), ("gravity", 3), ("joint_pos", 29), ("joint_vel", 29)):
        terms[name] = ObservationTermCfg(
            func=lambda owner, width=width: np.ones((owner.num_envs, width), dtype=np.float32),
            history_lags=list(mdp.HISTORY_LAGS),
        )
    terms["prev_actions"] = ObservationTermCfg(
        func=lambda owner: np.zeros((owner.num_envs, 29), dtype=np.float32),
        history_lags=[0, 1, 2],
    )
    manager = ObservationManager({"actor": ObservationGroupCfg(terms=terms)}, env)
    assert manager.group_obs_term_dim["actor"] == [
        (232,),
        (48,),
        (24,),
        (21,),
        (21,),
        (203,),
        (203,),
        (87,),
    ]
    actor = manager.compute(update_history=True)["actor"]
    assert actor.shape == (2, 839)
    np.testing.assert_array_equal(actor[:, -87:], 0)
    manager.reset(np.array([1]))
    reset = manager.compute(update_history=True, env_ids=np.array([1]))["actor"]
    np.testing.assert_array_equal(reset, actor[1:])


def test_future_observations_reject_timebase_mismatch(reference) -> None:
    env, _ = reference
    env.step_dt = 0.01
    with pytest.raises(ValueError, match="one motion frame per control step"):
        mdp.ref_joint_pos_future(ObservationTermCfg(func=mdp.ref_joint_pos_future), env)
