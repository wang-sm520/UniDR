"""Known-pose and clip-boundary contracts for the 839-D mimic actor."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from unilab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from unilab.tasks.motion_tracking.common import mimic_observations as mdp
from unilab.tasks.motion_tracking.common.motion_loader import MotionLoader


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
    yaw = 0.13 * np.arange(10)
    command.motion.body_quat_w[:, 1, 0] = np.cos(yaw / 2)
    command.motion.body_quat_w[:, 1, 3] = np.sin(yaw / 2)
    roll = np.array([np.pi / 2, -np.pi / 3])
    command.robot_body_quat_w[:, 1, 0] = np.cos(roll / 2)
    command.robot_body_quat_w[:, 1, 1] = np.sin(roll / 2)
    term = mdp.ref_root_ori_future_b(ObservationTermCfg(func=mdp.ref_root_ori_future_b), env)
    frames = np.array([[0, 0, 0, 0, 1, 2, 3, 4], [5, 5, 7, 9, 9, 9, 9, 9]])
    # Independently multiply Rx(-roll) @ Rz(yaw), then flatten its first two columns.
    c, s = np.cos(yaw[frames]), np.sin(yaw[frames])
    cr, sr = np.cos(roll)[:, None], np.sin(roll)[:, None]
    expected = np.stack((c, -s, cr * s, cr * c, -sr * s, -sr * c), axis=-1)
    np.testing.assert_allclose(term(env), expected.reshape(2, 48), atol=2e-7)


def test_future_position_uses_reference_current_yaw_xy_displacement_and_absolute_height(
    reference,
) -> None:
    env, command = reference
    yaw = 0.11 * np.arange(10)
    command.motion.body_quat_w[:, 1, 0] = np.cos(yaw / 2)
    command.motion.body_quat_w[:, 1, 3] = np.sin(yaw / 2)
    command.motion.body_pos_w[:, 1, 0] = 10 + np.arange(10)
    command.motion.body_pos_w[:, 1, 1] = 20 + 0.2 * np.arange(10) ** 2
    command.motion.body_pos_w[:, 1, 2] = 30 + np.arange(10) / 10
    cfg = ObservationTermCfg(func=mdp.ref_root_pos_future_local)
    term = mdp.ref_root_pos_future_local(cfg, env)
    frames = np.array([[0, 0, 0, 0, 1, 2, 3, 4], [5, 5, 7, 9, 9, 9, 9, 9]])
    current = command.time_steps[:, None]
    dx = frames - current
    dy = 0.2 * (frames**2 - current**2)
    c, s = np.cos(yaw[current]), np.sin(yaw[current])
    expected = np.stack((c * dx + s * dy, -s * dx + c * dy, 30 + 0.1 * frames), axis=-1)
    result = term(env)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected.reshape(2, 24), atol=2e-6)
    command.robot_body_quat_w[:] = [0, 1, 0, 0]
    np.testing.assert_array_equal(term(env), result)


@pytest.mark.parametrize("times", [(0, 1), (189, 191), (206, 208), (223, 224)])
def test_original_225_frame_reference_clamps_all_future_windows(reference, times) -> None:
    env, command = reference
    # NPZ body 0 is world, body 1 is pelvis; the fixture also binds pelvis at index 1.
    command.motion = MotionLoader("motions/g1/flip_360_001__A304.npz", np.array([0, 1]))
    motion = command.motion
    assert motion.num_frames == 225
    assert motion.fps == 50
    command.sampler.current_clip_indices[:] = 0
    command.time_steps[:] = times
    frames = np.clip(np.array(times)[:, None] + np.array(mdp.FUTURE_STEPS), 0, 224)
    joints = mdp.ref_joint_pos_future(ObservationTermCfg(func=mdp.ref_joint_pos_future), env)
    np.testing.assert_array_equal(joints(env), motion.joint_pos[frames].reshape(2, 232))

    orientation = mdp.ref_root_ori_future_b(ObservationTermCfg(func=mdp.ref_root_ori_future_b), env)
    xyzw = motion.body_quat_w[frames, 1][..., [1, 2, 3, 0]]
    matrices = Rotation.from_quat(xyzw.reshape(-1, 4)).as_matrix().reshape(2, 8, 3, 3)
    np.testing.assert_allclose(
        orientation(env), matrices[..., :2].reshape(2, 48), atol=1e-6, rtol=0
    )

    position = mdp.ref_root_pos_future_local(
        ObservationTermCfg(func=mdp.ref_root_pos_future_local), env
    )
    current_rotation = Rotation.from_quat(
        motion.body_quat_w[np.array(times), 1][:, [1, 2, 3, 0]]
    ).as_matrix()
    heading = current_rotation[:, :2, 0].copy()
    vertical = np.linalg.norm(heading, axis=-1) <= 0.1
    heading[vertical] = (
        current_rotation[vertical, :2, 2]
        * np.where(current_rotation[vertical, 2, 0] < 0, 1, -1)[:, None]
    )
    yaw = np.arctan2(heading[:, 1], heading[:, 0])
    anchor = motion.body_pos_w[np.array(times), 1].copy()
    anchor[:, 2] = 0
    displacement = motion.body_pos_w[frames, 1] - anchor[:, None]
    expected = np.stack(
        [Rotation.from_euler("z", -angle).apply(delta) for angle, delta in zip(yaw, displacement)]
    )
    np.testing.assert_allclose(position(env), expected.reshape(2, 24), atol=1e-6, rtol=0)


def test_actor_layout_is_839_and_preserves_sensor_action_reset_semantics(reference) -> None:
    env, _ = reference
    terms = {
        "ref_joint_pos_future": ObservationTermCfg(func=mdp.ref_joint_pos_future),
        "ref_root_ori_future_b": ObservationTermCfg(func=mdp.ref_root_ori_future_b),
        "ref_root_pos_future_local": ObservationTermCfg(func=mdp.ref_root_pos_future_local),
    }
    widths = {"gyro": 3, "gravity": 3, "joint_pos": 29, "joint_vel": 29, "prev_actions": 29}
    env.sensors = {
        name: (1000 * i + 100 * np.arange(2)[:, None] + np.arange(width)[None]).astype(np.float32)
        for i, (name, width) in enumerate(widths.items())
    }
    env.sensors["prev_actions"][:] = 0
    for name in widths:
        terms[name] = ObservationTermCfg(
            func=lambda owner, name=name: owner.sensors[name],
            history_lags=[0, 1, 2] if name == "prev_actions" else list(mdp.HISTORY_LAGS),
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
    samples = [{name: values.copy() for name, values in env.sensors.items()}]
    for step in range(20):
        if step:
            for values in env.sensors.values():
                values += 7
            samples.append({name: values.copy() for name, values in env.sensors.items()})
            actor = manager.compute(update_history=True)["actor"]
        offset = 304
        for name, width in widths.items():
            lags = [0, 1, 2] if name == "prev_actions" else mdp.HISTORY_LAGS
            expected = np.stack([samples[max(0, step - lag)][name] for lag in lags], axis=1)
            end = offset + len(lags) * width
            np.testing.assert_array_equal(actor[:, offset:end], expected.reshape(2, -1))
            offset = end
        assert offset == 839
    previous_other_row = actor[0].copy()
    manager.reset(np.array([1]))
    for values in env.sensors.values():
        values[1] = -values[1]
    env.sensors["prev_actions"][1] = 0
    reset = manager.compute(update_history=True, env_ids=np.array([1]))["actor"]
    offset = 304
    for name, width in widths.items():
        count = 3 if name == "prev_actions" else 7
        end = offset + count * width
        np.testing.assert_array_equal(
            reset[:, offset:end], np.tile(env.sensors[name][1], count)[None]
        )
        offset = end
    # A scoped reset must leave the other row at exactly the same temporal position.
    np.testing.assert_array_equal(manager.compute()["actor"][0], previous_other_row)


def test_future_observations_reject_timebase_mismatch(reference) -> None:
    env, _ = reference
    env.step_dt = 0.01
    with pytest.raises(ValueError, match="one motion frame per control step"):
        mdp.ref_joint_pos_future(ObservationTermCfg(func=mdp.ref_joint_pos_future), env)
