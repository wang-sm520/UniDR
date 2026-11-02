"""The opt-in flip actor must retain its deployable dimensions across resets."""

from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from unilab.base.config_adapter import BackendAdapter
from unilab.base.env_factory import registry_env_factory

ROOT = Path(__file__).parents[2]


def mimic_owner():
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        return compose("config", ["task=g1_flip_tracking/unidr_mimic"])


def make_mimic_env(num_envs=2, *, noisy=False):
    owner = mimic_owner()
    owner.env.observations.actor.enable_corruption = noisy
    override = BackendAdapter(owner, root_dir=ROOT, algo_name="ppo").build_task_env_cfg_override()
    return registry_env_factory("G1FlipTracking", "mujoco")(num_envs, override)


def test_mimic_actor_dimensions_and_partial_reset():
    env = make_mimic_env()
    try:
        obs, _ = env.reset(seed=47)
        assert env.obs_groups_spec == {"obs": 839, "critic": 286}
        assert obs["obs"].shape == (2, 839)
        manager = env.observation_manager
        assert manager.active_terms["actor"] == [
            "ref_joint_pos_future",
            "ref_root_ori_future_b",
            "ref_root_pos_future_local",
            "root_ang_vel_history",
            "projected_gravity_history",
            "joint_pos_history",
            "joint_vel_history",
            "prev_actions",
        ]
        for step in range(20):
            env.step(np.full((2, 29), 0.001 * step, dtype=np.float32))
        history = manager._group_obs_term_history_buffer["actor"]
        before = {key: buf.buffer.copy() for key, buf in history.items()}
        obs, _ = env.reset(env_ids=np.array([0], dtype=np.int32))
        assert obs["obs"].shape == (1, 839)
        for key, buf in history.items():
            np.testing.assert_array_equal(buf.buffer[1], before[key][1])
            np.testing.assert_array_equal(
                buf.buffer[0], np.repeat(buf.buffer[0, :1], buf.max_length, axis=0)
            )
        np.testing.assert_array_equal(obs["obs"][0, -87:], 0)
    finally:
        env.close()


def test_mimic_mixed_start_and_joint_velocity_perturbation():
    env = make_mimic_env(64)
    try:
        env.reset(seed=20261102)
        command = env.command_manager.get_term("motion")
        frames = command.sampler.sample_frames(np.tile(np.arange(64), 1000))
        # The uniform branch can also select frame zero: p = .3 + .7 / 350.
        assert abs(np.mean(frames == 0) - (0.3 + 0.7 / 350)) < 0.01
        assert frames.min() == 0 and frames.max() == 349
        env.reset()
        noise = command.robot.data.joint_vel - command.motion.joint_vel[command.time_steps]
        assert np.max(np.abs(noise)) <= 0.100001
        assert np.std(noise) > 0.04
        print(f"start_frame_zero_fraction={np.mean(frames == 0):.6f}; samples={len(frames)}")
        print(f"joint_velocity_noise_max={np.max(np.abs(noise)):.8f}")
    finally:
        env.close()


def test_mimic_delay_sampling_is_per_episode():
    env = make_mimic_env(64)
    try:
        env.reset(seed=20261102)
        action = env.action_manager.get_term("joint_pos")
        delays, alphas = [], []
        for _ in range(20):
            env.reset()
            delay, alpha = action.delay.copy(), action.alpha.copy()
            delays.append(delay)
            alphas.append(alpha)
            action.process_actions(np.zeros((64, 29), dtype=np.float32))
            for _ in range(env.cfg.sim_substeps):
                action.apply_actions()
            np.testing.assert_array_equal(action.delay, delay)
            np.testing.assert_array_equal(action.alpha, alpha)
        values = np.concatenate(delays)
        alpha_values = np.concatenate(alphas)
        assert set(np.unique(values)) == {1, 2, 3}
        assert np.all((alpha_values >= 0.8) & (alpha_values <= 1.0))
        print(f"delay_histogram={np.bincount(values.ravel(), minlength=4).tolist()}")
        print(
            f"alpha_histogram={np.histogram(alpha_values, bins=np.linspace(0.8, 1.0, 6))[0].tolist()}"
        )
    finally:
        env.close()
