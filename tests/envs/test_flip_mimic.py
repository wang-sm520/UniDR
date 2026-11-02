"""The opt-in flip actor must retain its deployable dimensions across resets."""

from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from unilab.base.config_adapter import BackendAdapter
from unilab.base.env_factory import registry_env_factory
from unilab.envs.mdp.observations import last_action
from unilab.managers import TerminationManager, TerminationTermCfg

ROOT = Path(__file__).parents[2]
HISTORY_LAGS = (0, 1, 2, 3, 4, 8, 16)
HISTORY_WIDTHS = {
    "root_ang_vel_history": 3,
    "projected_gravity_history": 3,
    "joint_pos_history": 29,
    "joint_vel_history": 29,
    "prev_actions": 29,
}


def mimic_owner():
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        return compose("config", ["task=g1_flip_tracking/unidr_mimic"])


def make_mimic_env(num_envs=2, *, noisy=False):
    owner = mimic_owner()
    owner.env.observations.actor.enable_corruption = noisy
    override = BackendAdapter(owner, root_dir=ROOT, algo_name="ppo").build_task_env_cfg_override()
    return registry_env_factory("G1FlipTracking", "mujoco")(num_envs, override)


def _controlled_termination(env):
    """Exercise actual step/reset orchestration without depending on a policy's balance."""
    forced = np.zeros(env.num_envs, dtype=bool)
    env.termination_manager = TerminationManager(
        {"test_done": TerminationTermCfg(func=lambda owner: forced.copy())}, env
    )
    return forced


def _current_sensor_frames(env, gyro):
    robot = env.scene["robot"].data
    command = env.command_manager.get_term("motion")
    return {
        "root_ang_vel_history": gyro.read().copy(),
        "projected_gravity_history": robot.projected_gravity_b.copy(),
        "joint_pos_history": (
            robot.joint_pos - robot.default_joint_pos - command.joint_default_bias
        ).copy(),
        "joint_vel_history": (robot.joint_vel - robot.default_joint_vel).copy(),
        "prev_actions": last_action(env).copy(),
    }


def _append_frames(records, frames, *, reset_ids=()):
    for row, sequence in enumerate(records):
        if row in reset_ids:
            sequence.clear()
        sequence.append({name: value[row].copy() for name, value in frames.items()})


def _assert_histories(actor, records, ids=(0, 1)):
    """Check every component, using independently collected per-control-step readings."""
    offset = 304
    for name, width in HISTORY_WIDTHS.items():
        lags = (0, 1, 2) if name == "prev_actions" else HISTORY_LAGS
        end = offset + width * len(lags)
        expected = np.stack(
            [
                np.concatenate(
                    [records[row][max(0, len(records[row]) - 1 - lag)][name] for lag in lags]
                )
                for row in ids
            ]
        )
        np.testing.assert_array_equal(actor[:, offset:end], expected, err_msg=name)
        offset = end
    assert offset == 839


def _raw_action(step):
    # Distinct per-env/per-joint values expose component permutations and affine transforms.
    return (0.0001 * (step + 1) * (1 + np.arange(58).reshape(2, 29))).astype(np.float32)


def test_mimic_actor_dimensions_and_partial_reset():
    env = make_mimic_env()
    try:
        _controlled_termination(env)
        obs, _ = env.reset(seed=47)
        assert env.obs_groups_spec == {"obs": 839, "critic": 286}
        assert obs["obs"].shape == (2, 839)
        assert obs["obs"].dtype == np.float32
        assert obs["critic"].dtype == np.float32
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
        assert all(
            manager.get_term_cfg("actor", name).noise is None
            for name in manager.active_terms["actor"]
        )
        gyro = env.scene.bind_sensor_data(("pelvis_gyro",))
        records = [[], []]
        _append_frames(records, _current_sensor_frames(env, gyro))
        _assert_histories(obs["obs"], records)
        for step in range(20):
            raw_action = _raw_action(step)
            state = env.step(raw_action)
            assert state.obs["obs"].dtype == np.float32
            assert not np.any(state.terminated | state.truncated)
            # This returned observation feeds the next policy call: lag 0 is the raw
            # output just submitted to step(), exactly the g157 last_action convention.
            np.testing.assert_array_equal(state.obs["obs"][:, -87:-58], raw_action)
            np.testing.assert_array_equal(last_action(env), raw_action)
            _append_frames(records, _current_sensor_frames(env, gyro))
            _assert_histories(state.obs["obs"], records)
        history = manager._group_obs_term_history_buffer["actor"]
        before = {key: buf.buffer.copy() for key, buf in history.items()}
        obs, _ = env.reset(env_ids=np.array([0], dtype=np.int32))
        assert obs["obs"].shape == (1, 839)
        assert obs["obs"].dtype == np.float32
        for key, buf in history.items():
            np.testing.assert_array_equal(buf.buffer[1], before[key][1])
            np.testing.assert_array_equal(
                buf.buffer[0], np.repeat(buf.buffer[0, :1], buf.max_length, axis=0)
            )
        np.testing.assert_array_equal(obs["obs"][0, -87:], 0)
        reset_frames = _current_sensor_frames(env, gyro)
        records[0] = [{name: values[0].copy() for name, values in reset_frames.items()}]
        _assert_histories(obs["obs"], records, ids=(0,))
        for step in range(17):
            state = env.step(_raw_action(step + 20))
            _append_frames(records, _current_sensor_frames(env, gyro))
            _assert_histories(state.obs["obs"], records)
    finally:
        env.close()


def test_mimic_step_autoreset_preserves_terminal_observation_and_refills_history(monkeypatch):
    env = make_mimic_env()
    try:
        forced = _controlled_termination(env)
        obs, _ = env.reset(seed=51)
        gyro = env.scene.bind_sensor_data(("pelvis_gyro",))
        records = [[], []]
        _append_frames(records, _current_sensor_frames(env, gyro))
        _assert_histories(obs["obs"], records)
        for step in range(20):
            state = env.step(_raw_action(step))
            _append_frames(records, _current_sensor_frames(env, gyro))
            _assert_histories(state.obs["obs"], records)

        terminal_frames = None
        original_reset = env.reset

        def capture_terminal_then_reset(*args, **kwargs):
            nonlocal terminal_frames
            terminal_frames = _current_sensor_frames(env, gyro)
            return original_reset(*args, **kwargs)

        monkeypatch.setattr(env, "reset", capture_terminal_then_reset)
        forced[0] = True
        raw_action = _raw_action(20)
        state = env.step(raw_action)
        assert terminal_frames is not None
        np.testing.assert_array_equal(state.terminated, [True, False])
        assert state.obs["obs"].dtype == np.float32
        np.testing.assert_array_equal(state.info["_final_observation"], [True, False])
        assert state.final_observation is not None
        _append_frames(records, terminal_frames)
        _assert_histories(state.final_observation["obs"][:1], records, ids=(0,))
        np.testing.assert_array_equal(state.final_observation["obs"][0, -87:-58], raw_action[0])

        reset_frames = _current_sensor_frames(env, gyro)
        records[0] = [{name: values[0].copy() for name, values in reset_frames.items()}]
        _assert_histories(state.obs["obs"], records)
        np.testing.assert_array_equal(state.obs["obs"][0, -87:], 0)
        np.testing.assert_array_equal(state.obs["obs"][1, -87:-58], raw_action[1])
        forced[:] = False
        for step in range(17):
            raw_action = _raw_action(step + 21)
            state = env.step(raw_action)
            assert not np.any(state.terminated | state.truncated)
            np.testing.assert_array_equal(state.obs["obs"][:, -87:-58], raw_action)
            _append_frames(records, _current_sensor_frames(env, gyro))
            _assert_histories(state.obs["obs"], records)
    finally:
        env.close()
