"""Explicit lag order and per-row reset semantics for deployable observations."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.envs.mdp.observations import last_action
from unilab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from unilab.managers._noise import (
    ConstantNoiseCfg,
    GaussianNoiseCfg,
    NoiseModelWithAdditiveBiasCfg,
)

from .conftest import FakeEnv


def test_sparse_history_has_current_first_and_does_not_reapply_noise() -> None:
    env = FakeEnv(num_envs=2)
    cfg = ObservationTermCfg(
        func=lambda owner: owner.obs,
        history_lags=[0, 1, 2, 3, 4, 8, 16],
        noise=GaussianNoiseCfg(std=0.1),
        clip=(-100.0, 100.0),
        scale=2.0,
    )
    manager = ObservationManager(
        {"actor": ObservationGroupCfg(terms={"state": cfg}, enable_corruption=True)}, env
    )
    lags = np.array(cfg.history_lags)
    measured = []
    for step in range(21):
        env.obs[:] = step + np.array([0.0, 0.25], dtype=np.float32)
        actual = manager.compute(update_history=True)["actor"].reshape(2, 7, 2)
        measured.append(actual[:, 0].copy())
        expected = np.stack([measured[max(0, step - lag)] for lag in lags], axis=1)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(manager.compute()["actor"], actual.reshape(2, -1))
    assert manager.group_obs_dim["actor"] == (14,)
    assert manager.get_term_cfg("actor", "state").history_length == 17
    assert "7×(2,)" in str(manager)
    assert cfg.history_length == 0  # Materialization must not mutate owner config.


def test_sparse_history_partial_autoreset_backfills_only_reset_rows() -> None:
    env = FakeEnv(num_envs=2)
    manager = ObservationManager(
        {
            "actor": ObservationGroupCfg(
                terms={
                    "state": ObservationTermCfg(
                        func=lambda owner: owner.obs,
                        history_lags=[0, 1, 4, 16],
                        noise=ConstantNoiseCfg(bias=0.5),
                        clip=(-10.0, 10.0),
                        scale=2.0,
                    )
                },
                enable_corruption=True,
            )
        },
        env,
    )
    for step in range(6):
        env.obs[:] = step
        before = manager.compute(update_history=True)["actor"].copy()
    # Mirrors env.step's terminal observation followed by a scoped reset.
    reset_ids = np.array([1], dtype=np.int32)
    manager.reset(reset_ids)
    env.obs[1] = 100.0
    reset_obs = manager.compute(update_history=True, env_ids=reset_ids)["actor"]
    np.testing.assert_array_equal(reset_obs, np.full((1, 8), 20.0))
    history = manager._group_obs_term_history_buffer["actor"]["state"].buffer
    np.testing.assert_array_equal(history[0, [16, 15, 12, 0]].reshape(-1), before[0])
    env.obs[0] = 6
    env.obs[1] = -3
    after = manager.compute(update_history=True)["actor"].reshape(2, 4, 2)
    np.testing.assert_array_equal(after[0, :, 0], [13, 11, 5, 1])
    np.testing.assert_array_equal(after[1, :, 0], [-5, 20, 20, 20])


def test_gravity_bias_is_fixed_within_episode_and_resampled_per_reset_row() -> None:
    env = FakeEnv(num_envs=2)
    env.obs.fill(0)
    noise = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=ConstantNoiseCfg(bias=0.0),
        bias_noise_cfg=GaussianNoiseCfg(std=0.03, operation="abs"),
    )
    manager = ObservationManager(
        {
            "actor": ObservationGroupCfg(
                terms={
                    "gravity": ObservationTermCfg(
                        func=lambda owner: owner.obs, history_lags=[0, 1, 16], noise=noise
                    )
                },
                enable_corruption=True,
            ),
            "critic": ObservationGroupCfg(
                terms={"gravity": ObservationTermCfg(func=lambda owner: owner.obs, noise=noise)},
                enable_corruption=False,
            ),
        },
        env,
    )
    first = manager.compute(update_history=True)
    np.testing.assert_array_equal(first["critic"], 0)
    for _ in range(3):
        np.testing.assert_array_equal(manager.compute(update_history=True)["actor"], first["actor"])
    manager.reset(np.array([1]))
    reset = manager.compute(update_history=True, env_ids=np.array([1]))["actor"]
    assert not np.array_equal(reset[0], first["actor"][1])
    np.testing.assert_array_equal(reset.reshape(1, 3, 2)[:, 0], reset.reshape(1, 3, 2)[:, 2])
    next_obs = manager.compute(update_history=True)["actor"]
    np.testing.assert_array_equal(next_obs[0], first["actor"][0])


def test_previous_raw_actions_use_newest_first_and_zero_reset_padding() -> None:
    env = FakeEnv(num_envs=2)
    env.action_manager = SimpleNamespace(action=np.zeros((2, 29), dtype=np.float32))
    manager = ObservationManager(
        {
            "actor": ObservationGroupCfg(
                terms={"prev_actions": ObservationTermCfg(func=last_action, history_lags=[0, 1, 2])}
            )
        },
        env,
    )
    np.testing.assert_array_equal(manager.compute(update_history=True)["actor"], 0)
    for step in range(1, 4):
        env.action_manager.action[:] = step
        actual = manager.compute(update_history=True)["actor"].reshape(2, 3, 29)
        np.testing.assert_array_equal(actual[0, :, 0], [step, max(step - 1, 0), max(step - 2, 0)])
    manager.reset(np.array([1]))
    env.action_manager.action[1] = 0  # ActionManager.reset precedes reset observation compute.
    reset_obs = manager.compute(update_history=True, env_ids=np.array([1]))["actor"]
    np.testing.assert_array_equal(reset_obs, 0)
    env.action_manager.action[1] = -7
    after = manager.compute(update_history=True)["actor"].reshape(2, 3, 29)
    np.testing.assert_array_equal(after[1, :, 0], [-7, 0, 0])


@pytest.mark.parametrize("lags", [[], [-1], [0.5], [True], "0,1"])
def test_history_lags_reject_invalid_values(lags) -> None:
    with pytest.raises(ValueError, match="history_lags"):
        ObservationManager(
            {
                "actor": ObservationGroupCfg(
                    terms={"state": ObservationTermCfg(func=lambda env: env.obs, history_lags=lags)}
                )
            },
            FakeEnv(),
        )


def test_history_lags_reject_conflicting_capacity_and_keep_explicit_order() -> None:
    cfg = ObservationTermCfg(func=lambda env: env.obs, history_lags=[1, 0], history_length=3)
    with pytest.raises(ValueError, match="history_length must be 0 or 2"):
        ObservationManager({"actor": ObservationGroupCfg(terms={"state": cfg})}, FakeEnv())
    cfg.history_length = 2
    cfg.flatten_history_dim = False
    env = FakeEnv()
    manager = ObservationManager({"actor": ObservationGroupCfg(terms={"state": cfg})}, env)
    first = env.obs.copy()
    manager.compute(update_history=True)
    env.obs += 10
    output = manager.compute(update_history=True)["actor"]
    np.testing.assert_array_equal(output[:, 0], first)
    np.testing.assert_array_equal(output[:, 1], env.obs)
