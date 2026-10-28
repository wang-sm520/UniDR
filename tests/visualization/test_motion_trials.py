"""Missing work and execution errors cannot become successful trial aggregates."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from unilab.base.env_factory import registry_env_factory
from unilab.visualization.failure_tail import FailureTailTerminations
from unilab.visualization.motion_holdout import collect_trial, nominal_override
from unilab.visualization.motion_perturbation import generate_samples
from unilab.visualization.motion_trials import aggregate
from unilab.visualization.unidr_holdout import HoldoutPlan


def trials():
    return [
        dict(
            sample_id=i,
            action_sha256=str(i),
            state_sha256=str(i),
            summary=dict(
                motion=dict(joint_rms_rad=0.1 * (i + 1)),
                motion_completed_without_native_failure=i < 7,
                motion_plus_5s_without_native_failure=i < 2,
            ),
        )
        for i in range(10)
    ]


def test_aggregate_keeps_motion_and_tail_separate_and_includes_all_errors():
    result = aggregate(trials())
    assert result["complete_motion_successes"] == 7
    assert result["motion_plus_5s_successes"] == 2
    assert result["motion_rms_mean_rad"] == pytest.approx(0.55)
    assert result["distinct_state_trajectories"] == 10


@pytest.mark.parametrize("damage", ["missing", "duplicate", "nan"])
def test_incomplete_duplicate_and_invalid_trials_cannot_enter_aggregate(damage):
    rows = trials()
    if damage == "missing":
        rows.pop()
    elif damage == "duplicate":
        rows[9] = rows[8]
    else:
        rows[0]["summary"]["motion"]["joint_rms_rad"] = float("nan")
    with pytest.raises(ValueError):
        aggregate(rows)


def test_identical_trajectories_are_exposed():
    rows = trials()
    for row in rows:
        row["action_sha256"] = row["state_sha256"] = "repeated"
    assert aggregate(rows)["distinct_action_trajectories"] == 1
    assert aggregate(rows)["distinct_state_trajectories"] == 1


@pytest.mark.parametrize(
    "task,identity",
    [
        ("g1_motion_tracking", "G1MotionTracking"),
        ("g1_motion_tracking_deploy", "G1MotionTrackingDeploy"),
    ],
)
def test_same_sample_after_physical_steps_resets_histories_and_replays(task, identity):
    pytest.importorskip("mjbatch")
    root = Path(__file__).parents[2]
    with initialize_config_dir(config_dir=str(root / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", [f"task={task}/mujoco"])
    override = nominal_override(HoldoutPlan(Path("unused.pt"), "unused", cfg, None, {}), root)
    sample = generate_samples()["samples"][0]
    override["commands"]["motion"].update(
        _target_="unilab.visualization.motion_perturbation.PairedResetMotionCfg", sample=sample
    )
    actions = np.linspace(-0.05, 0.05, 29, dtype=np.float32)[None]
    observations, trajectories = [], []
    with closing(registry_env_factory(identity, "mujoco")(1, override)) as env:
        env.set_autoreset(False)
        for _ in range(2):
            # Match the collector's fresh native-termination observer per trial.
            env.termination_manager = FailureTailTerminations(env, 1120)
            obs, _ = env.reset(seed=1)
            observations.append({key: value.copy() for key, value in obs.items()})
            for history in (
                env.action_manager.action,
                env.action_manager.prev_action,
                env.action_manager.prev_prev_action,
            ):
                np.testing.assert_array_equal(history, np.zeros((1, 29)))
            assert env.termination_manager.tick == 0
            assert env.termination_manager.first_done is None
            np.testing.assert_array_equal(env.episode_length_buf, [0])
            np.testing.assert_array_equal(env.command_manager.get_term("motion").time_steps, [0])
            states = [env.get_physics_state_snapshot()]
            for step in range(10):
                result = env.step(actions * (step + 1))
                assert not result.terminated.any() and not result.truncated.any()
                states.append(env.get_physics_state_snapshot())
            trajectories.append(np.stack(states))
            assert env.termination_manager.tick == 10
            assert np.any(env.action_manager.prev_action != 0)
        assert env.step_counter == 20
    for key in observations[0]:
        np.testing.assert_allclose(observations[1][key], observations[0][key], rtol=0, atol=1e-6)
    np.testing.assert_allclose(trajectories[1], trajectories[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(trajectories[1][:, 0, 0], np.arange(11) / 50, rtol=0, atol=1e-7)


def test_complete_collector_reuse_keeps_failure_and_timeout_trials_independent():
    pytest.importorskip("mjbatch")
    root = Path(__file__).parents[2]
    with initialize_config_dir(config_dir=str(root / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", ["task=g1_motion_tracking_deploy/mujoco"])

    def actor(_):
        return torch.full((1, 29), 0.01)

    plan = HoldoutPlan(Path("unused.pt"), "unused", cfg, actor, {"actor_dim": 154})
    override = nominal_override(plan, root)
    sample = generate_samples()["samples"][0]
    override["commands"]["motion"].update(
        _target_="unilab.visualization.motion_perturbation.PairedResetMotionCfg", sample=sample
    )
    with closing(registry_env_factory("G1MotionTrackingDeploy", "mujoco")(1, override)) as env:
        first_rows, first_states = collect_trial(plan, env, "mujoco", sample=sample)
        first_manager = env.termination_manager
        second_rows, second_states = collect_trial(plan, env, "mujoco", sample=sample)
        assert env.termination_manager is not first_manager
        assert env.termination_manager.tick == first_manager.tick == 1119
    assert len(first_rows) == len(second_rows) == 1119
    assert any(row["native_terminated"] for row in first_rows)
    assert any(row["native_truncated"] for row in first_rows)
    assert all(row["next_reference_frame"] == 869 for row in first_rows[869:])
    for first, second in zip(first_rows, second_rows, strict=True):
        for key in (
            "step",
            "time_seconds",
            "reference_frame",
            "next_reference_frame",
            "native_terminated",
            "native_truncated",
            "termination_terms",
            "action",
        ):
            assert first[key] == second[key]
    np.testing.assert_allclose(second_states, first_states, rtol=0, atol=1e-6)
