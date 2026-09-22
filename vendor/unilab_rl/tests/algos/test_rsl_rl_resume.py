from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from conftest import FakeVecEnv
from rsl_rl.runners import OnPolicyRunner

from uni_rl.algos.rsl_rl import RslRlVecEnvWrapper
from uni_rl.algos.rsl_rl_resume import resume_rsl_rl_to_iteration


def _runner():
    model = {"class_name": "MLPModel", "hidden_dims": [4], "obs_normalization": True}
    cfg = {
        "actor": {
            **model,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5},
        },
        "critic": dict(model),
        "algorithm": {
            "class_name": "uni_rl.algos.rsl_rl_ppo:FinalObservationAwarePPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "desired_kl": 0.01,
        },
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "num_steps_per_env": 2,
        "save_interval": 10,
    }
    return OnPolicyRunner(RslRlVecEnvWrapper(FakeVecEnv(4, {"obs": 3, "critic": 4}, 2)), cfg)


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(42)
    original = _runner()
    original.learn(1)
    original.alg.learning_rate = 2e-5
    for group in original.alg.optimizer.param_groups:
        group["lr"] = 2e-5
    path = tmp_path / "model_0.pt"
    original.save(str(path))
    return path


def test_real_ppo_restores_full_state_and_adds_exact_remaining_updates(checkpoint, monkeypatch):
    saved = torch.load(checkpoint, weights_only=False)
    runner = _runner()
    remaining = resume_rsl_rl_to_iteration(runner, checkpoint, 3)
    assert remaining == 2
    assert runner.current_learning_iteration == 1
    assert runner.alg.learning_rate == 2e-5
    for name in ("actor", "critic"):
        for key, value in getattr(runner.alg, name).state_dict().items():
            assert torch.equal(value, saved[f"{name}_state_dict"][key])
    restored = runner.alg.optimizer.state_dict()
    assert restored["param_groups"] == saved["optimizer_state_dict"]["param_groups"]
    for param, state in restored["state"].items():
        for key, value in state.items():
            assert torch.equal(value, saved["optimizer_state_dict"]["state"][param][key])
    previous = deepcopy(runner.alg.actor.state_dict())
    logged = []
    monkeypatch.setattr(runner.logger, "log", lambda **kw: logged.append(kw["it"]))
    runner.learn(remaining)
    assert logged == [1, 2]
    assert runner.current_learning_iteration == 2
    assert all(state["step"].item() == 60 for state in runner.alg.optimizer.state.values())
    assert any(
        not torch.equal(value, previous[key])
        for key, value in runner.alg.actor.state_dict().items()
    )
    runner.env.close()


@pytest.mark.parametrize("target", [True, 0, 1, 1.5])
def test_rejects_invalid_or_exhausted_budget_before_loading(checkpoint, target):
    runner = _runner()
    before = deepcopy(runner.alg.actor.state_dict())
    with pytest.raises(ValueError):
        resume_rsl_rl_to_iteration(runner, checkpoint, target)
    assert all(
        torch.equal(value, before[key]) for key, value in runner.alg.actor.state_dict().items()
    )


@pytest.mark.parametrize(
    "key,value",
    [("iter", True), ("iter", -1), ("optimizer_state_dict", {}), ("critic_state_dict", {})],
)
def test_rejects_incomplete_training_checkpoint(checkpoint, key, value):
    state = torch.load(checkpoint, weights_only=False)
    state[key] = value
    torch.save(state, checkpoint)
    with pytest.raises(ValueError):
        resume_rsl_rl_to_iteration(_runner(), checkpoint, 3)


@pytest.mark.parametrize("rate", [float("nan"), 0.0, -0.1])
def test_rejects_invalid_optimizer_lr(checkpoint, rate):
    state = torch.load(checkpoint, weights_only=False)
    state["optimizer_state_dict"]["param_groups"][0]["lr"] = rate
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="learning rate"):
        resume_rsl_rl_to_iteration(_runner(), checkpoint, 3)


def test_missing_checkpoint_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        resume_rsl_rl_to_iteration(_runner(), tmp_path / "missing.pt", 3)


def test_5000_completed_updates_continue_with_exactly_1000(checkpoint):
    saved = torch.load(checkpoint, weights_only=False)
    saved["iter"] = 4999
    torch.save(saved, checkpoint)
    runner = _runner()
    assert resume_rsl_rl_to_iteration(runner, checkpoint, 6000) == 1000
    assert runner.current_learning_iteration == 5000


def test_missing_normalizer_state_remains_a_strict_failure(checkpoint):
    saved = torch.load(checkpoint, weights_only=False)
    actor = saved["actor_state_dict"]
    del actor[next(key for key in actor if "obs_normalizer" in key)]
    torch.save(saved, checkpoint)
    with pytest.raises(RuntimeError, match="Missing key"):
        resume_rsl_rl_to_iteration(_runner(), checkpoint, 3)
