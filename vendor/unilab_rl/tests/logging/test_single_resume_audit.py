"""Continuation audits distinguish cumulative budgets from newly collected samples."""

import json
from copy import deepcopy

import pytest
import torch
from test_single_run_audit import run  # noqa: F401

from uni_rl.logging.single_run_audit import audit_single_resume, audit_single_run, main


@pytest.fixture
def resumed(run):  # noqa: F811
    parent, cfg, summary, saved, _ = run
    path = parent / "continuation"
    path.mkdir()
    cfg, summary, saved = deepcopy(cfg), deepcopy(summary), deepcopy(saved)
    cfg["algo"].update(resume=True, resume_path=str(parent / "model_1.pt"), max_iterations=3)
    cfg["training"]["log_dir"] = str(path)
    summary.update(
        completed_iterations=2,
        total_env_steps=144,
        run_env_steps=48,
        last_checkpoint=str(path / "model_2.pt"),
    )
    saved["iter"] = 2
    saved["unilab_logger_state"]["tot_timesteps"] = 144
    for name in ("actor", "critic"):
        saved[f"{name}_state_dict"]["obs_normalizer.count"] = torch.tensor(144)
        saved[f"{name}_state_dict"]["mlp.0.weight"] += 0.1
    for state in saved["optimizer_state_dict"]["state"].values():
        state["step"] = torch.tensor(60.0)

    def write():
        (path / "run_config.json").write_text(
            json.dumps({"config": cfg, "run": {"sim_backend": "motrix"}})
        )
        (path / "run_summary.json").write_text(json.dumps(summary))
        torch.save(saved, path / "model_2.pt")

    write()
    return path, cfg, summary, saved, write


def test_continuation_budget_and_cli(resumed, monkeypatch, capsys):
    path = resumed[0]
    result = audit_single_resume(path, expected_iterations=3, num_envs=2)
    assert (result["total_transitions"], result["run_env_steps"]) == (144, 48)
    assert (result["optimizer_steps"], result["run_optimizer_steps"]) == (60, 20)
    assert result["normalizer_counts"] == {"actor": 144, "critic": 144}
    assert result["parent_checkpoint_sha256"] != result["final_checkpoint_sha256"]
    with pytest.raises(ValueError):
        audit_single_run(path, expected_iterations=3, num_envs=2)
    monkeypatch.setattr(
        "sys.argv",
        ["audit", str(path), "--resume", "--expected-iterations", "3", "--num-envs", "2"],
    )
    main()
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize(
    "damage",
    [
        "delta",
        "total",
        "step",
        "count",
        "actor",
        "critic",
        "reward",
        "env",
        "seed",
        "parent",
        "generation",
        "nonfinal",
        "policy",
        "source",
        "reset_count",
    ],
)
def test_reject_inconsistent_continuation(resumed, damage):
    path, cfg, summary, saved, write = resumed
    if damage in ("delta", "total"):
        summary["run_env_steps" if damage == "delta" else "total_env_steps"] = 96
    elif damage == "step":
        saved["optimizer_state_dict"]["state"][0]["step"] = torch.tensor(59.0)
    elif damage == "count":
        saved["actor_state_dict"]["obs_normalizer.count"] = torch.tensor(144.0)
    elif damage == "reset_count":
        saved["critic_state_dict"]["obs_normalizer.count"] = torch.tensor(48)
    elif damage in ("actor", "critic"):
        saved[f"{damage}_state_dict"]["mlp.0.weight"].fill_(1)
    elif damage in ("reward", "env"):
        cfg[damage] = {"changed": True}
    elif damage == "seed":
        cfg["algo"]["seed"] = 9
    elif damage == "nonfinal":
        alternate = path.parent / "model_0.pt"
        alternate.write_bytes((path.parent / "model_1.pt").read_bytes())
        cfg["algo"]["resume_path"] = str(alternate)
    elif damage == "policy":
        cfg["algo"]["policy"]["activation"] = "tanh"
    elif damage == "source":
        summary["sim_backend"] = "genesis"
    else:
        parent = path.parent / "run_config.json"
        original = json.loads(parent.read_text())
        original["config"]["algo"]["resume" if damage == "generation" else "num_envs"] = (
            True if damage == "generation" else 3
        )
        parent.write_text(json.dumps(original))
    write()
    with pytest.raises(ValueError):
        audit_single_resume(path, expected_iterations=3, num_envs=2)
