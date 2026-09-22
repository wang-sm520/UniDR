"""Verify native single-source PPO completion from saved budgets and learner state."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _integer(value: Any, expected: int, name: str) -> None:
    _require(type(value) is int and value == expected, f"{name}: expected integer {expected}")


def _model(state: dict, hidden: list[int], samples: int, actor: bool) -> list[torch.Tensor]:
    _require(len(hidden) == 3, "expected three hidden layers")
    names = [f"mlp.{index}.{kind}" for index in (0, 2, 4, 6) for kind in ("weight", "bias")]
    if actor:
        names.insert(0, "distribution.std_param")
    buffers = [f"obs_normalizer.{name}" for name in ("_mean", "_var", "_std", "count")]
    _require(set(state) == set(names + buffers), "incomplete or unexpected model state")
    for tensor in state.values():
        _require(
            isinstance(tensor, torch.Tensor) and bool(torch.isfinite(tensor).all()),
            "non-finite model state",
        )
    count = state["obs_normalizer.count"]
    _require(
        count.dtype == torch.int64 and count.numel() == 1 and int(count) == samples,
        "normalizer count mismatch or non-int64 count",
    )
    width = state["mlp.0.weight"].shape[1]
    output = state["distribution.std_param"].numel() if actor else 1
    dimensions = [width, *hidden, output]
    for index, (before, after) in enumerate(zip(dimensions, dimensions[1:])):
        _require(
            state[f"mlp.{index * 2}.weight"].shape == (after, before)
            and state[f"mlp.{index * 2}.bias"].shape == (after,),
            "model layer shape mismatch",
        )
    for name in ("_mean", "_var", "_std"):
        tensor = state[f"obs_normalizer.{name}"]
        _require(
            tensor.dtype == torch.float32 and tensor.shape == (1, width),
            "normalizer shape or dtype mismatch",
        )
    _require(
        bool((state["obs_normalizer._var"] >= 0).all())
        and bool((state["obs_normalizer._std"] >= 0).all()),
        "invalid normalizer variance or standard deviation",
    )
    if actor:
        _require(
            state["distribution.std_param"].shape == (output,)
            and bool((state["distribution.std_param"] > 0).all()),
            "invalid policy standard deviation",
        )
    return [state[name] for name in names]


def _run_metadata(
    run_dir: Path, iterations: int, num_envs: int, parent_iterations: int = 0
) -> tuple[dict, str, Path]:
    _require(type(iterations) is int and iterations > 0, "positive iterations required")
    _require(type(num_envs) is int and num_envs > 0, "positive num_envs required")
    samples = num_envs * 24 * iterations
    summary = json.loads((run_dir / "run_summary.json").read_text())
    run = json.loads((run_dir / "run_config.json").read_text())
    cfg, algo = run["config"], run["config"]["algo"]
    _require(summary["status"] == "completed", "training did not complete")
    for key, value in {
        "completed_iterations": iterations - 1,
        "total_env_steps": samples,
        "run_env_steps": (iterations - parent_iterations) * num_envs * 24,
        "world_size": 1,
        "num_envs_per_rank": num_envs,
        "global_num_envs": num_envs,
        "samples_per_iteration": num_envs * 24,
    }.items():
        _integer(summary[key], value, f"summary {key}")
    for key, value in {
        "max_iterations": iterations,
        "num_envs": num_envs,
        "num_steps_per_env": 24,
        "save_interval": 500,
    }.items():
        _integer(algo[key], value, f"config {key}")
    for key, value in {"num_learning_epochs": 5, "num_mini_batches": 4}.items():
        _integer(algo["algorithm"][key], value, f"config {key}")
    if parent_iterations:
        _require(algo["resume"] is True, "continuation requires resume=true")
    else:
        _require(
            algo["resume"] is False and algo["load_run"] == "-1" and algo["resume_path"] is None,
            "fresh training requires resume=false, string load_run='-1', resume_path=null",
        )
    _require(
        algo["empirical_normalization"] is True and algo["algorithm"]["schedule"] == "adaptive",
        "normalized native adaptive PPO required",
    )
    source = cfg["training"]["sim_backend"]
    _require(
        source in ("motrix", "isaacsim", "isaacgym", "genesis")
        and summary["sim_backend"] == run["run"]["sim_backend"] == source
        and summary["algo"] == algo["algo"] == "ppo"
        and summary["task"] == cfg["training"]["task_name"] == "G1FlipTracking",
        "single-source PPO task provenance mismatch",
    )
    final_path = run_dir / f"model_{iterations - 1}.pt"
    _require(
        Path(summary["last_checkpoint"]).resolve(strict=True) == final_path,
        "summary final checkpoint mismatch",
    )
    return algo, source, final_path


def _checkpoint_state(saved: dict, algo: dict, iterations: int, num_envs: int) -> float:
    """Validate saved native learner state at a completed iteration boundary."""
    samples, steps = num_envs * 24 * iterations, iterations * 20
    _integer(saved["iter"], iterations - 1, "checkpoint iteration")
    _integer(saved["unilab_logger_state"]["tot_timesteps"], samples, "checkpoint transitions")
    params = [
        tensor
        for name in ("actor", "critic")
        for tensor in _model(
            saved[f"{name}_state_dict"],
            algo["policy"][f"{name}_hidden_dims"],
            samples,
            name == "actor",
        )
    ]
    optimizer = saved["optimizer_state_dict"]
    _require(len(optimizer["param_groups"]) == 1, "one shared Adam parameter group required")
    group = optimizer["param_groups"][0]
    ids, state = group["params"], optimizer["state"]
    _require(
        len(ids) == len(params) == 17 and len(set(ids)) == 17 and set(ids) == set(state),
        "incomplete optimizer parameter state",
    )
    lr = group["lr"]
    _require(type(lr) in (int, float) and math.isfinite(lr) and lr > 0, "invalid learning rate")
    for index, parameter in zip(ids, params):
        step = state[index]["step"]
        _require(
            isinstance(step, torch.Tensor) and step.numel() == 1 and float(step) == steps,
            "actual Adam step mismatch",
        )
        for name in ("exp_avg", "exp_avg_sq"):
            moment = state[index][name]
            _require(
                isinstance(moment, torch.Tensor)
                and moment.shape == parameter.shape
                and bool(torch.isfinite(moment).all()),
                "invalid optimizer moment",
            )
        _require(bool((state[index]["exp_avg_sq"] >= 0).all()), "negative Adam second moment")
    return float(lr)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit(run_dir: Path, iterations: int, num_envs: int) -> dict:
    algo, source, final_path = _run_metadata(run_dir, iterations, num_envs)
    saved = torch.load(final_path, map_location="cpu", weights_only=False)
    lr = _checkpoint_state(saved, algo, iterations, num_envs)
    samples, steps = num_envs * 24 * iterations, iterations * 20
    return {
        "audit_passed": True,
        "scope": "native_single_source_final_budget",
        "run_dir": str(run_dir),
        "source": source,
        "iterations": iterations,
        "num_envs": num_envs,
        "transitions_per_iteration": num_envs * 24,
        "total_transitions": samples,
        "optimizer_steps": steps,
        "final_checkpoint": str(final_path),
        "final_checkpoint_sha256": _sha256(final_path),
        "normalizer_counts": {"actor": samples, "critic": samples},
        "learning_rate": lr,
        "evidence_limit": "Saved budgets and learner state; does not prove task or holdout success.",
    }


def audit_single_run(
    run_dir: Path, *, expected_iterations: int = 20000, num_envs: int = 1024
) -> dict:
    """Reject incomplete, resumed, or inconsistent native single-source PPO runs."""
    try:
        return _audit(Path(run_dir).resolve(), expected_iterations, num_envs)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"invalid single-source audit schema: {exc}") from exc


def _audit_resume(run_dir: Path, iterations: int, num_envs: int) -> dict:
    run = json.loads((run_dir / "run_config.json").read_text())
    cfg = run["config"]
    _require(cfg["algo"]["resume"] is True, "continuation requires resume=true")
    parent_path = Path(cfg["algo"]["resume_path"]).resolve(strict=True)
    _require(parent_path.parent != run_dir, "continuation requires a separate output directory")
    parent_run = json.loads((parent_path.parent / "run_config.json").read_text())
    parent_cfg = parent_run["config"]
    parent_iterations = parent_cfg["algo"]["max_iterations"]
    _require(
        type(iterations) is int
        and type(parent_iterations) is int
        and 0 < parent_iterations < iterations,
        "continuation target must exceed the completed parent budget",
    )
    parent = audit_single_run(
        parent_path.parent, expected_iterations=parent_iterations, num_envs=num_envs
    )
    _require(str(parent_path) == parent["final_checkpoint"], "resume must use the final parent")
    configs = [deepcopy(parent_cfg), deepcopy(cfg)]
    for config in configs:
        for key in ("resume", "resume_path", "load_run", "checkpoint", "max_iterations"):
            config["algo"].pop(key, None)
        config["training"].pop("log_dir", None)
    _require(configs[0] == configs[1], "continuation changed the training configuration")
    _require(
        parent_run.get("contract_snapshot") == run.get("contract_snapshot"),
        "continuation changed the policy contract",
    )
    algo, source, final_path = _run_metadata(run_dir, iterations, num_envs, parent_iterations)
    final_hash = _sha256(final_path)
    before = torch.load(parent_path, map_location="cpu", weights_only=False)
    saved = torch.load(final_path, map_location="cpu", weights_only=False)
    _checkpoint_state(before, parent_cfg["algo"], parent_iterations, num_envs)
    lr = _checkpoint_state(saved, algo, iterations, num_envs)
    for name in ("actor", "critic"):
        old, new = before[f"{name}_state_dict"], saved[f"{name}_state_dict"]
        _require(
            set(old) == set(new) and all(old[key].shape == new[key].shape for key in old),
            "continuation changed model dimensions",
        )
        _require(
            any(not torch.equal(old[key], new[key]) for key in old if key.startswith("mlp.")),
            f"{name} parameters did not change after continuation",
        )
    _require(
        _sha256(parent_path) == parent["final_checkpoint_sha256"]
        and _sha256(final_path) == final_hash,
        "checkpoint changed during audit",
    )
    samples = iterations * num_envs * 24
    return {
        "audit_passed": True,
        "scope": "native_single_source_continuation_budget",
        "run_dir": str(run_dir),
        "source": source,
        "iterations": iterations,
        "parent_iterations": parent_iterations,
        "num_envs": num_envs,
        "parent_checkpoint": str(parent_path),
        "parent_checkpoint_sha256": parent["final_checkpoint_sha256"],
        "final_checkpoint": str(final_path),
        "final_checkpoint_sha256": final_hash,
        "transitions_per_iteration": num_envs * 24,
        "total_transitions": samples,
        "run_env_steps": (iterations - parent_iterations) * num_envs * 24,
        "optimizer_steps": iterations * 20,
        "run_optimizer_steps": (iterations - parent_iterations) * 20,
        "normalizer_counts": {"actor": samples, "critic": samples},
        "learning_rate": lr,
        "evidence_limit": "Saved parent/final state and budgets; does not prove the initial load, "
        "RNG or simulator-state restoration, or task/holdout success.",
    }


def audit_single_resume(
    run_dir: Path, *, expected_iterations: int = 6000, num_envs: int = 4096
) -> dict:
    """Audit one continuation from a completed fresh single-source run."""
    try:
        return _audit_resume(Path(run_dir).resolve(), expected_iterations, num_envs)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"invalid single-source continuation schema: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expected-iterations", type=int, default=20000)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument(
        "--resume", action="store_true", help="audit one continuation from a fresh run"
    )
    args = parser.parse_args()
    audit = audit_single_resume if vars(args).pop("resume") else audit_single_run
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
