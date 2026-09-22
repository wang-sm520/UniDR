"""Explicit continuation to a total update budget for native RSL-RL checkpoints."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from rsl_rl.runners import OnPolicyRunner


def resume_rsl_rl_to_iteration(
    runner: OnPolicyRunner,
    checkpoint_path: str | Path,
    target_iterations: int,
    *,
    map_location: str | None = None,
) -> int:
    """Restore training state, advance past the completed index, and return remaining updates.

    RSL-RL saves the last completed index but starts ``learn`` at that index.
    Its PPO loader restores optimizer LR without restoring adaptive PPO's LR
    attribute. Correct both only for this explicit total-budget continuation.
    ``runner.load`` retains owner logger restoration. Historical checkpoints
    without RNG or simulator state cannot reproduce an uninterrupted trajectory;
    callers must initialize new environments and record that limitation.
    """
    if type(target_iterations) is not int or target_iterations < 1:
        raise ValueError("target_iterations must be a positive integer")
    checkpoint: Any = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Resume checkpoint must be a mapping")
    completed = checkpoint.get("iter")
    if type(completed) is not int or completed < 0:
        raise ValueError("Resume checkpoint iter must be a nonnegative completed index")
    remaining = target_iterations - completed - 1
    if remaining <= 0:
        raise ValueError("Target budget must exceed checkpoint completed updates")
    for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
        if not isinstance(checkpoint.get(key), Mapping) or not checkpoint[key]:
            raise ValueError(f"Resume checkpoint requires {key}")
    optimizer = checkpoint["optimizer_state_dict"]
    groups = optimizer.get("param_groups")
    if not isinstance(groups, list) or not groups or not optimizer.get("state"):
        raise ValueError("Resume checkpoint requires initialized optimizer state and groups")
    rates: list[float] = []
    for group in groups:
        rate = group.get("lr") if isinstance(group, Mapping) else None
        if (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not math.isfinite(rate)
            or rate <= 0
        ):
            raise ValueError("Resume requires one finite positive optimizer learning rate")
        rates.append(float(rate))
    if len(set(rates)) != 1:
        raise ValueError("Resume requires one finite positive optimizer learning rate")
    restored_lr = float(rates[0])
    runner.load(str(checkpoint_path), strict=True, map_location=map_location or runner.device)
    if runner.current_learning_iteration != completed:
        raise ValueError("Runner did not restore checkpoint iteration")
    if any(group["lr"] != restored_lr for group in runner.alg.optimizer.param_groups):
        raise ValueError("Runner did not restore checkpoint optimizer learning rate")
    runner.alg.learning_rate = restored_lr
    runner.current_learning_iteration = completed + 1
    return remaining
