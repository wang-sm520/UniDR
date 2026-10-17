"""Audit either fixed four-source dance policy before constructing a simulator."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from uni_rl.algos.rsl_rl import normalize_ppo_train_cfg
from uni_rl.logging.synchronous_report import audit_run

from unilab.training.motion_export import _load_actor, _load_training
from unilab.training.run import algo_config_dict
from unilab.utils.sim2sim import resolve_sim2sim_config
from unilab.visualization.unidr_holdout import SOURCE_ORDER, HoldoutPlan, _validate_adam

ITERATIONS, ENVS_PER_SOURCE = 10000, 1024
CRITIC_DIM, ACTION_DIM = 286, 29
TASK_CONTRACTS = {
    "G1MotionTracking": (160, 1.0 / 150.0),
    "G1MotionTrackingDeploy": (154, 0.005),
}
TRANSITIONS, OPTIMIZER_STEPS = 983040000, 200000
MOTION = "motions/g1/dance1_subject2_part.npz"


def _validate_models(cfg: DictConfig, saved: dict, actor_dim: int) -> MLPModel:
    """Load both saved networks at the selected task dimensions, without an env."""
    train = normalize_ppo_train_cfg(algo_config_dict(cfg))
    if train["obs_groups"]["actor"] != ["actor"] or train["obs_groups"]["critic"] != ["critic"]:
        raise ValueError("Dance evaluation requires the saved actor/critic groups")
    shape = {"input": {"shape": [1, actor_dim]}, "output": {"shape": [1, ACTION_DIM]}}
    actor = _load_actor(cfg, saved, shape)
    options = train["critic"].copy()
    if options.pop("class_name") != "rsl_rl.models.MLPModel":
        raise ValueError("Dance evaluation requires the native MLP critic")
    critic = MLPModel(
        TensorDict({"critic": torch.zeros(1, CRITIC_DIM)}, batch_size=[1]),
        train["obs_groups"],
        "critic",
        1,
        **options,
    )
    for name, model in (("actor", actor), ("critic", critic)):
        state = saved.get(f"{name}_state_dict")
        if not isinstance(state, dict) or any(
            not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all())
            for value in state.values()
        ):
            raise ValueError(f"Missing or non-finite {name} state")
        count = state.get("obs_normalizer.count")
        if (
            not isinstance(count, torch.Tensor)
            or count.dtype != torch.int64
            or count.numel() != 1
            or int(count) != TRANSITIONS
        ):
            raise ValueError(f"Incomplete frozen {name} normalizer")
        for key in ("_mean", "_var", "_std"):
            value = state.get(f"obs_normalizer.{key}")
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.float32
                or (key != "_mean" and bool((value < 0).any()))
            ):
                raise ValueError(f"Invalid {name} normalizer {key}")
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False)
    _validate_adam(saved, (actor, critic), OPTIMIZER_STEPS)
    return actor


def preflight(checkpoint: Path, root: Path) -> tuple[HoldoutPlan, dict[str, Any]]:
    """Return the frozen actor, saved task behavior and a fresh full-run audit.

    Nominal physics, deterministic initialization and hold-last continuation are
    explicit evaluation overrides applied by the caller *after* this validation.
    Neither a simulator nor a renderer is constructed here.
    """
    checkpoint, root = checkpoint.resolve(strict=True), root.resolve(strict=True)
    if checkpoint.name != "model_9999.pt" or not checkpoint.is_file():
        raise ValueError("Only the fixed final model_9999.pt may enter this evaluation")
    checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
    # Checks the original contract snapshot, effective source behavior (including
    # DR geometry), normalized learner config, manifest digests and asset hashes.
    source, saved, assets = _load_training(checkpoint, root)
    task_name = str(source.training.task_name)
    if task_name not in TASK_CONTRACTS:
        raise ValueError("Expected G1MotionTracking or G1MotionTrackingDeploy")
    actor_dim, sim_dt = TASK_CONTRACTS[task_name]
    if (
        source.training.sim2sim_strict is not True
        or source.training.sim_backend != "mujoco"
        or source.algo.resume is not False
        or source.algo.resume_path is not None
        or type(source.algo.max_iterations) is not int
        or source.algo.max_iterations != ITERATIONS
        or type(source.algo.num_envs) is not int
        or source.algo.num_envs != ENVS_PER_SOURCE
        or source.algo.empirical_normalization is not True
        or source.env.policy_observation_group != "actor"
        or source.env.critic_observation_group != "critic"
        or source.env.sim_dt != sim_dt
        or source.env.ctrl_dt != 0.02
        or source.env.commands.motion.params.motion_file != MOTION
        or source.env.commands.motion.params.sampling_mode != "adaptive"
        or OmegaConf.select(source, "unidr.adaptive") is not None
    ):
        raise ValueError("Expected a fresh 10000-update four-source dance training owner")
    model_key = str(source.env.scene.model_file)
    motion_key = "src/unilab/assets/" + MOTION
    if not {model_key, motion_key} <= assets.keys():
        raise ValueError("Training manifest must fingerprint the robot model and dance motion")
    sync = saved.get("synchronous", {})
    expected_counters = dict(
        format=1,
        next_iteration=ITERATIONS,
        policy_version=ITERATIONS,
        normalizer_version=ITERATIONS * 24,
        optimizer_steps=OPTIMIZER_STEPS,
        total_transitions=TRANSITIONS,
        generation=0,
    )
    if (
        type(saved.get("iter")) is not int
        or saved["iter"] != ITERATIONS - 1
        or sync.get("complete") is not True
        or any(type(sync.get(k)) is not int or sync[k] != v for k, v in expected_counters.items())
        or sync.get("contract", {}).get("num_envs") != 4096
        or sync.get("contract", {}).get("sources")
        != [(name, i * 1024, (i + 1) * 1024) for i, name in enumerate(SOURCE_ORDER)]
    ):
        raise ValueError("Expected a complete fresh final synchronous checkpoint")
    audit = audit_run(checkpoint.parent, expected_iterations=ITERATIONS, num_envs=ENVS_PER_SOURCE)
    history = audit.get("history", [])
    if (
        audit.get("audit_passed") is not True
        or audit.get("audit_mode") != "full_run"
        or audit.get("iterations") != ITERATIONS
        or audit.get("num_envs_per_source") != ENVS_PER_SOURCE
        or audit.get("total_transitions") != TRANSITIONS
        or audit.get("optimizer_steps") != OPTIMIZER_STEPS
        or audit.get("source_order") != list(SOURCE_ORDER)
        or audit.get("source_total_transitions") != dict.fromkeys(SOURCE_ORDER, TRANSITIONS // 4)
        or audit.get("generations") != [0]
        or len(history) != 1
        or history[0].get("resume_checkpoint") is not None
        or audit.get("final_checkpoint") != str(checkpoint)
        or audit.get("final_checkpoint_sha256") != checkpoint_hash
        or audit.get("manifest_digest") != sync["contract"]["manifest_digest"]
    ):
        raise ValueError("The audit must identify this complete fresh fixed-ratio final run")
    target = OmegaConf.create(OmegaConf.to_container(source, resolve=True))
    assert isinstance(target, DictConfig)
    # The saved common owner already selects MuJoCo. Preserve its entire task,
    # reward, DR and policy contract; only set playback execution controls.
    target.training.play_only = True
    target.training.play_env_num = 1
    target.training.device = "cpu"
    OmegaConf.update(target, "env.seed", 1, force_add=True)
    resolve_sim2sim_config(checkpoint.parent, target, algo_name="ppo", strict=True)
    actor = _validate_models(target, saved, actor_dim)
    with np.load(root / motion_key, allow_pickle=False) as motion:
        fps = np.asarray(motion["fps"]).reshape(-1)
        if fps.size != 1 or fps[0] != 50 or motion["joint_pos"].shape != (870, ACTION_DIM):
            raise ValueError("Expected the complete 870-frame, 50 Hz G1 dance reference")
    if sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
        raise RuntimeError("Checkpoint changed during preflight")
    metadata = dict(
        **expected_counters,
        manifest_digest=sync["contract"]["manifest_digest"],
        source_order=list(SOURCE_ORDER),
        task_name=task_name,
        expected_iterations=ITERATIONS,
        planned_iterations=ITERATIONS,
        actor_dim=actor_dim,
        critic_dim=CRITIC_DIM,
        action_dim=ACTION_DIM,
        sim_dt=sim_dt,
        reference_frames=870,
        reference_fps=50,
        reference_end_seconds=17.38,
        strict_preflight=True,
        training_asset_hashes_verified=True,
        evaluation_overrides_applied=False,
    )
    return HoldoutPlan(checkpoint, checkpoint_hash, target, actor, metadata), audit
