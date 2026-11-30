"""Export a saved motion policy and its resolved inference contract on CPU."""

from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from uni_rl.algos.rsl_rl import normalize_ppo_train_cfg

from unilab.base.config_adapter import BackendAdapter
from unilab.base.env_factory import registry_env_factory
from unilab.training.run import algo_config_dict
from unilab.utils.sim2sim import extract_contract_snapshot


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _shared_env(value: dict) -> dict:
    value = json.loads(json.dumps(value))
    value.pop("seed", None)
    for backend in ("isaacsim", "isaacgym", "genesis", "motrix"):
        for suffix in ("device_id", "worker_timeout_s", "integrator"):
            value.pop(f"{backend}_{suffix}", None)
    value.pop("isaacgym_use_gpu_pipeline", None)
    value.pop("isaacgym_use_gpu_physx", None)
    # Match source validation: only root velocity pushes are geometry-independent.
    events = value.get("events") or {}
    if all(
        isinstance(term, dict) and term.get("func") == "unilab.envs.mdp.push_by_setting_velocity"
        for term in events.values()
    ):
        value["scene"]["entities"]["robot"].pop("geom_names", None)
    return value


def _load_training(checkpoint: Path, root: Path) -> tuple[DictConfig, dict, dict]:
    run = json.loads((checkpoint.parent / "run_config.json").read_text())
    cfg = OmegaConf.create(run["config"])
    if not isinstance(cfg, DictConfig):
        raise ValueError("Saved training config must be a mapping")
    if cfg.training.task_name not in {
        "G1MotionTracking",
        "G1MotionTrackingDeploy",
        "G1FlipTracking",
    }:
        raise ValueError("Expected a G1 motion-tracking task owner")
    if cfg.algo.algo != "ppo" or run.get("contract_snapshot") != extract_contract_snapshot(cfg):
        raise ValueError("A complete, consistent PPO training contract is required")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sync = saved.get("synchronous")
    assets = {}
    if sync is not None:
        manifest = json.loads((checkpoint.parent / "sources_manifest.json").read_text())
        behavior = {k: manifest[k] for k in ("sources", "algorithm", "assets")}
        if "adaptive" in manifest:
            behavior["adaptive"] = manifest["adaptive"]
        digest = sha256(json.dumps(behavior, sort_keys=True, default=str).encode()).hexdigest()
        if (
            sync.get("complete") is not True
            or sync.get("next_iteration") != saved["iter"] + 1
            or digest != manifest["digest"]
            or digest != sync["contract"]["manifest_digest"]
            or digest != run["run"]["manifest_digest"]
        ):
            raise ValueError("Incomplete or mismatched synchronous checkpoint manifest")
        expected = normalize_ppo_train_cfg(algo_config_dict(cfg))
        for key in ("resume", "resume_path", "load_run", "checkpoint", "max_iterations"):
            expected.pop(key, None)
        owner_env = BackendAdapter(
            cfg, root_dir=root, algo_name="ppo"
        ).build_task_env_cfg_override()
        if (
            expected != manifest["algorithm"]
            or expected != sync["contract"]["train_cfg"]
            or not manifest["sources"]
            or any(_shared_env(s["env"]) != _shared_env(owner_env) for s in manifest["sources"])
        ):
            raise ValueError("Saved owner differs from the checkpoint's training manifest")
        assets = manifest["assets"]
        for name, expected in assets.items():
            if _hash(root / name) != expected:
                raise ValueError(f"Training asset changed: {name}")
    return cfg, saved, assets


def _make_env(cfg: DictConfig, root: Path) -> Any:
    nominal = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(nominal, DictConfig)
    # Nominal parameters are required for hardware gains and limits. These
    # cold-path inspection overrides do not change the saved training owner.
    OmegaConf.update(nominal, "env.events", {}, force_add=True, merge=False)
    group = str(cfg.env.policy_observation_group)
    if OmegaConf.select(nominal, f"env.observations.{group}.enable_corruption") is not None:
        OmegaConf.update(
            nominal, f"env.observations.{group}.enable_corruption", False, force_add=True
        )
    override = BackendAdapter(nominal, root_dir=root, algo_name="ppo").build_task_env_cfg_override()
    override["scene"]["model_file"] = str(root / str(cfg.env.scene.model_file))
    override["commands"]["motion"]["params"]["motion_file"] = str(
        root / "src/unilab/assets" / str(cfg.env.commands.motion.params.motion_file)
    )
    override["seed"] = 1
    return registry_env_factory(str(cfg.training.task_name), "mujoco")(1, override)


def _resolved_contract(env: Any, cfg: DictConfig) -> dict[str, Any]:
    group = str(cfg.env.policy_observation_group)
    manager = env.observation_manager
    layout, offset = [], 0
    for name, shape in zip(
        manager.active_terms[group], manager.group_obs_term_dim[group], strict=True
    ):
        term = manager.get_term_cfg(group, name)
        width = int(np.prod(shape))
        entry = dict(
            name=name,
            offset=offset,
            width=width,
            history_length=max(1, term.history_length),
            history_order="oldest_first_within_term",
            owner=OmegaConf.to_container(cfg.env.observations[group].terms[name], resolve=True),
        )
        owner = entry["owner"]
        lags = owner.get("history_lags")
        steps = (owner.get("params") or {}).get("future_steps")
        if lags is not None:
            entry.update(
                size=width,
                history_lags=list(lags),
                history_order="listed_lags_newest_first",
                flatten_order="lags_then_components",
                history_storage="after_noise_clip_scale",
                reset_fill="zeros" if name == "prev_actions" else "current_frame",
            )
        if steps is not None:
            entry.update(
                size=width,
                future_steps=list(steps),
                flatten_order="steps_then_components",
                reset_fill="not_applicable",
                window_clamp="clip_boundaries",
            )
        layout.append(entry)
        if name == "ref_root_pos_future_local":
            layout[-1].update(
                yaw_method="projected_yaw_quat",
                x_axis_xy_threshold=0.1,
                z_convention="absolute_height",
            )
        offset += width
    if offset != env.obs_groups_spec["obs"]:
        raise ValueError("Resolved observation layout does not match policy input")
    if env.action_manager.active_terms != ["joint_pos"]:
        raise ValueError("Export requires one joint-position action term")
    action = env.action_manager.get_term("joint_pos")
    robot = env.scene[action.cfg.entity_name]
    if tuple(robot.actuator_names) != tuple(robot.joint_names):
        raise ValueError("Export requires matching G1 actuator and joint name order")
    _, kp, kd = robot.bind_actuator_gain_write(None, term_name="export_nominal_gains")
    ids = action.target_ids

    def vector(value: Any) -> list:
        return cast(list, np.broadcast_to(value, (1, action.action_dim))[0].tolist())

    imu_frame = "pelvis"
    for entry in layout:
        if entry["name"] in ("root_ang_vel_history", "base_ang_vel"):
            sensor_name = (entry["owner"].get("params") or {}).get("sensor_name")
            if sensor_name == "torso_gyro":
                imu_frame = "torso"
            break

    return dict(
        task_name=str(cfg.training.task_name),
        imu_frame=imu_frame,
        input=dict(name="obs", dtype="float32", shape=[1, offset], layout=layout),
        output=dict(name="actions", dtype="float32", shape=[1, action.action_dim]),
        observation_joint_names=list(robot.joint_names),
        action_joint_names=action.target_names,
        default_joint_angles=robot.data.default_joint_pos[0, ids].tolist(),
        default_joint_velocities=robot.data.default_joint_vel[0, ids].tolist(),
        action_scale=vector(action.scale),
        action_offset=vector(action.offset),
        nominal_kp=np.asarray(kp).reshape(-1)[ids].tolist(),
        nominal_kd=np.asarray(kd).reshape(-1)[ids].tolist(),
        joint_position_limits=robot.data.soft_joint_pos_limits[ids].tolist(),
        action_owner=OmegaConf.to_container(cfg.env.actions.joint_pos, resolve=True),
        action_equation="target = scale * raw_action + offset + joint_default_bias - encoder_bias",
        previous_action="previous raw actor output, before scale/offset",
        control_dt=float(cfg.env.ctrl_dt),
        control_hz=1.0 / float(cfg.env.ctrl_dt),
        inspection=dict(backend="mujoco", device="cpu", seed=1, disabled="env.events"),
        scope="Model export and numerical parity; no hardware runtime or robot validation",
    )


def _load_actor(cfg: DictConfig, saved: dict, contract: dict) -> MLPModel:
    train = normalize_ppo_train_cfg(algo_config_dict(cfg))
    options = train["actor"].copy()
    if options.pop("class_name") != "rsl_rl.models.MLPModel":
        raise ValueError("Only the feedforward PPO MLP actor is supported")
    groups = train["obs_groups"]["actor"]
    if len(groups) != 1 or groups[0] not in {"actor", "policy", "obs"}:
        raise ValueError("Actor must use exactly the declared policy observation group")
    width = contract["input"]["shape"][1]
    observations = TensorDict({groups[0]: torch.zeros(1, width)}, batch_size=[1])
    actor = MLPModel(
        observations, train["obs_groups"], "actor", contract["output"]["shape"][1], **options
    )
    state = saved["actor_state_dict"]
    if any(not isinstance(v, torch.Tensor) or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Actor state must contain only finite tensors")
    actor.load_state_dict(state, strict=True)
    if options["obs_normalization"]:
        count = state["obs_normalizer.count"]
        if count.dtype != torch.int64 or count.numel() != 1 or int(count) <= 0:
            raise ValueError("A populated int64 observation normalizer is required")
        if "synchronous" in saved and int(count) != saved["synchronous"]["total_transitions"]:
            raise ValueError("Normalizer count does not match the synchronous training budget")
    actor.eval().requires_grad_(False)
    normalization: dict[str, Any] = dict(
        embedded_in_onnx=bool(options["obs_normalization"]),
        input="raw assembled policy observations; do not normalize again",
    )
    if options["obs_normalization"]:
        normalizer = cast(Any, actor.obs_normalizer)
        normalization.update(sample_count=int(normalizer.count), epsilon=float(normalizer.eps))
    contract["normalization"] = normalization
    return actor


def _observations(
    env: Any, actor: Any, count: int, supplied: Path | None
) -> tuple[np.ndarray, dict]:
    origin: dict[str, Any]
    if supplied is not None:
        with np.load(supplied, allow_pickle=False) as data:
            samples = data["obs"].copy()
        origin = dict(
            kind="user_supplied_recorded_observations", path=str(supplied), sha256=_hash(supplied)
        )
    else:
        obs, _ = env.reset(seed=1)
        rows = []
        with torch.inference_mode():
            for _ in range(count):
                rows.append(obs["obs"][0].copy())
                action = actor(torch.as_tensor(obs["obs"], dtype=torch.float32)).numpy()
                obs = env.step(action).obs
        samples = np.asarray(rows)
        origin = dict(
            kind="mujoco_policy_rollout",
            seed=1,
            reset_event_parameter_randomization=False,
            command_randomization="retained_from_saved_owner",
        )
    if (
        samples.dtype != np.float32
        or samples.ndim != 2
        or samples.shape[0] < 2
        or samples.shape[1] != env.obs_groups_spec["obs"]
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Recorded obs must be finite float32 [N >= 2, actor_width]")
    return samples, origin


def _export_verified(actor: Any, samples: np.ndarray, path: Path) -> dict:
    import onnxruntime as ort

    torch.onnx.export(
        actor,
        (torch.from_numpy(samples[:1]),),
        str(path),
        opset_version=18,
        input_names=["obs"],
        output_names=["actions"],
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    max_error, total_error = 0.0, 0.0
    with torch.inference_mode():
        for row in samples:
            obs = row[None, :]
            expected = actor(torch.from_numpy(obs)).numpy()
            actual = session.run(["actions"], {"obs": obs})[0]
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                raise ValueError("ONNX produced invalid actions")
            error = np.abs(actual - expected)
            if not np.isfinite(expected).all() or not np.allclose(
                actual, expected, rtol=1e-5, atol=1e-4
            ):
                raise ValueError("ONNX/PyTorch numerical parity failed")
            max_error = max(max_error, float(error.max()))
            total_error += float(error.mean())
    return dict(
        samples=len(samples),
        max_abs_error=max_error,
        mean_abs_error=total_error / len(samples),
        atol=1e-4,
        rtol=1e-5,
    )


def export_motion_policy(
    checkpoint: Path,
    output: Path,
    *,
    root: Path,
    observations: Path | None = None,
    steps: int = 64,
) -> dict:
    """Write a fresh verified bundle, using real CPU rollout observations by default.

    ``observations`` may name a recorded NPZ with float32 ``obs[N,D]``. Its
    provenance is labeled caller-supplied; generated random inputs are never
    substituted for missing rollout data. A manifest is published only after
    every sample passes ONNX Runtime comparison.
    """
    checkpoint, root, output = (
        checkpoint.resolve(strict=True),
        root.resolve(strict=True),
        output.resolve(),
    )
    if output.exists() or steps < 2:
        raise ValueError("Use a fresh output directory and at least two rollout steps")
    cfg, saved, assets = _load_training(checkpoint, root)
    motion_value = cfg.env.commands.motion.params.motion_file
    if not isinstance(motion_value, str):
        raise ValueError("This export requires a single reference motion file")
    motion = (root / "src/unilab/assets" / motion_value).resolve(strict=True)
    with np.load(motion, allow_pickle=False) as reference:
        reference_info = dict(
            fps=int(reference["fps"].reshape(-1)[0]), frames=len(reference["joint_pos"])
        )
    with closing(_make_env(cfg, root)) as env:
        contract = _resolved_contract(env, cfg)
        actor = _load_actor(cfg, saved, contract).as_onnx(verbose=False).cpu().eval()
        samples, origin = _observations(env, actor, steps, observations)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".motion-export-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        parity = _export_verified(actor, samples, stage / "policy.onnx")
        np.savez_compressed(stage / "observations.npz", obs=samples)
        shutil.copy2(motion, stage / "reference_motion.npz")
        shutil.copy2(checkpoint.parent / "run_config.json", stage / "run_config.json")
        contract.update(
            checkpoint=dict(
                path=str(checkpoint), sha256=_hash(checkpoint), iteration=saved["iter"]
            ),
            files={
                name: _hash(stage / name)
                for name in (
                    "policy.onnx",
                    "reference_motion.npz",
                    "observations.npz",
                    "run_config.json",
                )
            },
            training_assets=assets,
            training_asset_hashes_verified=bool(assets),
            observation_samples=origin,
            verification=parity,
            reference_owner=OmegaConf.to_container(cfg.env.commands.motion, resolve=True),
            reference=reference_info,
        )
        (stage / "manifest.json").write_text(json.dumps(contract, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    return contract
