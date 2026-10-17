"""Synthetic artifact guards; these tests never construct a physics environment."""

import copy
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from uni_rl.algos.rsl_rl import normalize_ppo_train_cfg

from unilab.base.config_adapter import BackendAdapter
from unilab.training import motion_export
from unilab.training.run import algo_config_dict
from unilab.utils.sim2sim import extract_contract_snapshot
from unilab.visualization import motion_preflight as preflight

ROOT = Path(__file__).parents[2]


@pytest.fixture(params=["g1_motion_tracking", "g1_motion_tracking_deploy"])
def artifact(request, tmp_path, monkeypatch):
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", [f"task={request.param}/unidr_single_gpu"])
    actor_dim = 154 if request.param == "g1_motion_tracking_deploy" else 160
    cfg.algo.policy.actor_hidden_dims = [8]
    cfg.algo.policy.critic_hidden_dims = [8]
    algorithm = normalize_ppo_train_cfg(algo_config_dict(cfg))
    for key in ("resume", "resume_path", "load_run", "checkpoint", "max_iterations"):
        algorithm.pop(key, None)
    observations = TensorDict(
        {"actor": torch.zeros(1, actor_dim), "critic": torch.zeros(1, 286)}, batch_size=[1]
    )
    models = []
    for name, width in (("actor", 29), ("critic", 1)):
        options = copy.deepcopy(algorithm[name])
        options.pop("class_name")
        model = MLPModel(observations, algorithm["obs_groups"], name, width, **options)
        model.obs_normalizer.count.fill_(preflight.TRANSITIONS)
        models.append(model)
    params = [parameter for model in models for parameter in model.parameters()]
    saved = dict(
        iter=9999,
        actor_state_dict=models[0].state_dict(),
        critic_state_dict=models[1].state_dict(),
        optimizer_state_dict=dict(
            param_groups=[dict(params=list(range(len(params))), lr=1e-5)],
            state={
                index: dict(
                    step=torch.tensor(200000.0),
                    exp_avg=torch.zeros_like(parameter),
                    exp_avg_sq=torch.zeros_like(parameter),
                )
                for index, parameter in enumerate(params)
            },
        ),
        synchronous=dict(
            format=1,
            complete=True,
            next_iteration=10000,
            policy_version=10000,
            normalizer_version=240000,
            optimizer_steps=200000,
            learning_rate=1e-5,
            total_transitions=preflight.TRANSITIONS,
            generation=0,
            contract=dict(
                num_envs=4096,
                sources=[
                    (name, i * 1024, (i + 1) * 1024)
                    for i, name in enumerate(preflight.SOURCE_ORDER)
                ],
                train_cfg=algorithm,
            ),
        ),
    )
    model_path = tmp_path / cfg.env.scene.model_file
    model_path.parent.mkdir(parents=True)
    model_path.write_text("<mujoco/>")
    motion_path = tmp_path / "src/unilab/assets" / preflight.MOTION
    motion_path.parent.mkdir(parents=True)
    np.savez(motion_path, fps=np.array([50]), joint_pos=np.zeros((870, 29)))
    env = BackendAdapter(cfg, root_dir=tmp_path, algo_name="ppo").build_task_env_cfg_override()
    sources = [
        dict(source=source.name, device=source.device, env=copy.deepcopy(env))
        for source in cfg.unidr.sources
    ]
    if actor_dim == 154:
        sources[1]["env"].update(isaacgym_use_gpu_physx=False, isaacgym_use_gpu_pipeline=False)
    else:
        for source in sources[:3]:
            source["env"]["scene"]["entities"]["robot"]["geom_names"] = None
    manifest = dict(
        sources=sources,
        algorithm=algorithm,
        assets={
            str(path.relative_to(tmp_path)): sha256(path.read_bytes()).hexdigest()
            for path in (model_path, motion_path)
        },
    )
    run = dict(
        config=OmegaConf.to_container(cfg, resolve=True),
        contract_snapshot=extract_contract_snapshot(cfg),
        run=dict(mode="synchronous_four_source"),
    )
    checkpoint = tmp_path / "model_9999.pt"

    def save(*, resign=False):
        if resign or "digest" not in manifest:
            behavior = {key: manifest[key] for key in ("sources", "algorithm", "assets")}
            digest = sha256(json.dumps(behavior, sort_keys=True, default=str).encode()).hexdigest()
            manifest["digest"] = digest
            run["run"]["manifest_digest"] = digest
            saved["synchronous"]["contract"]["manifest_digest"] = digest
        torch.save(saved, checkpoint)
        (tmp_path / "run_config.json").write_text(json.dumps(run))
        (tmp_path / "sources_manifest.json").write_text(json.dumps(manifest))

    save()
    audit = dict(
        audit_passed=True,
        audit_mode="full_run",
        iterations=10000,
        num_envs_per_source=1024,
        total_transitions=preflight.TRANSITIONS,
        optimizer_steps=200000,
        source_order=list(preflight.SOURCE_ORDER),
        source_total_transitions=dict.fromkeys(preflight.SOURCE_ORDER, preflight.TRANSITIONS // 4),
        generations=[0],
        history=[dict(resume_checkpoint=None)],
        final_checkpoint=str(checkpoint),
    )
    calls = []

    def audit_run(directory, *, expected_iterations, num_envs):
        calls.append((directory, expected_iterations, num_envs))
        return dict(
            final_checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
            manifest_digest=manifest["digest"],
            **audit,
        )

    monkeypatch.setattr(preflight, "audit_run", audit_run)
    monkeypatch.setattr(
        motion_export, "registry_env_factory", lambda *_: pytest.fail("physics before preflight")
    )
    return checkpoint, tmp_path, run, saved, manifest, audit, save, calls


def test_frozen_actor_preserves_saved_owner_and_uses_strict_resolver(artifact, monkeypatch):
    checkpoint, root, run, _, _, _, _, calls = artifact
    before = (root / "run_config.json").read_bytes()
    resolve = preflight.resolve_sim2sim_config
    resolved = []

    def checked_resolver(directory, cfg, *, algo_name, strict):
        assert strict is True
        resolved.append(True)
        return resolve(directory, cfg, algo_name=algo_name, strict=strict)

    monkeypatch.setattr(preflight, "resolve_sim2sim_config", checked_resolver)
    plan, audit = preflight.preflight(checkpoint, root)
    assert calls == [(root, 10000, 1024)] and resolved == [True]
    assert audit["audit_passed"] and plan.metadata["strict_preflight"]
    task_name = run["config"]["training"]["task_name"]
    actor_dim = 154 if task_name == "G1MotionTrackingDeploy" else 160
    assert plan.metadata["actor_dim"] == actor_dim and plan.metadata["critic_dim"] == 286
    assert plan.config.training.task_name == task_name
    assert plan.metadata["task_name"] == task_name
    assert plan.metadata["sim_dt"] == run["config"]["env"]["sim_dt"]
    assert plan.config.training.sim_backend == "mujoco"
    assert plan.config.training.device == "cpu"
    assert OmegaConf.to_container(plan.config.env).get("events") == run["config"]["env"].get(
        "events"
    )
    assert OmegaConf.to_container(plan.config.env.commands) == run["config"]["env"]["commands"]
    assert not plan.metadata["evaluation_overrides_applied"]
    assert not plan.actor.training and not any(p.requires_grad for p in plan.actor.parameters())
    state = {key: value.clone() for key, value in plan.actor.state_dict().items()}
    with torch.inference_mode():
        actions = plan.actor(TensorDict({"actor": torch.zeros(1, actor_dim)}, batch_size=[1]))
    assert actions.shape == (1, 29) and torch.isfinite(actions).all()
    assert all(torch.equal(value, plan.actor.state_dict()[key]) for key, value in state.items())
    assert (root / "run_config.json").read_bytes() == before


@pytest.mark.parametrize("damage", ["geometry", "event", "reward", "algorithm", "digest", "asset"])
def test_saved_behavior_and_assets_fail_closed_before_audit(artifact, damage):
    checkpoint, root, run, _, manifest, _, save, calls = artifact
    if damage == "geometry":
        manifest["sources"][0]["env"]["scene"]["entities"]["robot"]["geom_names"] = ["other"]
    elif damage == "event":
        manifest["sources"][0]["env"]["events"] = {}
    elif damage == "reward":
        manifest["sources"][0]["env"]["rewards"]["action_rate_l2"]["weight"] = -999
    elif damage == "algorithm":
        manifest["algorithm"]["algorithm"]["num_learning_epochs"] = 4
    elif damage == "digest":
        manifest["digest"] = "bad"
    else:
        (root / "src/unilab/assets" / preflight.MOTION).write_bytes(b"changed")
    save(resign=damage in {"geometry", "event", "reward", "algorithm"})
    if damage == "geometry" and run["config"]["training"]["task_name"] == "G1MotionTracking":
        # The historical owner has no geometry-dependent events, and its
        # source backends deliberately use different geometry metadata.
        plan, _ = preflight.preflight(checkpoint, root)
        assert plan.metadata["actor_dim"] == 160
        return
    with pytest.raises(ValueError):
        preflight.preflight(checkpoint, root)
    assert not calls


@pytest.mark.parametrize(
    "damage",
    [
        "task",
        "resume",
        "strict",
        "missing_sync",
        "generation",
        "pool",
        "counter",
        "actor",
        "critic",
        "normalizer",
        "adam",
    ],
)
def test_wrong_owner_budget_and_model_shapes_fail_closed(artifact, damage):
    checkpoint, root, run, saved, _, _, save, _ = artifact
    if damage == "task":
        run["config"]["training"]["task_name"] = "G1FlipTracking"
    elif damage == "resume":
        run["config"]["algo"]["resume"] = True
    elif damage == "strict":
        run["config"]["training"]["sim2sim_strict"] = False
    elif damage == "missing_sync":
        saved.pop("synchronous")
    elif damage == "generation":
        saved["synchronous"]["generation"] = 1
    elif damage == "pool":
        saved["synchronous"]["contract"]["num_envs"] = 1024
    elif damage == "counter":
        saved["synchronous"]["optimizer_steps"] -= 20
    elif damage in {"actor", "critic"}:
        key = damage + "_state_dict"
        saved[key]["mlp.0.weight"] = saved[key]["mlp.0.weight"][:, :-1]
    elif damage == "normalizer":
        saved["critic_state_dict"]["obs_normalizer.count"].fill_(1)
    else:
        saved["optimizer_state_dict"]["state"][0]["step"].sub_(1)
    save()
    with pytest.raises((ValueError, RuntimeError)):
        preflight.preflight(checkpoint, root)


@pytest.mark.parametrize("change", ["wrong_timestep", "swapped_owner"])
def test_owner_identity_cannot_change_timestep_or_reinterpret_policy_width(artifact, change):
    checkpoint, root, run, _, manifest, _, save, _ = artifact
    original = run["config"]["training"]["task_name"]
    other = "G1MotionTracking" if original == "G1MotionTrackingDeploy" else "G1MotionTrackingDeploy"
    other_dt = 1.0 / 150.0 if other == "G1MotionTracking" else 0.005
    run["config"]["env"]["sim_dt"] = other_dt
    for source in manifest["sources"]:
        source["env"]["sim_dt"] = other_dt
    if change == "swapped_owner":
        run["config"]["training"]["task_name"] = other
    save(resign=True)
    with pytest.raises((ValueError, RuntimeError)):
        preflight.preflight(checkpoint, root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("audit_mode", "checkpoint_prefix"),
        ("generations", [0, 1]),
        ("history", [{"resume_checkpoint": "old.pt"}]),
        ("source_total_transitions", {"isaacsim": 983040000}),
        ("final_checkpoint", "/another/model_9999.pt"),
        ("audit_passed", False),
    ],
)
def test_audit_must_describe_this_complete_fresh_equal_ratio_run(artifact, field, value):
    checkpoint, root, _, _, _, audit, _, _ = artifact
    audit[field] = value
    with pytest.raises(ValueError, match="audit"):
        preflight.preflight(checkpoint, root)


def test_rejects_nonfinal_checkpoint_before_loading(artifact):
    checkpoint, root, *_ = artifact
    checkpoint = checkpoint.rename(root / "model_9500.pt")
    with pytest.raises(ValueError, match="fixed final"):
        preflight.preflight(checkpoint, root)
