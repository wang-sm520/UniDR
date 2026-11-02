"""Export parity and contract guards with explicit synthetic test fixtures."""

import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from uni_rl.algos.rsl_rl import normalize_ppo_train_cfg

from unilab.base.config_adapter import BackendAdapter
from unilab.training import motion_export as export
from unilab.training.run import algo_config_dict
from unilab.utils.sim2sim import extract_contract_snapshot

ROOT = Path(__file__).parents[2]


class FakeEnv:
    def __init__(self, cfg):
        dims = dict(
            command=58,
            motion_anchor_pos_b=3,
            motion_anchor_ori_b=6,
            base_lin_vel=3,
            base_ang_vel=3,
            joint_pos=29,
            joint_vel=29,
            actions=29,
        )
        active = [
            name for name, term in cfg.env.observations.actor.terms.items() if term is not None
        ]
        self.width = sum(dims[name] for name in active)
        self.obs_groups_spec = {"obs": self.width, "critic": 286}
        self.observation_manager = SimpleNamespace(
            active_terms={"actor": active},
            group_obs_term_dim={"actor": [(dims[name],) for name in active]},
            get_term_cfg=lambda *_: SimpleNamespace(history_length=0),
        )
        names = list(cfg.env.scene.entities.robot.joint_names)
        action = SimpleNamespace(
            cfg=SimpleNamespace(entity_name="robot"),
            target_ids=np.arange(29),
            target_names=names,
            action_dim=29,
            scale=0.25,
            offset=np.zeros((1, 29)),
        )
        self.action_manager = SimpleNamespace(active_terms=["joint_pos"], get_term=lambda _: action)
        self.scene = {
            "robot": SimpleNamespace(
                joint_names=names,
                actuator_names=names,
                data=SimpleNamespace(
                    default_joint_pos=np.zeros((1, 29)),
                    default_joint_vel=np.zeros((1, 29)),
                    soft_joint_pos_limits=np.tile([-2.0, 2.0], (29, 1)),
                ),
                bind_actuator_gain_write=lambda *_, **__: (
                    np.arange(29),
                    np.arange(29) + 20,
                    np.ones(29),
                ),
            )
        }
        self.closed = False
        self.tick = 0

    def reset(self, **_):
        return {"obs": np.full((1, self.width), 0.25, np.float32)}, {}

    def step(self, actions):
        assert actions.shape == (1, 29)
        self.tick += 1
        return SimpleNamespace(obs={"obs": np.full((1, self.width), self.tick / 10, np.float32)})

    def close(self):
        self.closed = True


@pytest.fixture(params=["g1_motion_tracking", "g1_motion_tracking_deploy"])
def run(request, tmp_path, monkeypatch):
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose(
            "config", [f"task={request.param}/mujoco", "algo.empirical_normalization=true"]
        )
    cfg.algo.policy.actor_hidden_dims = [8]
    env = FakeEnv(cfg)
    train = normalize_ppo_train_cfg(algo_config_dict(cfg))
    options = train["actor"].copy()
    options.pop("class_name")
    actor = MLPModel(
        TensorDict({"actor": torch.zeros(1, env.width)}, batch_size=[1]),
        train["obs_groups"],
        "actor",
        29,
        **options,
    )
    actor.obs_normalizer.update(torch.arange(4 * env.width).reshape(4, env.width).float() / 100)
    checkpoint = tmp_path / "model_1.pt"
    torch.save({"iter": 1, "actor_state_dict": actor.state_dict()}, checkpoint)
    (tmp_path / "run_config.json").write_text(
        json.dumps(
            dict(
                config=OmegaConf.to_container(cfg, resolve=True),
                contract_snapshot=extract_contract_snapshot(cfg),
            )
        )
    )
    motion = tmp_path / "src/unilab/assets" / cfg.env.commands.motion.params.motion_file
    motion.parent.mkdir(parents=True)
    np.savez(motion, fps=np.array([50]), joint_pos=np.zeros((2, 29)))
    monkeypatch.setattr(export, "_make_env", lambda *_: env)
    return tmp_path, checkpoint, env, actor


def test_bundle_uses_owner_dimensions_and_embedded_normalizer(run):
    root, checkpoint, env, actor = run
    output = root / "export"
    manifest = export.export_motion_policy(checkpoint, output, root=root, steps=4)
    assert env.closed
    assert manifest["input"]["shape"] == [1, env.width]
    assert manifest["input"]["layout"][-1]["offset"] + 29 == env.width
    assert manifest["output"]["shape"] == [1, 29]
    assert manifest["normalization"]["embedded_in_onnx"]
    assert manifest["control_hz"] == 50
    assert manifest["nominal_kp"] == list(range(20, 49))
    assert manifest["verification"]["samples"] == 4
    assert manifest["observation_samples"] == {
        "kind": "mujoco_policy_rollout",
        "seed": 1,
        "reset_event_parameter_randomization": False,
        "command_randomization": "retained_from_saved_owner",
    }
    for filename, digest in manifest["files"].items():
        assert export._hash(output / filename) == digest
    obs = np.load(output / "observations.npz")["obs"][:1]
    actor.eval()
    with torch.inference_mode():
        expected = actor(TensorDict({"actor": torch.from_numpy(obs)}, batch_size=[1])).numpy()
    actual = ort.InferenceSession(str(output / "policy.onnx")).run(None, {"obs": obs})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)


def test_mimic_manifest_records_resolved_windows_and_reset_semantics():
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", ["task=g1_flip_tracking/genesis_mimic"])
    with closing(export._make_env(cfg, ROOT)) as env:
        manifest = export._resolved_contract(env, cfg)
    assert manifest["input"]["shape"] == [1, 839]
    layout = manifest["input"]["layout"]
    assert [t["width"] for t in layout] == [232, 48, 24, 21, 21, 203, 203, 87]
    assert [t["offset"] for t in layout] == [0, 232, 280, 304, 325, 346, 549, 752]
    assert layout[2]["yaw_method"] == "projected_yaw_quat"
    assert layout[2]["x_axis_xy_threshold"] == 0.1
    assert layout[2]["z_convention"] == "absolute_height"
    for term in layout:
        assert term["size"] == term["width"]
        assert term["owner"]["noise"] is None
    for term in layout[:3]:
        assert term["future_steps"] == [-8, -4, -2, 0, 1, 2, 3, 4]
        assert term["flatten_order"] == "steps_then_components"
        assert term["reset_fill"] == "not_applicable"
        assert term["window_clamp"] == "clip_boundaries"
        assert term["history_length"] == 1
    for term in layout[3:]:
        actions = term["name"] == "prev_actions"
        assert term["history_lags"] == ([0, 1, 2] if actions else [0, 1, 2, 3, 4, 8, 16])
        assert term["history_length"] == (3 if actions else 17)
        assert term["history_order"] == "listed_lags_newest_first"
        assert term["flatten_order"] == "lags_then_components"
        assert term["history_storage"] == "after_noise_clip_scale"
        assert term["reset_fill"] == ("zeros" if actions else "current_frame")
    assert manifest["previous_action"] == "previous raw actor output, before scale/offset"


def test_supplied_observations_are_used_and_identified(run):
    root, checkpoint, env, _ = run
    supplied = root / "captured.npz"
    np.savez(supplied, obs=np.full((3, env.width), 0.75, np.float32))
    manifest = export.export_motion_policy(
        checkpoint, root / "export", root=root, observations=supplied
    )
    assert env.tick == 0
    assert manifest["observation_samples"]["sha256"] == export._hash(supplied)
    assert manifest["observation_samples"]["kind"] == "user_supplied_recorded_observations"
    assert manifest["verification"]["samples"] == 3


@pytest.mark.parametrize("damage", ["nan", "width", "dtype", "one_row"])
def test_invalid_recorded_observations_fail_without_publishing(run, damage):
    root, checkpoint, env, _ = run
    obs = np.ones((3, env.width), np.float32)
    if damage == "nan":
        obs[0, 0] = np.nan
    elif damage == "width":
        obs = obs[:, :-1]
    elif damage == "dtype":
        obs = obs.astype(np.float64)
    else:
        obs = obs[:1]
    supplied = root / "bad.npz"
    np.savez(supplied, obs=obs)
    with pytest.raises(ValueError, match="Recorded obs"):
        export.export_motion_policy(checkpoint, root / "export", root=root, observations=supplied)
    assert env.closed and not (root / "export").exists()


@pytest.mark.parametrize("damage", ["shape", "missing_normalizer", "empty_normalizer"])
def test_mismatched_checkpoint_shape_and_missing_normalizer_fail(run, damage):
    root, checkpoint, env, _ = run
    saved = torch.load(checkpoint, weights_only=False)
    if damage == "shape":
        saved["actor_state_dict"]["mlp.0.weight"] = torch.zeros(8, env.width + 1)
    elif damage == "missing_normalizer":
        del saved["actor_state_dict"]["obs_normalizer._mean"]
    else:
        saved["actor_state_dict"]["obs_normalizer.count"].zero_()
    torch.save(saved, checkpoint)
    with pytest.raises((RuntimeError, ValueError), match="size mismatch|Missing key|normalizer"):
        export.export_motion_policy(checkpoint, root / "export", root=root)
    assert env.closed and not (root / "export").exists()


def test_parity_failure_cannot_publish_bundle(run, monkeypatch):
    root, checkpoint, _, _ = run

    class DivergentSession:
        def __init__(self, *_, **__):
            pass

        def run(self, *_):
            return [np.full((1, 29), 1e6, np.float32)]

    monkeypatch.setattr(ort, "InferenceSession", DivergentSession)
    with pytest.raises(ValueError, match="numerical parity"):
        export.export_motion_policy(checkpoint, root / "export", root=root, steps=2)
    assert not (root / "export").exists()
    assert not list(root.glob(".motion-export-*"))


def test_modified_contract_is_rejected_before_environment_creation(run, monkeypatch):
    root, checkpoint, _, _ = run
    path = root / "run_config.json"
    contents = json.loads(path.read_text())
    contents["config"]["env"]["actions"]["joint_pos"]["scale"] = 2.0
    path.write_text(json.dumps(contents))
    monkeypatch.setattr(export, "_make_env", lambda *_: pytest.fail("must fail before physics"))
    with pytest.raises(ValueError, match="training contract"):
        export.export_motion_policy(checkpoint, root / "export", root=root)


@pytest.mark.parametrize("change", ["execution", "geometry", "asset", "incomplete"])
def test_synchronous_export_checks_saved_behavior_and_assets(run, change):
    root, checkpoint, _, _ = run
    path = root / "run_config.json"
    record = json.loads(path.read_text())
    cfg = OmegaConf.create(record["config"])
    source_env = BackendAdapter(cfg, root_dir=root, algo_name="ppo").build_task_env_cfg_override()
    algorithm = normalize_ppo_train_cfg(algo_config_dict(cfg))
    for key in ("resume", "resume_path", "load_run", "checkpoint", "max_iterations"):
        algorithm.pop(key, None)
    motion = "src/unilab/assets/" + cfg.env.commands.motion.params.motion_file
    if change == "geometry":
        source_env["scene"]["entities"]["robot"]["geom_names"] = ["different_collision"]
    elif change == "execution":
        source_env["isaacgym_use_gpu_pipeline"] = False
        source_env["isaacgym_use_gpu_physx"] = False
        source_env["isaacgym_device_id"] = 3
    behavior = dict(
        sources=[dict(source="isaacgym", env=source_env)],
        algorithm=algorithm,
        assets={motion: export._hash(root / motion)},
    )
    digest = sha256(json.dumps(behavior, sort_keys=True, default=str).encode()).hexdigest()
    (root / "sources_manifest.json").write_text(json.dumps(dict(behavior, digest=digest)))
    record["run"] = {"manifest_digest": digest}
    path.write_text(json.dumps(record))
    saved = torch.load(checkpoint, weights_only=False)
    saved["synchronous"] = dict(
        complete=change != "incomplete",
        next_iteration=saved["iter"] + 1,
        total_transitions=4,
        contract=dict(manifest_digest=digest, train_cfg=algorithm),
    )
    torch.save(saved, checkpoint)
    if change == "asset":
        (root / motion).write_bytes(b"changed reference motion")
    reject_geometry = change == "geometry" and bool(source_env.get("events"))
    if reject_geometry or change in {"asset", "incomplete"}:
        with pytest.raises(ValueError, match="owner differs|asset changed|synchronous checkpoint"):
            export._load_training(checkpoint, root)
    else:
        _, _, assets = export._load_training(checkpoint, root)
        assert assets == behavior["assets"]
