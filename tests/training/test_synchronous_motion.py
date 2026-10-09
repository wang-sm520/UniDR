"""Fixed dance-task ownership, pinned assets, and opt-in physical source checks."""

import os
import pickle
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.base.env_factory import registry_env_factory
from unilab.training.synchronous import MOTION_PINS, SOURCE_ORDER, build_manifest, build_sources

ROOT = Path(__file__).parents[2]
MOTION = "motions/g1/dance1_subject2_part.npz"


@pytest.fixture
def hydra_config():
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        yield


def config(owner="unidr_single_gpu", *overrides):
    return compose("config", [f"task=g1_motion_tracking/{owner}", *overrides])


@pytest.mark.parametrize("owner,ids", [("single", (0, 0, 0)), ("four", (0, 1, 2))])
def test_fixed_motion_sources_and_picklable_task_identity(hydra_config, owner, ids):
    registry.ensure_registries()
    assert set(SOURCE_ORDER) <= set(
        registry.list_registered_envs()["G1MotionTracking"]["available_backends"]
    )
    cfg = config(f"unidr_{owner}_gpu")
    specs, snapshots = build_sources(cfg, ROOT)
    assert tuple(spec.source_id for spec in specs) == SOURCE_ORDER
    assert [spec.num_envs for spec in specs] == [1024] * 4
    assert sum(spec.num_envs for spec in specs) == 4096
    assert cfg.algo.max_iterations == 10000
    assert cfg.unidr.get("adaptive") is None
    assert (
        cfg.training.device == cfg.unidr.learner_device == f"cuda:{0 if owner == 'single' else 3}"
    )
    for spec, device_id in zip(specs, ids):
        assert spec.env_cfg_override[f"{spec.source_id}_device_id"] == device_id
    for spec in specs:
        expected = registry_env_factory("G1MotionTracking", spec.source_id)
        restored = pickle.loads(pickle.dumps(spec.factory))
        assert restored.func is expected.func and restored.args == expected.args
    assert snapshots[-1]["device"] == "cpu"
    assert [spec.env_cfg_override["seed"] for spec in specs] == [2, 3, 4, 5]


def test_motion_owner_preserves_native_dance_behavior(hydra_config):
    native = config("mujoco")
    joint = config("unidr")
    expected = OmegaConf.to_container(native.env, resolve=True)
    expected.update(motrix_disable_self_collision=True, genesis_enable_self_collision=False)
    assert OmegaConf.to_container(joint.env, resolve=True) == expected
    assert joint.reward == native.reward
    expected_algo = OmegaConf.to_container(native.algo, resolve=True)
    expected_algo.update(num_envs=1024, max_iterations=10000, empirical_normalization=True)
    expected_algo["obs_groups"]["critic"] = ["critic"]
    assert OmegaConf.to_container(joint.algo, resolve=True) == expected_algo
    assert joint.env.commands.motion.params.motion_file == MOTION
    assert joint.env.commands.motion.params.sampling_mode == "adaptive"
    assert joint.env.actions.joint_pos.scale == 0.25
    assert joint.env.sim_dt == pytest.approx(1 / 150)


@pytest.mark.parametrize(
    "override,match",
    [
        ("training.task_name=G1FlipTracking", "task|identity|owner"),
        ("unidr.sources.0.task=g1_flip_tracking/unidr_isaacsim", "task|identity|owner"),
        ("+unidr.adaptive.enabled=false", "adaptive|fixed"),
        ("reward.motion_body_pos.weight=2.0", "behavior"),
        ("env.commands.motion.params.pose_range.x=[0.0,0.0]", "behavior|contract"),
        ("env.actions.joint_pos.scale=0.5", "policy contract"),
        ("algo.obs_groups.critic=[actor]", "policy contract|PPO parameters"),
        ("algo.empirical_normalization=false", "policy contract|PPO parameters"),
    ],
)
def test_motion_rejects_mixed_or_changed_sources(hydra_config, override, match):
    with pytest.raises(ValueError, match=match):
        build_sources(config("unidr_single_gpu", override), ROOT)


@pytest.mark.parametrize(
    "task,motion",
    [("g1_motion_tracking", MOTION), ("g1_flip_tracking", "motions/g1/flip_360_001__A304.npz")],
)
def test_each_task_manifest_rejects_modified_motion(
    hydra_config, monkeypatch, tmp_path, task, motion
):
    monkeypatch.setattr("unilab.training.synchronous.ensure_robot_assets_for_paths", lambda _: None)
    monkeypatch.setattr("unilab.training.synchronous.resolve_motion_files", lambda _: None)
    monkeypatch.setattr("unilab.training.synchronous.get_git_info", lambda _: {})
    monkeypatch.setattr("unilab.training.synchronous.importlib.metadata.version", lambda _: "test")
    cfg = compose("config", [f"task={task}/unidr_single_gpu"])
    _, snapshots = build_sources(cfg, ROOT)
    asset_root = tmp_path / "src/unilab/assets"
    robot = asset_root / "robots/g1/g1.xml"
    robot.parent.mkdir(parents=True)
    robot.write_bytes((ROOT / "src/unilab/assets/robots/g1/g1.xml").read_bytes())
    motion_path = asset_root / motion
    motion_path.parent.mkdir(parents=True)
    motion_path.write_bytes(b"isolated manifest fixture")
    monkeypatch.setitem(
        MOTION_PINS, cfg.training.task_name, (motion, sha256(motion_path.read_bytes()).hexdigest())
    )
    manifest = build_manifest(cfg, tmp_path, snapshots)
    assert len(manifest["assets"][str(motion_path.relative_to(tmp_path))]) == 64
    original = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda path: b"damaged motion" if path == motion_path else original(path),
    )
    with pytest.raises(ValueError, match="motion|pinned"):
        build_manifest(cfg, tmp_path, snapshots)
    monkeypatch.setattr(Path, "read_bytes", original)
    cfg.env.commands.motion.params.motion_file = (
        "motions/g1/flip_360_001__A304.npz" if motion == MOTION else MOTION
    )
    with pytest.raises(ValueError, match="motion|pinned"):
        build_manifest(cfg, tmp_path, snapshots)


@pytest.mark.slow
def test_real_motion_source_reference_reset_and_step(hydra_config, monkeypatch):
    backend = os.environ.get("UNIDR_MOTION_REAL_BACKEND")
    if backend is None:
        pytest.skip("set UNIDR_MOTION_REAL_BACKEND for a two-environment physical source check")
    assert backend in SOURCE_ORDER
    cfg = config(f"unidr_{backend}", "algo.num_envs=2", "training.device=cpu")
    params = cfg.env.commands.motion.params
    # Remove reset perturbations only for this reference-mapping check.
    for ranges in (params.pose_range, params.velocity_range):
        for name in ranges:
            ranges[name] = [0.0, 0.0]
    params.joint_position_range = [0.0, 0.0]
    override = BackendAdapter(cfg, root_dir=ROOT, algo_name="ppo").build_task_env_cfg_override()
    with closing(registry_env_factory("G1MotionTracking", backend)(2, override)) as env:
        motion = env.command_manager.get_term("motion")
        robot = env.scene["robot"]
        last = motion.motion.num_frames - 1
        assert motion.motion.num_clips == 1 and last > 224
        assert env.action_space.shape == (29,)
        assert env.obs_groups_spec == {"obs": 160, "critic": 286}

        def fixed_phase(ids):
            motion.sampler.current_frames[ids] = phase
            motion.sampler.current_clip_indices[ids] = 0
            motion.sampler.current_clip_end_frames[ids] = last
            return motion.sampler.current_frames[ids]

        monkeypatch.setattr(motion.sampler, "sample_frames", fixed_phase)
        for phase in (0, last // 2, last):
            obs, _ = env.reset(np.arange(2, dtype=np.int32))
            reference = motion.motion.get_motion_at_frame(motion.time_steps)
            assert np.array_equal(motion.time_steps, [phase, phase])
            assert all(np.isfinite(value).all() for value in obs.values())
            np.testing.assert_allclose(robot.data.joint_pos, reference.joint_pos, atol=1e-5, rtol=0)
            np.testing.assert_allclose(robot.data.joint_vel, reference.joint_vel, atol=1e-5, rtol=0)
            np.testing.assert_allclose(
                robot.data.body_link_pos_w,
                reference.body_pos_w + env.scene.env_origins[:, None, :],
                atol=1e-4,
                rtol=0,
            )
            dot = np.sum(robot.data.body_link_quat_w * reference.body_quat_w, axis=-1)
            np.testing.assert_allclose(np.abs(dot), 1, atol=1e-5, rtol=0)
            state = env.step(np.zeros((2, 29), dtype=np.float32))
            assert np.isfinite(state.reward).all()
            assert all(np.isfinite(value).all() for value in state.obs.values())
