"""Unit, config, export, and MuJoCo-to-deploy parity tests for Torso-IMU + BEMF + DR."""

from __future__ import annotations

import json
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from uni_rl.algos.rsl_rl import normalize_ppo_train_cfg

from unilab.base.config_adapter import BackendAdapter
from unilab.base.env_factory import registry_env_factory
from unilab.envs.mdp.observations import projected_gravity
from unilab.envs.mdp.rewards import actuator_bemf_excess_l2, joint_vel_limits_l2
from unilab.managers.manager_base import ManagerTermBaseCfg
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.training.motion_export import export_motion_policy
from unilab.training.run import algo_config_dict
from unilab.training.synchronous import build_sources
from unilab.utils.rotation import np_quat_apply_inverse
from unilab.utils.sim2sim import extract_contract_snapshot

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = REPO_ROOT / "src/unilab/conf/ppo"
DEPLOY_DIR = REPO_ROOT / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from unidr_g1_deploy.bundle import load_bundle  # noqa: E402
from unidr_g1_deploy.observation import ObservationBuilder, RobotState  # noqa: E402


def _make_stub_env(q: np.ndarray, dq: np.ndarray, q_target: np.ndarray, kp: np.ndarray, kd: np.ndarray):
    joint_names = ("left_knee_joint", "left_ankle_pitch_joint")
    data = SimpleNamespace(joint_pos=q, joint_vel=dq)

    class _StubEntity:
        name = "robot"
        actuator_names = joint_names

        def __init__(self) -> None:
            self.joint_names = joint_names
            self.data = data

        def bind_actuator_gain_write(self, ids, *, term_name):
            del term_name
            cols = np.arange(len(joint_names), dtype=np.intp) if ids == slice(None) else np.asarray(ids)
            return cols, kp[cols], kd[cols]

    action_term = SimpleNamespace(target=q_target)
    action_manager = SimpleNamespace(get_term=lambda name: action_term)
    return SimpleNamespace(
        num_envs=q.shape[0],
        scene={"robot": _StubEntity()},
        action_manager=action_manager,
    )


def test_actuator_bemf_excess_l2_safe_braking_and_motoring():
    # Env 0: inside safe envelope -> 0
    # Env 1: strong braking (tau_pd > 0, dq < 0) -> 0
    # Env 2: motoring above linear BEMF envelope on knee -> exact positive excess
    # Env 3: overspeed motoring (|dq| >= 0.85 * w_max) -> tau_safe = 0
    kp = np.array([100.0, 30.0])
    kd = np.array([5.0, 2.0])
    q = np.zeros((4, 2))
    dq = np.array(
        [
            [5.0, 0.0],       # safe motoring: tau_safe_knee = 0.9*139*(1 - 5/17) = 88.3059
            [-15.0, 0.0],     # braking: q_target=+1.5 -> tau_pd=+225 > 0 while dq=-15 < 0
            [-12.0, 0.0],     # motoring: q_target=-2.0 -> tau_pd=-200+60=-140, tau_safe=36.7941
            [18.0, 0.0],      # overspeed motoring (>17 rad/s): tau_safe=0, q_target=+2.0 -> tau_pd=200-90=110
        ]
    )
    q_target = np.array(
        [
            [0.8, 0.0],   # tau_pd = 80 - 25 = 55 <= 88.31 -> excess 0
            [1.5, 0.0],   # tau_pd = +225, dq = -15 -> braking -> excess 0
            [-2.0, 0.0],  # tau_pd = -140, dq = -12 -> motoring -> excess = 140 - 36.7941 = 103.2059
            [2.0, 0.0],   # tau_pd = +110, dq = +18 -> motoring, tau_safe = 0 -> excess = 110
        ]
    )
    env = _make_stub_env(q, dq, q_target, kp, kd)
    cfg = ManagerTermBaseCfg(
        func=actuator_bemf_excess_l2,
        params={
            "action_name": "joint_pos",
            "effort_margin": 0.90,
            "velocity_margin": 0.85,
            "effort_limits": {".*_knee_joint": 139.0, ".*_ankle_pitch_joint": 50.0},
            "velocity_limits": {".*_knee_joint": 20.0, ".*_ankle_pitch_joint": 37.0},
            "asset_cfg": SceneEntityCfg("robot", joint_ids=slice(None)),
        },
    )
    term = actuator_bemf_excess_l2(cfg, env)
    val = term(env)
    assert val.dtype == np.float32
    assert val[0] == 0.0
    assert val[1] == 0.0
    tau_safe_2 = 0.90 * 139.0 * (1.0 - 12.0 / (0.85 * 20.0))
    expected_2 = ((140.0 - tau_safe_2) / 139.0) ** 2
    expected_3 = (110.0 / 139.0) ** 2
    np.testing.assert_allclose(val[2], expected_2, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(val[3], expected_3, rtol=1e-5, atol=1e-6)


def test_joint_vel_limits_l2_hinge_behavior():
    q = np.zeros((3, 2))
    dq = np.array(
        [
            [17.0, -31.45],   # exactly at 0.85 * (20, 37) -> 0
            [-19.0, 0.0],     # knee: 19/20 - 0.85 = 0.10 -> 0.01
            [20.0, 37.0],     # both at 1.0 -> 0.15^2 + 0.15^2 = 0.045
        ]
    )
    env = _make_stub_env(q, dq, np.zeros_like(q), np.ones(2), np.ones(2))
    cfg = ManagerTermBaseCfg(
        func=joint_vel_limits_l2,
        params={
            "margin": 0.85,
            "velocity_limits": {".*_knee_joint": 20.0, ".*_ankle_pitch_joint": 37.0},
            "asset_cfg": SceneEntityCfg("robot", joint_ids=slice(None)),
        },
    )
    term = joint_vel_limits_l2(cfg, env)
    val = term(env)
    np.testing.assert_allclose(val, [0.0, 0.01, 0.045], rtol=1e-5, atol=1e-6)


def test_projected_gravity_on_selected_body_is_yaw_invariant():
    cy, sy = np.cos(np.pi / 4), np.sin(np.pi / 4)
    cp, sp = np.cos(np.pi / 8), np.sin(np.pi / 8)
    # Env 0: yaw 0 + pitch 45 deg; Env 1: yaw 90 + pitch 45 deg; Env 2: inverted 180 deg
    q_torso = np.array(
        [
            [cp, 0.0, sp, 0.0],
            [cy * cp, -sy * sp, cy * sp, sy * cp],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    body_quats = np.zeros((3, 2, 4), dtype=np.float64)
    body_quats[:, 0, 0] = 1.0  # pelvis identity
    body_quats[:, 1, :] = q_torso
    gravity = np.tile(np.array([[0.0, 0.0, -1.0]]), (3, 1))
    entity = SimpleNamespace(
        data=SimpleNamespace(
            body_link_quat_w=body_quats,
            gravity_vec_w=gravity,
            projected_gravity_b=gravity,
        )
    )
    env = SimpleNamespace(num_envs=3, scene={"robot": entity})
    asset_cfg = SceneEntityCfg("robot", body_names=["torso_link"], body_ids=[1])
    pg = projected_gravity(env, asset_cfg=asset_cfg)
    expected = np_quat_apply_inverse(q_torso, gravity)
    np.testing.assert_allclose(pg, expected, atol=1e-7)
    # Env 0 and Env 1 differ only in yaw -> identical body-frame projected gravity
    np.testing.assert_allclose(pg[0], pg[1], atol=1e-7)
    # Env 2 inverted -> gravity points along +z in torso frame
    np.testing.assert_allclose(pg[2], [0.0, 0.0, 1.0], atol=1e-7)


@pytest.mark.parametrize(
    "task_name,is_unidr,has_bemf,has_dr",
    [
        ("g1_flip_tracking/isaacsim_mimic_torso_x2", False, False, False),
        ("g1_flip_tracking/unidr_single_gpu_mimic_torso_x2", True, False, False),
        ("g1_flip_tracking/isaacsim_mimic_torso_bemf_x2", False, True, False),
        ("g1_flip_tracking/unidr_single_gpu_mimic_torso_bemf_x2", True, True, False),
        ("g1_flip_tracking/isaacsim_mimic_torso_bemf_dr_x2", False, True, True),
        ("g1_flip_tracking/unidr_single_gpu_mimic_torso_bemf_dr_x2", True, True, True),
    ],
)
def test_hydra_configs_compose_and_validate_sources(task_name, is_unidr, has_bemf, has_dr):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONF_DIR)):
        cfg = compose("config", overrides=[f"task={task_name}"])
        assert cfg.training.task_name == "G1FlipTracking"
        assert int(cfg.algo.max_iterations) == 10000
        assert int(cfg.algo.save_interval) == 500
        assert int(cfg.algo.num_envs) == (1024 if is_unidr else 4096)

        terms = cfg.env.observations.actor.terms
        assert terms.root_ang_vel_history.params.sensor_name == "torso_gyro"
        assert terms.ref_root_ori_future_b.params.body_name == "torso_link"
        assert terms.ref_root_pos_future_local.params.body_name == "torso_link"
        assert list(terms.projected_gravity_history.params.asset_cfg.body_names) == ["torso_link"]

        rewards = OmegaConf.to_container(cfg.reward, resolve=True)
        assert ("actuator_bemf_excess_l2" in rewards) is has_bemf
        assert ("joint_vel_limits_l2" in rewards) is has_bemf
        if has_bemf:
            assert rewards["actuator_bemf_excess_l2"]["weight"] == -1.5
            assert rewards["joint_vel_limits_l2"]["weight"] == -2.0

        events = OmegaConf.to_container(cfg.env.events, resolve=True)
        assert "base_com" not in events
        if has_dr:
            assert set(events) == {"push_robot", "base_mass", "foot_friction", "pd_gains"}
            assert len(cfg.env.scene.entities.robot.geom_names) == 22
            assert list(events["base_mass"]["params"]["mass_distribution_params"]) == [-1.0, 3.5]
            assert list(events["base_mass"]["params"]["asset_cfg"]["body_names"]) == ["torso_link"]
            assert events["foot_friction"]["params"]["num_buckets"] == 9001
            assert list(events["pd_gains"]["params"]["kp_range"]) == [0.9, 1.1]
            assert list(cfg.env.commands.motion.params.joint_default_position_range) == [-0.01, 0.01]
            assert bool(cfg.env.observations.actor.enable_corruption) is True
        else:
            assert set(events) == {"push_robot"}
            assert bool(cfg.env.observations.actor.enable_corruption) is False

        if is_unidr:
            sources, snapshots = build_sources(cfg, REPO_ROOT)
            assert [s["source"] for s in snapshots] == ["isaacsim", "isaacgym", "genesis", "motrix"]
            assert len(sources) == 4


@pytest.mark.parametrize(
    "task_name",
    [
        "g1_flip_tracking/unidr_mimic_torso_x2",
        "g1_flip_tracking/unidr_mimic_torso_bemf_x2",
        "g1_flip_tracking/unidr_mimic_torso_bemf_dr_x2",
    ],
)
def test_mujoco_smoke_export_and_deploy_parity_torso_imu(tmp_path: Path, task_name: str):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONF_DIR)):
        cfg = compose("config", overrides=[f"task={task_name}"])

    # Build nominal MuJoCo env (events disabled, noise disabled) to verify runtime, export, and deploy parity.
    nominal = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.update(nominal, "env.events", {}, force_add=True, merge=False)
    OmegaConf.update(nominal, "env.observations.actor.enable_corruption", False, force_add=True)
    override = BackendAdapter(nominal, root_dir=REPO_ROOT, algo_name="ppo").build_task_env_cfg_override()
    override["scene"]["model_file"] = str(REPO_ROOT / str(cfg.env.scene.model_file))
    override["commands"]["motion"]["params"]["motion_file"] = str(
        REPO_ROOT / "src/unilab/assets" / str(cfg.env.commands.motion.params.motion_file)
    )
    override["commands"]["motion"]["params"]["joint_position_range"] = [0.0, 0.0]
    override["commands"]["motion"]["params"]["joint_default_position_range"] = [0.0, 0.0]
    override["seed"] = 1

    # Also test full training env (with DR + BEMF + noise active!) steps cleanly on MuJoCo.
    train_override = BackendAdapter(cfg, root_dir=REPO_ROOT, algo_name="ppo").build_task_env_cfg_override()
    train_override["scene"]["model_file"] = override["scene"]["model_file"]
    train_override["commands"]["motion"]["params"]["motion_file"] = override["commands"]["motion"]["params"]["motion_file"]
    train_override["seed"] = 7
    with closing(registry_env_factory("G1FlipTracking", "mujoco")(4, train_override)) as train_env:
        obs_t, _ = train_env.reset(seed=7)
        assert obs_t["obs"].shape == (4, 839)
        assert np.isfinite(obs_t["obs"]).all()
        for _ in range(3):
            st = train_env.step(np.zeros((4, 29), dtype=np.float32))
            assert np.isfinite(st.obs["obs"]).all()
            assert np.isfinite(st.reward).all()

    # Create a synthetic checkpoint and export through the real motion_export pipeline.
    train_cfg = normalize_ppo_train_cfg(algo_config_dict(cfg))
    actor_opts = dict(train_cfg["actor"])
    actor_opts.pop("class_name", None)
    obs_td = TensorDict({"actor": torch.zeros(1, 839)}, batch_size=[1])
    actor = MLPModel(obs_td, train_cfg["obs_groups"], "actor", 29, **actor_opts)
    if hasattr(actor, "obs_normalizer"):
        actor.obs_normalizer.count.fill_(128)
    ckpt_dir = tmp_path / "run"
    ckpt_dir.mkdir()
    ckpt_path = ckpt_dir / "model_1.pt"
    torch.save({"iter": 1, "actor_state_dict": actor.state_dict()}, ckpt_path)
    (ckpt_dir / "run_config.json").write_text(
        json.dumps(
            {
                "config": OmegaConf.to_container(cfg, resolve=True),
                "contract_snapshot": extract_contract_snapshot(cfg),
            }
        )
    )

    bundle_dir = tmp_path / "bundle"
    manifest = export_motion_policy(ckpt_path, bundle_dir, root=REPO_ROOT, steps=4)
    assert manifest["imu_frame"] == "torso"
    assert manifest["verification"]["max_abs_error"] < 1e-5

    bundle = load_bundle(bundle_dir, verify_hashes=True)
    assert bundle.imu_frame == "torso"
    assert bundle.obs_dim == 839
    builder = ObservationBuilder(bundle)

    # Verify fail-closed if torso_gyro is omitted for a torso-IMU bundle.
    with pytest.raises(ValueError, match="torso_gyro"):
        builder.build(
            RobotState(
                pelvis_quat=np.array([1.0, 0.0, 0.0, 0.0]),
                gyro=np.zeros(3),
                joint_pos=bundle.default_joint_pos.copy(),
                joint_vel=np.zeros(29),
            ),
            0,
            np.zeros(29),
        )

    # Verify numerical parity (< 1e-5) between MuJoCo env and standalone deploy ObservationBuilder!
    with closing(registry_env_factory("G1FlipTracking", "mujoco")(1, override)) as env:
        obs, _ = env.reset(seed=1)
        builder.reset()
        robot = env.scene["robot"]
        torso_idx = list(robot.body_names).index("torso_link")
        torso_gyro_view = env.scene.bind_sensor_data(("torso_gyro",))
        motion_cmd = env.command_manager.get_term("motion")
        last_action = np.zeros(29, dtype=np.float32)

        for step in range(12):
            frame = int(motion_cmd.time_steps[0])
            state = RobotState(
                pelvis_quat=robot.data.root_link_quat_w[0].copy(),
                gyro=np.zeros(3),  # intentionally zeroed to prove pelvis gyro is unused!
                joint_pos=robot.data.joint_pos[0].copy(),
                joint_vel=robot.data.joint_vel[0].copy(),
                torso_quat_override=robot.data.body_link_quat_w[0, torso_idx].copy(),
                torso_gyro=torso_gyro_view.read()[0].copy(),
            )
            deploy_obs = builder.build(state, frame, last_action)
            env_obs = obs["obs"][0]
            max_diff = float(np.max(np.abs(deploy_obs - env_obs)))
            assert max_diff < 1e-5, f"step {step} parity mismatch: max_diff={max_diff}"

            action = np.full((1, 29), 0.05 * np.sin(step + 1), dtype=np.float32)
            last_action = action[0].copy()
            obs = env.step(action).obs
