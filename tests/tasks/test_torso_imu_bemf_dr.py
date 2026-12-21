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
from unilab.envs.mdp.rewards import (
    actuator_bemf_excess_l2,
    actuator_torque_envelope_l2,
    joint_vel_limits_l2,
)
from unilab.managers.manager_base import ManagerTermBaseCfg
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.training.motion_export import export_motion_policy
from unilab.training.run import algo_config_dict
from unilab.training.synchronous import PACE_G1_XML_SHA256, build_manifest, build_sources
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


def test_actuator_torque_envelope_l2_plateau_rolloff_cutoff_and_braking():
    kp = np.array([100.0, 30.0])
    kd = np.array([5.0, 2.0])
    q = np.zeros((5, 2))
    dq = np.array(
        [
            [6.0, 10.0],    # Env 0: inside flat plateaus (knee <= 7.0 -> 132 Nm; ankle <= 10.5 -> 54 Nm) -> 0
            [-15.0, -18.0], # Env 1: strong braking (tau_pd > 0 while dq < 0) -> 0 when braking_effort_scale=None
            [12.0, 0.0],    # Env 2: knee motoring rolloff (p=1.0): x=(12-7)/(19.5-7)=0.4 -> tau_env=132*0.6=79.2
            [0.0, 17.5],    # Env 3: ankle motoring rolloff (p=1.5): x=(17.5-10.5)/(24.5-10.5)=0.5 -> tau_env=54*(1-0.5^1.5)
            [20.0, 25.0],   # Env 4: above cutoff (>= 19.5 knee, >= 24.5 ankle) -> tau_env = 0
        ]
    )
    q_target = np.array(
        [
            [1.60, 2.40],   # knee: 160-30=130 <= 132; ankle: 72-20=52 <= 54 -> both 0!
            [2.00, 3.00],   # braking: tau_pd = (+275, +126) opposite dq -> 0 without braking scale
            [2.00, 0.0],    # knee: tau_pd = 200 - 60 = 140 > 79.2 -> excess = 60.8
            [0.0, 3.50],    # ankle: tau_pd = 105 - 35 = 70 > tau_env
            [2.00, 3.00],   # knee: 200 - 100 = 100; ankle: 90 - 50 = 40
        ]
    )
    base_params = {
        "action_name": "joint_pos",
        "effort_limits": {".*_knee_joint": 139.0, ".*_ankle_pitch_joint": 50.0},
        "peak_effort_limits": {".*_knee_joint": 132.0, ".*_ankle_pitch_joint": 54.0},
        "corner_velocity_limits": {".*_knee_joint": 7.0, ".*_ankle_pitch_joint": 10.5},
        "cutoff_velocity_limits": {".*_knee_joint": 19.5, ".*_ankle_pitch_joint": 24.5},
        "rolloff_power": {".*_knee_joint": 1.0, ".*_ankle_pitch_joint": 1.5},
        "braking_effort_scale": None,
        "asset_cfg": SceneEntityCfg("robot", joint_ids=slice(None)),
    }
    env = _make_stub_env(q, dq, q_target, kp, kd)
    term = actuator_torque_envelope_l2(
        ManagerTermBaseCfg(func=actuator_torque_envelope_l2, params=base_params),
        env,
    )
    val = term(env)
    assert val.dtype == np.float32
    assert val[0] == 0.0
    assert val[1] == 0.0
    tau_env_knee = 132.0 * (1.0 - (12.0 - 7.0) / (19.5 - 7.0))
    tau_env_ank = 54.0 * (1.0 - ((17.5 - 10.5) / (24.5 - 10.5)) ** 1.5)
    np.testing.assert_allclose(val[2], ((140.0 - tau_env_knee) / 139.0) ** 2, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(val[3], ((70.0 - tau_env_ank) / 50.0) ** 2, rtol=1e-5, atol=1e-6)
    expected_4 = (100.0 / 139.0) ** 2 + (40.0 / 50.0) ** 2
    np.testing.assert_allclose(val[4], expected_4, rtol=1e-5, atol=1e-6)

    # Enabling braking_effort_scale=1.5 penalizes Env 1 braking torque above 1.5 * effort_limits.
    brk_params = dict(base_params, braking_effort_scale=1.5)
    brk_term = actuator_torque_envelope_l2(
        ManagerTermBaseCfg(func=actuator_torque_envelope_l2, params=brk_params),
        env,
    )
    brk_val = brk_term(env)
    expected_brk_1 = ((275.0 - 1.5 * 139.0) / 139.0) ** 2 + ((126.0 - 1.5 * 50.0) / 50.0) ** 2
    np.testing.assert_allclose(brk_val[1], expected_brk_1, rtol=1e-5, atol=1e-6)


def test_actuator_torque_envelope_l2_validation():
    q = np.zeros((1, 2))
    env = _make_stub_env(q, q, q, np.ones(2), np.ones(2))
    bad_cutoff = {
        "effort_limits": {".*_knee_joint": 139.0, ".*_ankle_pitch_joint": 50.0},
        "corner_velocity_limits": {".*_knee_joint": 15.0, ".*_ankle_pitch_joint": 10.5},
        "cutoff_velocity_limits": {".*_knee_joint": 15.0, ".*_ankle_pitch_joint": 24.5},
        "asset_cfg": SceneEntityCfg("robot", joint_ids=slice(None)),
    }
    with pytest.raises(ValueError, match="cutoff_velocity_limits"):
        actuator_torque_envelope_l2(
            ManagerTermBaseCfg(func=actuator_torque_envelope_l2, params=bad_cutoff),
            env,
        )

    bad_power = {
        "effort_limits": {".*_knee_joint": 139.0, ".*_ankle_pitch_joint": 50.0},
        "cutoff_velocity_limits": {".*_knee_joint": 19.5, ".*_ankle_pitch_joint": 24.5},
        "rolloff_power": 0.0,
        "asset_cfg": SceneEntityCfg("robot", joint_ids=slice(None)),
    }
    with pytest.raises(ValueError, match="rolloff_power"):
        actuator_torque_envelope_l2(
            ManagerTermBaseCfg(func=actuator_torque_envelope_l2, params=bad_power),
            env,
        )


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
    "task_name,is_unidr,has_nltau",
    [
        ("g1_flip_tracking/isaacsim_mimic_torso_v2_pad2s4s_adp_x2", False, False),
        ("g1_flip_tracking/unidr_single_gpu_mimic_torso_v2_pad2s4s_adp_x2", True, False),
        ("g1_flip_tracking/unidr_four_gpu_mimic_torso_v2_pad2s4s_adp_x2", True, False),
        ("g1_flip_tracking/isaacsim_mimic_torso_v2_pad2s4s_adp_nltau_x2", False, True),
        ("g1_flip_tracking/unidr_single_gpu_mimic_torso_v2_pad2s4s_adp_nltau_x2", True, True),
        ("g1_flip_tracking/unidr_four_gpu_mimic_torso_v2_pad2s4s_adp_nltau_x2", True, True),
    ],
)
def test_pad2s4s_adp_and_nltau_configs_compose(task_name, is_unidr, has_nltau):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONF_DIR)):
        cfg = compose("config", overrides=[f"task={task_name}"])
        assert cfg.training.task_name == "G1FlipTracking"
        assert int(cfg.algo.max_iterations) == 10000
        assert int(cfg.algo.save_interval) == 500
        assert int(cfg.algo.num_envs) == (1024 if is_unidr else 4096)

        motion_params = cfg.env.commands.motion.params
        assert motion_params.sampling_mode == "adaptive"
        assert bool(motion_params.truncate_on_clip_end) is True
        assert str(motion_params.motion_file).endswith("flip_360_001__A304_nocollide_pad2s4s.npz")

        rewards = OmegaConf.to_container(cfg.reward, resolve=True)
        assert rewards["action_rate_l2"]["weight"] == -0.02
        assert rewards["action_acc_l2"]["weight"] == -0.002
        assert "actuator_bemf_excess_l2" not in rewards
        assert ("actuator_torque_envelope_l2" in rewards) is has_nltau
        assert ("joint_vel_limits_l2" in rewards) is has_nltau
        if has_nltau:
            assert rewards["actuator_torque_envelope_l2"]["weight"] == -0.8
            assert rewards["joint_vel_limits_l2"]["weight"] == -0.5
            assert rewards["joint_vel_limits_l2"]["params"]["margin"] == 0.90

        if is_unidr:
            sources, snapshots = build_sources(cfg, REPO_ROOT)
            assert [s["source"] for s in snapshots] == ["isaacsim", "isaacgym", "genesis", "motrix"]
            assert len(sources) == 4
            ig_snap = next(s for s in snapshots if s["source"] == "isaacgym")
            assert ig_snap["env"]["isaacgym_use_gpu_physx"] is True
            assert ig_snap["env"]["isaacgym_use_gpu_pipeline"] is False


@pytest.mark.parametrize(
    "task_name,is_unidr",
    [
        ("g1_flip_tracking/isaacsim_mimic_torso_v2_pad2s4s_adp_nltau_soft_x2", False),
        ("g1_flip_tracking/unidr_single_gpu_mimic_torso_v2_pad2s4s_adp_nltau_soft_x2", True),
        ("g1_flip_tracking/unidr_four_gpu_mimic_torso_v2_pad2s4s_adp_nltau_soft_x2", True),
    ],
)
def test_pad2s4s_adp_nltau_soft_configs_compose(task_name, is_unidr):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONF_DIR)):
        cfg = compose("config", overrides=[f"task={task_name}"])
        assert cfg.training.task_name == "G1FlipTracking"
        assert int(cfg.algo.max_iterations) == 10000
        assert int(cfg.algo.save_interval) == 500
        assert int(cfg.algo.num_envs) == (1024 if is_unidr else 4096)

        motion_params = cfg.env.commands.motion.params
        assert motion_params.sampling_mode == "adaptive"
        assert bool(motion_params.truncate_on_clip_end) is True
        assert str(motion_params.motion_file).endswith("flip_360_001__A304_nocollide_pad2s4s.npz")

        rewards = OmegaConf.to_container(cfg.reward, resolve=True)
        assert rewards["action_rate_l2"]["weight"] == -0.02
        assert rewards["action_acc_l2"]["weight"] == -0.002
        assert "actuator_bemf_excess_l2" not in rewards
        assert "actuator_torque_envelope_l2" in rewards
        assert "joint_vel_limits_l2" in rewards

        env_rew = rewards["actuator_torque_envelope_l2"]
        vel_rew = rewards["joint_vel_limits_l2"]
        assert env_rew["weight"] == -0.05
        assert vel_rew["weight"] == -0.05
        assert vel_rew["params"]["margin"] == 1.0
        assert env_rew["params"]["rolloff_power"] == 2.0
        assert env_rew["params"]["braking_effort_scale"] is None

        ep = env_rew["params"]
        assert ep["peak_effort_limits"] == ep["effort_limits"]
        assert ep["effort_limits"][".*_ankle_(pitch|roll)_joint"] == 50.0
        assert ep["effort_limits"][".*_(hip_roll|knee)_joint"] == 139.0
        assert ep["effort_limits"][".*_(hip_pitch|hip_yaw)_joint"] == 88.0
        assert ep["cutoff_velocity_limits"][".*_ankle_(pitch|roll)_joint"] == 37.0
        assert ep["cutoff_velocity_limits"][".*_(hip_roll|knee)_joint"] == 20.0
        assert ep["cutoff_velocity_limits"][".*_(hip_pitch|hip_yaw)_joint"] == 32.0
        assert ep["corner_velocity_limits"][".*_ankle_(pitch|roll)_joint"] == 29.6
        assert ep["corner_velocity_limits"][".*_(hip_roll|knee)_joint"] == 16.0
        assert ep["corner_velocity_limits"][".*_(hip_pitch|hip_yaw)_joint"] == 25.6

        if is_unidr:
            sources, snapshots = build_sources(cfg, REPO_ROOT)
            assert [s["source"] for s in snapshots] == ["isaacsim", "isaacgym", "genesis", "motrix"]
            assert len(sources) == 4
            ig_snap = next(s for s in snapshots if s["source"] == "isaacgym")
            assert ig_snap["env"]["isaacgym_use_gpu_physx"] is True
            assert ig_snap["env"]["isaacgym_use_gpu_pipeline"] is False


@pytest.mark.parametrize(
    "task_name",
    [
        "g1_flip_tracking/unidr_single_gpu_mimic_torso_v2_pad2s4s_adp_x2",
        "g1_flip_tracking/unidr_single_gpu_mimic_torso_v2_pad2s4s_adp_nltau_x2",
        "g1_flip_tracking/unidr_single_gpu_mimic_torso_v2_pad2s4s_adp_nltau_soft_x2",
    ],
)
def test_build_manifest_accepts_pad2s4s_adp_and_nltau(monkeypatch, task_name):
    monkeypatch.setattr("unilab.training.synchronous.importlib.metadata.version", lambda _: "test")
    with initialize_config_dir(version_base="1.3", config_dir=str(CONF_DIR)):
        cfg = compose("config", overrides=[f"task={task_name}"])
        _, snapshots = build_sources(cfg, REPO_ROOT)
        manifest = build_manifest(cfg, REPO_ROOT, snapshots)
    motion_key = "src/unilab/assets/motions/g1/flip_360_001__A304_nocollide_pad2s4s.npz"
    assert (
        manifest["assets"][motion_key]
        == "d27079a91d59004dddac9e1d5fd863450ab21abbc259e6f1e238d614d44fb0f7"
    )


@pytest.mark.parametrize(
    "task_name,is_unidr,has_nltau_soft",
    [
        ("g1_flip_tracking/isaacsim_mimic_torso_v2_pad2s4s_adp_pace_x2", False, False),
        ("g1_flip_tracking/unidr_single_gpu_mimic_torso_v2_pad2s4s_adp_pace_x2", True, False),
        ("g1_flip_tracking/unidr_four_gpu_mimic_torso_v2_pad2s4s_adp_pace_x2", True, False),
        ("g1_flip_tracking/isaacsim_mimic_torso_v2_pad2s4s_adp_nltau_soft_pace_x2", False, True),
        (
            "g1_flip_tracking/unidr_single_gpu_mimic_torso_v2_pad2s4s_adp_nltau_soft_pace_x2",
            True,
            True,
        ),
        (
            "g1_flip_tracking/unidr_four_gpu_mimic_torso_v2_pad2s4s_adp_nltau_soft_pace_x2",
            True,
            True,
        ),
    ],
)
def test_pace_calibrate_configs_compose_and_build_manifest(
    monkeypatch, task_name, is_unidr, has_nltau_soft
):
    monkeypatch.setattr("unilab.training.synchronous.importlib.metadata.version", lambda _: "test")
    with initialize_config_dir(version_base="1.3", config_dir=str(CONF_DIR)):
        cfg = compose("config", overrides=[f"task={task_name}"])
        assert cfg.training.task_name == "G1FlipTracking"
        assert int(cfg.algo.max_iterations) == 10000
        assert int(cfg.algo.save_interval) == 500
        assert int(cfg.algo.num_envs) == (1024 if is_unidr else 4096)
        assert str(cfg.env.scene.model_file) == "src/unilab/assets/robots/g1/scene_flat_pace.xml"

        motion_params = cfg.env.commands.motion.params
        assert motion_params.sampling_mode == "adaptive"
        assert bool(motion_params.truncate_on_clip_end) is True
        assert str(motion_params.motion_file).endswith("flip_360_001__A304_nocollide_pad2s4s.npz")

        rewards = OmegaConf.to_container(cfg.reward, resolve=True)
        assert ("actuator_torque_envelope_l2" in rewards) is has_nltau_soft
        assert ("joint_vel_limits_l2" in rewards) is has_nltau_soft
        if has_nltau_soft:
            ep = rewards["actuator_torque_envelope_l2"]["params"]
            assert rewards["actuator_torque_envelope_l2"]["weight"] == -0.05
            assert rewards["joint_vel_limits_l2"]["weight"] == -0.05
            assert rewards["joint_vel_limits_l2"]["params"]["margin"] == 1.0
            assert ep["rolloff_power"] == 2.0
            assert ep["corner_velocity_limits"][".*_ankle_(pitch|roll)_joint"] == 29.6

        if is_unidr:
            sources, snapshots = build_sources(cfg, REPO_ROOT)
            assert [s["source"] for s in snapshots] == ["isaacsim", "isaacgym", "genesis", "motrix"]
            assert len(sources) == 4
            ig_snap = next(s for s in snapshots if s["source"] == "isaacgym")
            assert ig_snap["env"]["isaacgym_use_gpu_physx"] is True
            assert ig_snap["env"]["isaacgym_use_gpu_pipeline"] is False
            manifest = build_manifest(cfg, REPO_ROOT, snapshots)
            assert manifest["assets"]["src/unilab/assets/robots/g1/g1_pace.xml"] == PACE_G1_XML_SHA256
            assert "src/unilab/assets/robots/g1/scene_flat_pace.xml" in manifest["assets"]


def test_pace_xml_matches_identified_yaml_and_preserves_pd_gains():
    import hashlib
    import mujoco
    import yaml

    from unisim.backend.isaacsim.worker import _WorkerContext
    from unisim.backend.subprocess_ipc.sensors import scan_scene_metadata

    g1_dir = REPO_ROOT / "src/unilab/assets/robots/g1"
    pace = yaml.safe_load((g1_dir / "g1_29dof_pace_identified_params.yaml").read_text(encoding="utf-8"))
    arrays = pace["symmetric_for_rl"]["arrays"]
    joint_order = list(pace["joint_order"])

    pace_xml_sha = hashlib.sha256((g1_dir / "g1_pace.xml").read_bytes()).hexdigest()
    assert pace_xml_sha == PACE_G1_XML_SHA256

    meta_orig = scan_scene_metadata(str(g1_dir / "scene_flat.xml"))
    meta_pace = scan_scene_metadata(str(g1_dir / "scene_flat_pace.xml"))
    assert list(meta_pace.joint_names) == joint_order
    np.testing.assert_allclose(meta_pace.joint_armature, arrays["armature"], atol=1e-6)
    np.testing.assert_allclose(meta_pace.joint_damping, arrays["viscous_damping"], atol=1e-6)
    np.testing.assert_allclose(meta_orig.joint_damping, np.zeros(29), atol=1e-12)
    np.testing.assert_allclose(meta_pace.joint_frictionloss, meta_orig.joint_frictionloss, atol=1e-12)

    # PD actuator gains/forcerange must remain identical to g1.xml (no damping leakage into nominal_kd).
    assert len(meta_pace.actuators) == len(meta_orig.actuators) == 29
    for a_p, a_o in zip(meta_pace.actuators, meta_orig.actuators, strict=True):
        assert a_p.joint_name == a_o.joint_name
        assert a_p.kp == pytest.approx(a_o.kp)
        assert a_p.kv == pytest.approx(a_o.kv)
        assert a_p.forcerange == a_o.forcerange

    # Verify MuJoCo loads the exact same armature and passive damping on all 29 actuated DoFs.
    mj_model = mujoco.MjModel.from_xml_path(str(g1_dir / "scene_flat_pace.xml"))
    np.testing.assert_allclose(mj_model.dof_armature[6:], arrays["armature"], atol=1e-6)
    np.testing.assert_allclose(mj_model.dof_damping[6:], arrays["viscous_damping"], atol=1e-6)

    # Verify IsaacSimWorker._actuator_dicts maps passive damping -> viscous_friction cleanly without touching kv.
    payload = {
        "dof_stiffness": [a.kp for a in meta_pace.actuators],
        "dof_damping": [a.kv for a in meta_pace.actuators],
        "dof_effort": [a.forcerange[1] for a in meta_pace.actuators],
        "dof_armature": list(meta_pace.joint_armature),
        "dof_passive_damping": list(meta_pace.joint_damping),
        "dof_friction": list(meta_pace.joint_frictionloss),
    }
    gains = _WorkerContext._actuator_dicts(payload, joint_order)
    assert gains["damping"]["left_ankle_pitch_joint"] == pytest.approx(1.814)
    assert gains["viscous_friction"]["left_ankle_pitch_joint"] == pytest.approx(2.145487)
    # Backwards compatibility when older payloads omit dof_passive_damping.
    payload_legacy = {k: v for k, v in payload.items() if k != "dof_passive_damping"}
    gains_legacy = _WorkerContext._actuator_dicts(payload_legacy, joint_order)
    assert all(v == 0.0 for v in gains_legacy["viscous_friction"].values())


@pytest.mark.parametrize(
    "task_name",
    [
        "g1_flip_tracking/unidr_mimic_torso_x2",
        "g1_flip_tracking/unidr_mimic_torso_bemf_x2",
        "g1_flip_tracking/unidr_mimic_torso_bemf_dr_x2",
        "g1_flip_tracking/unidr_mimic_torso_v2_pad2s4s_adp_nltau_x2",
        "g1_flip_tracking/unidr_mimic_torso_v2_pad2s4s_adp_nltau_soft_x2",
        "g1_flip_tracking/unidr_mimic_torso_v2_pad2s4s_adp_pace_x2",
        "g1_flip_tracking/unidr_mimic_torso_v2_pad2s4s_adp_nltau_soft_pace_x2",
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
