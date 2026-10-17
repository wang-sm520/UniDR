"""Native dance state and provenance guards, without constructing a simulator."""

import copy
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unilab.base.config_adapter import BackendAdapter
from unilab.visualization.motion_holdout import nominal_override
from unilab.visualization.motion_native import NativeMotionReader, source_override
from unilab.visualization.unidr_holdout import SOURCE_ORDER, HoldoutPlan

ROOT = Path(__file__).parents[2]
JOINTS = [f"joint_{i}" for i in range(29)]


@pytest.fixture
def robot():
    quaternion = np.array([2**-0.5, 0.0, 0.0, 2**-0.5])  # 90 degrees about world Z.
    data = SimpleNamespace(
        root_link_pos_w=np.array([[1.0, 2.0, 0.8]]),
        root_link_quat_w=quaternion[None].copy(),
        root_link_lin_vel_w=np.array([[4.0, 5.0, 6.0]]),
        root_link_ang_vel_w=np.array([[1.0, 2.0, 3.0]]),
        joint_pos=(np.arange(29, dtype=float)[::-1] + 0.1)[None],
        joint_vel=(np.arange(29, dtype=float)[::-1] + 30.0)[None],
        body_link_pos_w=np.arange(9, dtype=float).reshape(1, 3, 3),
        body_link_quat_w=np.tile(quaternion, (1, 3, 1)),
        body_link_lin_vel_w=np.arange(9, dtype=float).reshape(1, 3, 3) + 10,
        body_link_ang_vel_w=np.arange(9, dtype=float).reshape(1, 3, 3) + 20,
    )
    return SimpleNamespace(
        joint_names=list(reversed(JOINTS)),
        body_names=["pelvis", "ankle", "wrist"],
        data=data,
    )


def test_native_state_reorders_joints_and_converts_world_angular_velocity(robot):
    reader = NativeMotionReader(robot, JOINTS)
    result = reader.read(0.02)
    assert result.shape == (1, 72)
    assert result[0, 0] == 0.02
    np.testing.assert_array_equal(result[0, 1:4], [1.0, 2.0, 0.8])
    np.testing.assert_array_equal(result[0, 4:8], robot.data.root_link_quat_w[0])
    np.testing.assert_allclose(result[0, 8:37], np.arange(29) + 0.1)
    np.testing.assert_array_equal(result[0, 37:40], [4.0, 5.0, 6.0])
    # Only root angular velocity becomes body-local; linear velocity stays world-frame.
    np.testing.assert_allclose(result[0, 40:43], [2.0, -1.0, 3.0], atol=1e-12)
    np.testing.assert_array_equal(result[0, 43:72], np.arange(29) + 30.0)


def test_native_raw_link_states_preserve_backend_order_and_do_not_alias_live_data(robot):
    reader = NativeMotionReader(robot, JOINTS)
    reader.read(0.0)
    first = reader.samples[0]
    saved = {name: value.copy() for name, value in first.items()}
    for name, value in first.items():
        np.testing.assert_array_equal(value, getattr(robot.data, name)[0])
        assert not np.shares_memory(value, getattr(robot.data, name))
    assert reader.joint_names == tuple(reversed(JOINTS))
    assert reader.body_names == ("pelvis", "ankle", "wrist")
    robot.data.joint_pos += 100
    robot.data.body_link_pos_w += 200
    second = reader.read(0.02)
    np.testing.assert_allclose(second[0, 8:37], np.arange(29) + 100.1)
    for name, value in saved.items():
        np.testing.assert_array_equal(first[name], value)
    assert len(reader.samples) == 2


@pytest.mark.parametrize("seconds", [-0.01, float("nan"), float("inf")])
def test_native_time_must_be_finite_and_nonnegative(robot, seconds):
    reader = NativeMotionReader(robot, JOINTS)
    with pytest.raises(ValueError, match="time"):
        reader.read(seconds)
    assert not reader.samples


@pytest.mark.parametrize(
    "field",
    [
        "root_link_pos_w",
        "root_link_quat_w",
        "root_link_lin_vel_w",
        "root_link_ang_vel_w",
        "joint_pos",
        "joint_vel",
        "body_link_pos_w",
        "body_link_quat_w",
        "body_link_lin_vel_w",
        "body_link_ang_vel_w",
    ],
)
@pytest.mark.parametrize("damage", ["nonfinite", "shape"])
def test_native_invalid_dimensions_or_nonfinite_data_fail_before_recording(robot, field, damage):
    reader = NativeMotionReader(robot, JOINTS)
    value = getattr(robot.data, field).copy()
    if damage == "nonfinite":
        value.flat[-1] = np.nan
    else:
        value = np.repeat(value, 2, axis=0)  # One environment is mandatory.
    setattr(robot.data, field, value)
    with pytest.raises(ValueError, match=f"Invalid native {field}"):
        reader.read(0.02)
    assert not reader.samples


@pytest.mark.parametrize("field", ["root_link_quat_w", "body_link_quat_w"])
def test_native_nonunit_quaternions_are_rejected(robot, field):
    reader = NativeMotionReader(robot, JOINTS)
    getattr(robot.data, field)[...] *= 2
    with pytest.raises(ValueError, match="unit wxyz"):
        reader.read(0.02)
    assert not reader.samples


@pytest.mark.parametrize(
    "damage", ["missing_joint", "duplicate_joint", "unknown_joint", "duplicate_body"]
)
def test_native_names_must_match_unique_declared_joints(robot, damage):
    if damage == "missing_joint":
        robot.joint_names.pop()
    elif damage == "duplicate_joint":
        robot.joint_names[-1] = robot.joint_names[0]
    elif damage == "unknown_joint":
        robot.joint_names[-1] = "other_joint"
    else:
        robot.body_names.append("pelvis")
    with pytest.raises(ValueError, match="uniquely cover"):
        NativeMotionReader(robot, JOINTS)


def _digest(manifest):
    behavior = {key: manifest[key] for key in ("sources", "algorithm", "assets")}
    return sha256(json.dumps(behavior, sort_keys=True, default=str).encode()).hexdigest()


@pytest.fixture
def artifact(tmp_path):
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", ["task=g1_motion_tracking_deploy/unidr_single_gpu"])
        sources = []
        for backend in SOURCE_ORDER:
            owner = compose("config", [f"task=g1_motion_tracking_deploy/unidr_{backend}"])
            env = BackendAdapter(
                owner, root_dir=ROOT, algo_name="ppo"
            ).build_task_env_cfg_override()
            sources.append(dict(source=backend, env=env))
    manifest = dict(sources=sources, algorithm={"synthetic": True}, assets={"robot": "hash"})
    manifest["digest"] = _digest(manifest)
    path = tmp_path / "sources_manifest.json"
    path.write_text(json.dumps(manifest))
    plan = HoldoutPlan(
        tmp_path / "model_9999.pt", "unused", cfg, None, {"manifest_digest": manifest["digest"]}
    )
    return plan, manifest, path


@pytest.mark.parametrize("backend", SOURCE_ORDER)
def test_source_physics_and_contract_are_preserved_under_explicit_nominal_overrides(
    artifact, backend
):
    plan, manifest, path = artifact
    original_config = OmegaConf.to_container(plan.config, resolve=True)
    original_file = path.read_bytes()
    expected = copy.deepcopy(
        next(source["env"] for source in manifest["sources"] if source["source"] == backend)
    )
    original = copy.deepcopy(expected)
    override = nominal_override(plan, ROOT, backend)
    expected["events"] = {}
    expected["seed"] = 1
    expected["scene"]["model_file"] = str(ROOT / plan.config.env.scene.model_file)
    command = expected["commands"]["motion"]
    command["_target_"] = "unilab.visualization.failure_tail.HoldLastMotionCfg"
    command["params"].update(
        sampling_mode="start",
        pose_range={},
        velocity_range={},
        joint_position_range=[0.0, 0.0],
        joint_default_position_range=[0.0, 0.0],
        motion_file=str(
            ROOT / "src/unilab/assets" / plan.config.env.commands.motion.params.motion_file
        ),
    )
    assert override == expected  # Includes source-specific solver, contacts, actions and rewards.
    assert OmegaConf.to_container(plan.config, resolve=True) == original_config
    assert path.read_bytes() == original_file
    detached = source_override(plan, backend)
    detached["scene"]["entities"]["robot"]["joint_names"].clear()
    assert source_override(plan, backend) == original


@pytest.mark.parametrize("damage", ["env", "algorithm", "assets", "digest", "resigned_env"])
def test_source_manifest_change_is_rejected_even_after_resigning_file(artifact, damage):
    plan, manifest, path = artifact
    if damage in {"env", "resigned_env"}:
        manifest["sources"][0]["env"]["sim_dt"] *= 2
    elif damage == "digest":
        manifest["digest"] = "bad"
    else:
        manifest[damage]["new"] = "changed"
    if damage == "resigned_env":
        manifest["digest"] = _digest(manifest)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="changed after preflight"):
        source_override(plan, SOURCE_ORDER[0])


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp", "unknown"])
def test_nontraining_source_is_rejected(artifact, backend):
    plan, _, _ = artifact
    with pytest.raises(ValueError, match="recorded training sources"):
        source_override(plan, backend)


@pytest.mark.parametrize("duplicate", [False, True])
def test_source_manifest_requires_exactly_one_requested_entry(artifact, duplicate):
    plan, manifest, path = artifact
    if duplicate:
        manifest["sources"].append(copy.deepcopy(manifest["sources"][0]))
    else:
        manifest["sources"].pop(0)
    manifest["digest"] = _digest(manifest)
    plan.metadata["manifest_digest"] = manifest["digest"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="exactly one matching source"):
        source_override(plan, SOURCE_ORDER[0])
