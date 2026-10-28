"""Paired perturbations use normal resets and preserve the original dance target."""

import json
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from unilab.base.env_factory import registry_env_factory
from unilab.visualization.failure_tail import _HoldLastMotion
from unilab.visualization.motion_holdout import nominal_override
from unilab.visualization.motion_native import NativeMotionReader
from unilab.visualization.motion_perturbation import (
    JOINT_NAMES,
    LEG_JOINT_NAMES,
    _PairedResetMotion,
    generate_samples,
    load_samples,
    validate_initial,
)
from unilab.visualization.unidr_holdout import HoldoutPlan

ROOT = Path(__file__).parents[2]


def test_explicit_ten_samples_are_repeatable_and_file_load_preserves_values(tmp_path):
    document = generate_samples()
    assert document == generate_samples(20261028)
    assert document != generate_samples(20261029)
    assert len(document["samples"]) == 10
    assert document["joint_names"] == list(JOINT_NAMES)
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(document))
    assert load_samples(path) == document["samples"]
    assert len({json.dumps(sample) for sample in document["samples"]}) == 10
    for sample in document["samples"]:
        for index, name in enumerate(JOINT_NAMES):
            if name in LEG_JOINT_NAMES:
                assert sample["joint"][index] == 0


@pytest.mark.parametrize(
    "damage",
    [
        "count",
        "id",
        "id_bool",
        "seed",
        "version_bool",
        "joint_names",
        "bounds",
        "bounds_bool",
        "pose_z",
        "angular_roll",
        "leg",
        "joint_nan",
        "joint_bool",
        "joint_string",
        "unknown",
    ],
)
def test_invalid_samples_are_rejected(tmp_path, damage):
    document = generate_samples()
    sample = document["samples"][0]
    if damage == "count":
        document["samples"].pop()
    elif damage == "id":
        sample["id"] = 1
    elif damage == "id_bool":
        sample["id"] = False
    elif damage == "seed":
        document["seed"] = -1
    elif damage == "version_bool":
        document["version"] = True
    elif damage == "joint_names":
        document["joint_names"].reverse()
    elif damage == "bounds":
        document["bounds"]["pose"][0] *= 2
    elif damage == "bounds_bool":
        document["bounds"]["pose"][2] = False
    elif damage == "pose_z":
        sample["pose"][2] = 0.001
    elif damage == "angular_roll":
        sample["velocity"][3] = 0.001
    elif damage == "leg":
        sample["joint"][JOINT_NAMES.index("left_knee_joint")] = 0.001
    elif damage == "joint_nan":
        sample["joint"][12] = float("nan")
    elif damage == "joint_bool":
        sample["joint"][12] = True
    elif damage == "joint_string":
        sample["joint"][12] = "0.0"
    else:
        sample["extra"] = 0
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        load_samples(path)


def test_joint_offsets_follow_names_and_root_write_uses_world_velocity(monkeypatch):
    command = object.__new__(_PairedResetMotion)
    sample = generate_samples()["samples"][0]
    command.cfg = SimpleNamespace(sample=sample)
    command.time_steps = np.array([0])
    command._env = SimpleNamespace(scene=SimpleNamespace(env_origins=np.array([[2.0, 3.0, 0.0]])))
    qref = np.array([np.cos(0.2), np.sin(0.2), 0.0, 0.0])
    reference = SimpleNamespace(
        joint_pos=np.zeros((1, 29)),
        joint_vel=np.arange(29)[None].astype(float),
        body_pos_w=np.array([[[0.0, 0.0, 0.8]]]),
        body_quat_w=qref[None, None],
        body_lin_vel_w=np.array([[[1.0, 2.0, 3.0]]]),
        body_ang_vel_w=np.array([[[4.0, 5.0, 6.0]]]),
    )
    captured = {}
    names = tuple(reversed(JOINT_NAMES))
    command.robot = SimpleNamespace(
        joint_names=names,
        data=SimpleNamespace(soft_joint_pos_limits=np.tile([-0.02, 0.02], (29, 1))),
        write_joint_state_to_sim=lambda q, v, env_ids: captured.update(q=q, v=v),
        write_root_state_to_sim=lambda root, env_ids: captured.update(root=root),
    )
    monkeypatch.setattr(
        _HoldLastMotion,
        "_resample_command",
        lambda self, ids: setattr(self, "_resample_motion", reference),
    )
    command._resample_command(np.array([0]))
    np.testing.assert_allclose(
        captured["q"][0],
        [np.clip(sample["joint"][JOINT_NAMES.index(name)], -0.02, 0.02) for name in names],
    )
    np.testing.assert_array_equal(captured["v"], reference.joint_vel)
    np.testing.assert_allclose(
        captured["root"][0, 7:], np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) + sample["velocity"]
    )
    # Independently multiply yaw * roll, not roll * yaw.
    yaw, roll = sample["pose"][5] / 2, 0.2
    np.testing.assert_allclose(
        captured["root"][0, 3:7],
        [
            np.cos(yaw) * np.cos(roll),
            np.cos(yaw) * np.sin(roll),
            np.sin(yaw) * np.sin(roll),
            np.sin(yaw) * np.cos(roll),
        ],
    )
    np.testing.assert_array_equal(reference.joint_pos, np.zeros((1, 29)))


@pytest.mark.parametrize(
    "task,identity",
    [
        ("g1_motion_tracking", "G1MotionTracking"),
        ("g1_motion_tracking_deploy", "G1MotionTrackingDeploy"),
    ],
)
def test_real_mujoco_two_resets_update_first_obs_without_advancing_physics(task, identity):
    pytest.importorskip("mjbatch")
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", [f"task={task}/mujoco"])
    override = nominal_override(HoldoutPlan(Path("unused.pt"), "unused", cfg, None, {}), ROOT)
    samples = generate_samples()["samples"][:2]
    override["commands"]["motion"].update(
        _target_="unilab.visualization.motion_perturbation.PairedResetMotionCfg", sample=samples[0]
    )
    with closing(registry_env_factory(identity, "mujoco")(1, override)) as env:
        motion = env.command_manager.get_term("motion")
        robot = env.scene["robot"]
        reader = NativeMotionReader(robot, list(JOINT_NAMES))
        default = robot.data.default_joint_pos.copy()
        action_offset = env.action_manager.get_term("joint_pos").offset.copy()
        observations = []
        for sample in samples:
            motion.cfg.sample = deepcopy(sample)
            obs, _ = env.reset(seed=1)
            report = validate_initial(env, motion, reader.read(0), sample, JOINT_NAMES)
            assert report["maximum_state_error"] < 2e-5
            assert report["feet_geometry_preserved"]
            assert motion.time_steps.tolist() == [0]
            assert motion.sampler.current_clip_end_frames.tolist() == [869]
            assert env.step_counter == 0
            np.testing.assert_array_equal(robot.data.default_joint_pos, default)
            np.testing.assert_array_equal(
                env.action_manager.get_term("joint_pos").offset, action_offset
            )
            np.testing.assert_array_equal(motion.joint_default_bias, np.zeros((1, 29)))
            terms = env.observation_manager.active_terms["actor"]
            dimensions = env.observation_manager.group_obs_term_dim["actor"]
            start = sum(int(np.prod(dim)) for dim in dimensions[: terms.index("joint_pos")])
            np.testing.assert_allclose(
                obs["obs"][:, start : start + 29], robot.data.joint_pos - default, rtol=0, atol=2e-5
            )
            observations.append(obs["obs"].copy())
            # Processing a previous action is safe here: no physical step or target apply.
            env.action_manager.process_action(np.ones((1, 29), dtype=np.float32))
        assert not np.array_equal(observations[0], observations[1])
        np.testing.assert_array_equal(env.action_manager.prev_action, np.zeros((1, 29)))
        with pytest.raises(AssertionError):
            validate_initial(env, motion, reader.read(0), samples[0], JOINT_NAMES)
        before = robot.data.joint_pos.copy()
        motion.cfg.sample = deepcopy(samples[1])
        motion.cfg.sample["joint"][JOINT_NAMES.index("right_knee_joint")] = 0.001
        with pytest.raises(ValueError, match="bounds"):
            env.reset(seed=1)
        np.testing.assert_array_equal(robot.data.joint_pos, before)
