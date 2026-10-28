"""Recorded, paired frame-zero perturbations for the two G1 dance policies."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from unilab.utils.rotation import np_quat_apply_inverse, np_quat_mul
from unilab.visualization.failure_tail import HoldLastMotionCfg, _HoldLastMotion

LEG_JOINT_NAMES = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
)
JOINT_NAMES = (
    *LEG_JOINT_NAMES,
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    *(
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ),
)
BOUNDS = {
    "pose": [0.0125, 0.0125, 0.0, 0.0, 0.0, 0.05],
    "velocity": [0.125, 0.125, 0.0, 0.0, 0.0, 0.195],
    "joint": [0.0 if name in LEG_JOINT_NAMES else 0.025 for name in JOINT_NAMES],
}
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def _sample_arrays(sample: Any) -> dict[str, np.ndarray]:
    if (
        not isinstance(sample, Mapping)
        or set(sample) != {"id", *BOUNDS}
        or type(sample["id"]) is not int
        or not 0 <= sample["id"] < 10
    ):
        raise ValueError("Expected a fixed sample with id 0..9 and pose/velocity/joint arrays")
    arrays = {}
    for name, bounds in BOUNDS.items():
        values = sample[name]
        try:
            valid = len(values) == len(bounds) and all(
                isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
                for value in values
            )
        except TypeError:
            valid = False
        if not valid:
            raise ValueError(f"Invalid fixed {name} array")
        array = np.asarray(values, dtype=np.float64)
        if not np.isfinite(array).all() or np.any(np.abs(array) > bounds):
            raise ValueError(f"Fixed {name} violates contact-preserving perturbation bounds")
        arrays[name] = array
    return arrays


def _joint_order(names: Any) -> np.ndarray:
    names = tuple(names)
    if len(names) != 29 or len(set(names)) != 29 or set(names) != set(JOINT_NAMES):
        raise ValueError("Expected the exact 29 named G1 joints")
    return np.array([JOINT_NAMES.index(name) for name in names], dtype=np.intp)


def generate_samples(seed: int = 20261028) -> dict[str, Any]:
    """Draw once; replay these explicit values in every policy/backend cell."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Seed must be an unsigned 64-bit integer")
    rng = np.random.Generator(np.random.PCG64(seed))
    return dict(
        version=1,
        seed=seed,
        rng="NumPy PCG64",
        joint_names=list(JOINT_NAMES),
        bounds=deepcopy(BOUNDS),
        samples=[
            dict(
                id=index,
                **{
                    name: rng.uniform(-np.asarray(bounds), bounds).tolist()
                    for name, bounds in BOUNDS.items()
                },
            )
            for index in range(10)
        ],
    )


def load_samples(path: Path) -> list[dict[str, Any]]:
    """Reject changed schemas, unsupported bounds, nonfinite data and leg offsets."""
    data = json.loads(path.read_text())
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "seed", "rng", "joint_names", "bounds", "samples"}
        or type(data["version"]) is not int
        or data["version"] != 1
        or type(data["seed"]) is not int
        or not 0 <= data["seed"] < 2**64
        or data["rng"] != "NumPy PCG64"
        or data["joint_names"] != list(JOINT_NAMES)
        or data["bounds"] != BOUNDS
        or not isinstance(data["samples"], list)
        or len(data["samples"]) != 10
    ):
        raise ValueError("Invalid fixed ten-trial perturbation file")
    _sample_arrays({"id": 0, **data["bounds"]})
    for index, sample in enumerate(data["samples"]):
        _sample_arrays(sample)
        if sample["id"] != index:
            raise ValueError("Fixed samples must have ordered ids 0..9")
    return data["samples"]


class _PairedResetMotion(_HoldLastMotion):
    cfg: PairedResetMotionCfg  # pyright: ignore[reportIncompatibleVariableOverride]

    def _resample_command(self, env_ids: np.ndarray) -> None:
        # Read the live sample on every reset; MotionCommand's range matrices
        # are constructor-time caches and are intentionally left at zero.
        arrays = _sample_arrays(self.cfg.sample)
        super()._resample_command(env_ids)
        motion = self._resample_motion
        if motion is None or np.any(self.time_steps[env_ids] != 0):
            raise ValueError("Paired dance trials require a normal frame-zero reference reset")
        order = _joint_order(self.robot.joint_names)
        positions = motion.joint_pos + arrays["joint"][order][None]
        limits = self.robot.data.soft_joint_pos_limits
        np.clip(positions, limits[:, 0], limits[:, 1], out=positions)
        self.robot.write_joint_state_to_sim(positions, motion.joint_vel, env_ids=env_ids)
        pose, velocity = arrays["pose"], arrays["velocity"]
        yaw = np.array([np.cos(pose[5] / 2), 0.0, 0.0, np.sin(pose[5] / 2)])
        root = np.concatenate(
            (
                motion.body_pos_w[:, 0] + self._env.scene.env_origins[env_ids] + pose[:3],
                np_quat_mul(yaw, motion.body_quat_w[:, 0]),
                motion.body_lin_vel_w[:, 0] + velocity[:3],
                motion.body_ang_vel_w[:, 0] + velocity[3:],
            ),
            axis=-1,
        )
        # The public 13-D root write accepts world angular velocity. Its reset
        # transaction converts using the newly staged quaternion, exactly once.
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)


@dataclass(kw_only=True)
class PairedResetMotionCfg(HoldLastMotionCfg):
    """Evaluation-only initial offsets; keep the original reference and PD default."""

    sample: dict[str, Any]

    def build(self, env: Any) -> _PairedResetMotion:
        params = self.params
        if (
            env.num_envs != 1
            or params.sampling_mode != "start"
            or self.body_names[0] != "pelvis"
            or any(
                value != 0
                for ranges in (params.pose_range, params.velocity_range)
                for pair in ranges.values()
                for value in pair
            )
            or any(
                value != 0
                for pair in (params.joint_position_range, params.joint_default_position_range)
                for value in pair
            )
        ):
            raise ValueError(
                "Paired reset requires one environment, frame zero and zero base noise"
            )
        _sample_arrays(self.sample)
        _joint_order(env.scene[self.entity_name].joint_names)
        return _PairedResetMotion(self, env)


def validate_initial(
    env: Any,
    motion: Any,
    reader_state: np.ndarray,
    sample: dict[str, Any],
    canonical_joint_names: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Validate reset readback before acting; foot evidence is geometric, not force."""
    arrays = _sample_arrays(sample)
    _joint_order(canonical_joint_names)
    if env.num_envs != 1 or np.any(motion.time_steps != 0):
        raise ValueError("Initial-state validation requires one frame-zero environment")
    state = np.asarray(reader_state, dtype=np.float64)
    if state.shape == (1, 72):
        state = state[0]
    if state.shape != (72,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite canonical 72-D initial state")
    robot = env.scene[motion.cfg.entity_name]
    names = tuple(robot.joint_names)
    _joint_order(names)
    order = np.array([names.index(name) for name in canonical_joint_names])
    offsets = arrays["joint"][_joint_order(canonical_joint_names)]
    reference = motion.motion.get_motion_at_frame(np.array([0], dtype=np.int32))
    pose, velocity = arrays["pose"], arrays["velocity"]
    yaw = np.array([np.cos(pose[5] / 2), 0.0, 0.0, np.sin(pose[5] / 2)])
    quaternion = np_quat_mul(yaw, reference.body_quat_w[0, 0])
    limits = robot.data.soft_joint_pos_limits[order]
    requested = reference.joint_pos[0, order] + offsets
    clipped = np.clip(requested, limits[:, 0], limits[:, 1])
    expected = np.concatenate(
        (
            [0.0],
            reference.body_pos_w[0, 0] + env.scene.env_origins[0] + pose[:3],
            quaternion,
            clipped,
            reference.body_lin_vel_w[0, 0] + velocity[:3],
            np_quat_apply_inverse(quaternion, reference.body_ang_vel_w[0, 0] + velocity[3:]),
            reference.joint_vel[0, order],
        )
    )
    actual = state.copy()
    if np.dot(actual[4:8], expected[4:8]) < 0:
        actual[4:8] *= -1
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
    legs = np.array([name in LEG_JOINT_NAMES for name in canonical_joint_names])
    np.testing.assert_allclose(
        actual[8:37][legs], reference.joint_pos[0, order][legs], rtol=0, atol=2e-5
    )
    np.testing.assert_array_equal(motion.joint_default_bias, np.zeros((1, 29)))
    body_order = [tuple(robot.body_names).index(name) for name in FEET]
    reference_order = [tuple(motion.cfg.body_names).index(name) for name in FEET]
    feet = robot.data.body_link_pos_w[0, body_order, 2]
    reference_feet = reference.body_pos_w[0, reference_order, 2] + env.scene.env_origins[0, 2]
    np.testing.assert_allclose(feet, reference_feet, rtol=0, atol=2e-5)
    return dict(
        sample_id=sample["id"],
        requested=deepcopy(sample),
        applied_joint_offset=(actual[8:37] - reference.joint_pos[0, order]).tolist(),
        clipped_joint_indices=np.flatnonzero(clipped != requested).tolist(),
        maximum_state_error=float(np.max(np.abs(actual - expected))),
        feet_names=list(FEET),
        feet_link_height_m=np.asarray(feet).tolist(),
        reference_feet_link_height_m=reference_feet.tolist(),
        feet_geometry_preserved=True,
        joint_default_bias_zero=True,
        contact_evidence="Ankle link heights and unchanged leg angles; not native contact forces",
    )
