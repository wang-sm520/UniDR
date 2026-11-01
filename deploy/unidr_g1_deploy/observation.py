"""Assemble the actor observation of an exported G1 motion policy from robot sensors.

Terms are written in the manifest's order (UniLab owner in parentheses):

* command (``MotionCommand.command``): reference joint_pos[k] and joint_vel[k];
* motion_anchor_ori_b: rot6d of ``conj(q_torso_robot) * q_torso_ref``;
* base_ang_vel (``pelvis_gyro``): pelvis IMU gyroscope, body frame;
* joint_pos (``motion_joint_pos_rel``): q - default (joint_default_bias = 0 on hardware);
* joint_vel (``joint_vel_rel``): dq (default velocity is zero);
* actions (``last_action``): previous raw policy output;
* projected_gravity (optional, ``projected_gravity``): world -z in the pelvis frame, from the
  pelvis IMU quaternion.

The robot torso orientation comes from the pelvis IMU and the waist encoders.
The reference torso orientation is rotated by a fixed yaw ``align`` chosen at the start of
the clip, because the IMU heading on hardware is arbitrary while UniLab places the
reference in the robot's world frame. With ``align`` = identity this is exactly UniLab.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bundle import PolicyBundle
from .g1 import NUM_JOINTS, WAIST_PITCH, WAIST_YAW
from .math3d import (
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_rotate_inverse,
    quat_to_rot6d,
    torso_quat,
    yaw_quat,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


@dataclass
class RobotState:
    """Sensor snapshot in SDK motor order."""

    pelvis_quat: np.ndarray  # (4,) wxyz, pelvis IMU
    gyro: np.ndarray  # (3,) rad/s, pelvis IMU body frame
    joint_pos: np.ndarray  # (29,)
    joint_vel: np.ndarray  # (29,)
    stamp: float = 0.0
    torso_quat_override: np.ndarray | None = None  # e.g. a torso IMU; None = waist FK
    motor_temperature: np.ndarray | None = None  # (29,) deg C, logging only
    motor_tau_est: np.ndarray | None = None  # (29,) N m, logging only

    def validate(self) -> None:
        for name, value, shape in (
            ("pelvis_quat", self.pelvis_quat, (4,)),
            ("gyro", self.gyro, (3,)),
            ("joint_pos", self.joint_pos, (NUM_JOINTS,)),
            ("joint_vel", self.joint_vel, (NUM_JOINTS,)),
        ):
            if np.shape(value) != shape or not np.isfinite(value).all():
                raise ValueError(f"RobotState.{name} must be finite with shape {shape}")
        if abs(float(np.linalg.norm(self.pelvis_quat)) - 1.0) > 1e-2:
            raise ValueError("RobotState.pelvis_quat is not a unit quaternion")

    @property
    def torso_quat(self) -> np.ndarray:
        if self.torso_quat_override is not None:
            return quat_normalize(self.torso_quat_override)
        return torso_quat(
            quat_normalize(self.pelvis_quat), self.joint_pos[WAIST_YAW : WAIST_PITCH + 1]
        )


class ObservationBuilder:
    def __init__(self, bundle: PolicyBundle):
        self.reference = bundle.reference
        self.default_joint_pos = bundle.default_joint_pos
        self.layout = bundle.layout
        self.dim = bundle.obs_dim
        self.align = IDENTITY.copy()

    def align_heading(self, state: RobotState, frame: int) -> np.ndarray:
        """Rotate the reference about z so its torso heading at ``frame`` equals the robot's."""
        ref = self.reference.anchor_quat[self.reference.frame(frame)]
        self.align = quat_mul(yaw_quat(state.torso_quat), quat_conj(yaw_quat(ref)))
        return self.align

    def anchor_ori_b(self, state: RobotState, frame: int) -> np.ndarray:
        ref = quat_mul(self.align, self.reference.anchor_quat[self.reference.frame(frame)])
        return quat_to_rot6d(quat_mul(quat_conj(state.torso_quat), ref))

    def build(self, state: RobotState, frame: int, last_action: np.ndarray) -> np.ndarray:
        state.validate()
        k = self.reference.frame(frame)
        obs = np.empty(self.dim, dtype=np.float64)
        for term in self.layout:
            obs[term.offset : term.offset + term.width] = self._term(
                term.name, state, k, last_action
            )
        obs32 = obs.astype(np.float32)
        if not np.isfinite(obs32).all():
            raise ValueError("Assembled observation is invalid")
        return obs32

    def _term(self, name: str, state: RobotState, k: int, last_action: np.ndarray) -> np.ndarray:
        if name == "command":
            return np.concatenate((self.reference.joint_pos[k], self.reference.joint_vel[k]))
        if name == "motion_anchor_ori_b":
            return self.anchor_ori_b(state, k)
        if name == "base_ang_vel":
            return np.asarray(state.gyro, dtype=np.float64)
        if name == "joint_pos":
            return np.asarray(state.joint_pos, dtype=np.float64) - self.default_joint_pos
        if name == "joint_vel":
            return np.asarray(state.joint_vel, dtype=np.float64)
        if name == "actions":
            return np.asarray(last_action, dtype=np.float64)
        if name == "projected_gravity":
            quat = quat_normalize(state.pelvis_quat)
            return quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
        raise ValueError(f"Unsupported observation term {name!r}")
