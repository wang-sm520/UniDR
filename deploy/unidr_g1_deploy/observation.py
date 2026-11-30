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

from .bundle import ObsTerm, PolicyBundle
from .g1 import NUM_JOINTS, WAIST_PITCH, WAIST_YAW
from .math3d import (
    projected_yaw_quat,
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
    torso_gyro: np.ndarray | None = None  # (3,) rad/s, torso IMU body frame (rt/secondary_imu)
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
        if self.torso_quat_override is not None:
            if (
                np.shape(self.torso_quat_override) != (4,)
                or not np.isfinite(self.torso_quat_override).all()
            ):
                raise ValueError("RobotState.torso_quat_override must be finite with shape (4,)")
            if abs(float(np.linalg.norm(self.torso_quat_override)) - 1.0) > 1e-2:
                raise ValueError("RobotState.torso_quat_override is not a unit quaternion")
        if self.torso_gyro is not None:
            if np.shape(self.torso_gyro) != (3,) or not np.isfinite(self.torso_gyro).all():
                raise ValueError("RobotState.torso_gyro must be finite with shape (3,)")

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
        self.imu_frame = bundle.imu_frame
        self.align = IDENTITY.copy()
        if any(term.future_steps for term in self.layout):
            position = (
                self.reference.anchor_pos
                if self.imu_frame == "torso"
                else self.reference.pelvis_pos
            )
            label = "torso" if self.imu_frame == "torso" else "pelvis"
            if (
                position is None
                or position.shape != (self.reference.num_frames, 3)
                or not np.isfinite(position).all()
            ):
                raise ValueError(f"Mimic observations require finite reference {label} positions")
        self.reset()

    def reset(self) -> None:
        """Clear history, retaining heading alignment until explicitly realigned.

        The next policy observation fills every sensor slot with its current frame.
        Previous-action history starts at zero, matching the training reset path.
        Call once when entering a new episode, then build once per policy step.
        """
        self._history: dict[str, np.ndarray] = {}
        self._history_cursor: dict[str, int] = {}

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
            value = self._term(term, state, k, last_action)
            if term.history_lags:
                value = self._history_term(term, value)
            obs[term.offset : term.offset + term.width] = value
        obs32 = obs.astype(np.float32)
        if not np.isfinite(obs32).all():
            raise ValueError("Assembled observation is invalid")
        return obs32

    def _history_term(self, term: ObsTerm, current: np.ndarray) -> np.ndarray:
        """Append once and select configured lags from a bounded circular buffer."""
        capacity = max(term.history_lags) + 1
        if term.name not in self._history:
            first = np.zeros_like(current) if term.name == "prev_actions" else current
            self._history[term.name] = np.repeat(first[None], capacity, axis=0)
            self._history_cursor[term.name] = 0
        else:
            self._history_cursor[term.name] = (self._history_cursor[term.name] + 1) % capacity
            self._history[term.name][self._history_cursor[term.name]] = current
        indices = (self._history_cursor[term.name] - np.asarray(term.history_lags)) % capacity
        return self._history[term.name][indices].reshape(-1)

    def _term(
        self, term: ObsTerm, state: RobotState, k: int, last_action: np.ndarray
    ) -> np.ndarray:
        name = term.name
        if term.future_steps:
            frames = np.clip(np.asarray(term.future_steps) + k, 0, self.reference.num_frames - 1)
            if name == "ref_joint_pos_future":
                return self.reference.joint_pos[frames].reshape(-1)
            if name == "ref_root_ori_future_b":
                if self.imu_frame == "torso":
                    reference = quat_mul(self.align, self.reference.anchor_quat[frames])
                    robot_quat = state.torso_quat
                else:
                    reference = quat_mul(self.align, self.reference.pelvis_quat[frames])
                    robot_quat = quat_normalize(state.pelvis_quat)
                relative = quat_mul(quat_conj(robot_quat), reference)
                return quat_to_rot6d(relative).reshape(-1)
            if name == "ref_root_pos_future_local":
                if self.imu_frame == "torso":
                    position = self.reference.anchor_pos
                    ref_quat_k = self.reference.anchor_quat[k]
                else:
                    position = self.reference.pelvis_pos
                    ref_quat_k = self.reference.pelvis_quat[k]
                assert position is not None
                anchor = position[k].copy()
                anchor[2] = 0.0
                displacement = position[frames] - anchor
                return quat_rotate_inverse(projected_yaw_quat(ref_quat_k), displacement).reshape(
                    -1
                )
        if name == "command":
            return np.concatenate((self.reference.joint_pos[k], self.reference.joint_vel[k]))
        if name == "motion_anchor_ori_b":
            return self.anchor_ori_b(state, k)
        if name in ("base_ang_vel", "root_ang_vel_history"):
            if self.imu_frame == "torso":
                if state.torso_gyro is None:
                    raise ValueError(
                        "Torso-IMU policy requires RobotState.torso_gyro (rt/secondary_imu)"
                    )
                return np.asarray(state.torso_gyro, dtype=np.float64)
            return np.asarray(state.gyro, dtype=np.float64)
        if name in ("joint_pos", "joint_pos_history"):
            return np.asarray(state.joint_pos, dtype=np.float64) - self.default_joint_pos
        if name in ("joint_vel", "joint_vel_history"):
            return np.asarray(state.joint_vel, dtype=np.float64)
        if name in ("actions", "prev_actions"):
            return np.asarray(last_action, dtype=np.float64)
        if name in ("projected_gravity", "projected_gravity_history"):
            quat = (
                state.torso_quat
                if self.imu_frame == "torso"
                else quat_normalize(state.pelvis_quat)
            )
            return quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
        raise ValueError(f"Unsupported observation term {name!r}")
