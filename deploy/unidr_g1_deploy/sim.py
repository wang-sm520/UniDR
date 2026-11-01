"""MuJoCo stand-in for the G1 motor drivers and IMU.

Two actuation models:

* ``position`` -- the model's position actuators get the commanded kp/kd every substep
  (gainprm/biasprm), exactly the implicit PD used by the UniLab MuJoCo training domain;
* ``torque`` -- explicit ``tau + kp (q* - q) + kd (dq* - dq)`` per substep, clipped to the
  actuator range, like the motor driver (and the Unitree official MJCF motors).

The IMU is the pelvis frame (UniLab ``imu_in_pelvis`` / Unitree ``imu`` sites carry no
rotation): quaternion = pelvis orientation, gyro = pelvis angular velocity in body frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .controller import MotorCommand
from .g1 import G1_29DOF_JOINT_NAMES, NUM_JOINTS
from .observation import RobotState


@dataclass
class InitialState:
    root_pos: np.ndarray  # (3,) world
    root_quat: np.ndarray  # (4,) wxyz
    root_lin_vel: np.ndarray  # (3,) world
    root_ang_vel: np.ndarray  # (3,) world
    joint_pos: np.ndarray  # (29,)
    joint_vel: np.ndarray  # (29,)


class SimRobot:
    def __init__(
        self,
        model_path: str | Path,
        *,
        actuation: str = "position",
        timestep: float | None = None,
        pelvis_body: str = "pelvis",
    ):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        if timestep is not None:
            self.model.opt.timestep = timestep
        self.data = mujoco.MjData(self.model)
        self.actuation = actuation
        m = self.model
        joint_ids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in G1_29DOF_JOINT_NAMES
        ]
        if min(joint_ids) < 0:
            raise ValueError("Model lacks some G1 29-DoF joints")
        self.qadr = np.array([m.jnt_qposadr[j] for j in joint_ids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in joint_ids])
        actuator_of_joint = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.act = np.array([actuator_of_joint[j] for j in joint_ids])
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pelvis_body)
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1 or m.jnt_bodyid[free[0]] != self.pelvis:
            raise ValueError("Expected one free joint on the pelvis")
        self.root_q = int(m.jnt_qposadr[free[0]])
        self.root_v = int(m.jnt_dofadr[free[0]])
        # position actuator: force = gain*ctrl + b0 + b1*q + b2*qdot, limited by forcerange;
        # motor actuator: force = ctrl, torque limit in ctrlrange.
        is_position = np.allclose(
            m.actuator_gainprm[self.act, 0], -m.actuator_biasprm[self.act, 1]
        ) and np.all(m.actuator_gainprm[self.act, 0] > 0)
        if is_position:
            self.effort = np.abs(m.actuator_forcerange[self.act]).min(axis=1)
        else:
            self.effort = np.abs(m.actuator_ctrlrange[self.act]).min(axis=1)
        if not np.all(self.effort > 0):
            raise ValueError("Every actuator needs a torque limit")
        if actuation == "position":
            if not is_position:
                raise ValueError("'position' actuation needs MJCF <position> actuators")
            m.actuator_forcelimited[self.act] = 1
        elif actuation == "torque":
            if m.opt.timestep > 0.002 + 1e-12:
                raise ValueError("explicit motor PD is unstable above a 2 ms timestep")
            m.actuator_gainprm[self.act, :] = 0.0
            m.actuator_gainprm[self.act, 0] = 1.0
            m.actuator_biasprm[self.act, :] = 0.0
            m.actuator_ctrllimited[self.act] = 1
            m.actuator_ctrlrange[self.act] = np.stack((-self.effort, self.effort), axis=1)
            m.actuator_forcelimited[self.act] = 0
        else:
            raise ValueError("actuation must be 'position' or 'torque'")
        self._command = MotorCommand(
            q=np.zeros(NUM_JOINTS), kp=np.zeros(NUM_JOINTS), kd=np.zeros(NUM_JOINTS)
        )
        self.band: np.ndarray | None = None  # gantry: pinned pelvis pose (pos+quat), None = free

    # ----------------------------------------------------------------- state
    def reset(self, init: InitialState) -> None:
        d, m = self.data, self.model
        mujoco.mj_resetData(m, d)
        d.qpos[self.root_q : self.root_q + 3] = init.root_pos
        d.qpos[self.root_q + 3 : self.root_q + 7] = init.root_quat / np.linalg.norm(init.root_quat)
        d.qpos[self.qadr] = init.joint_pos
        d.qvel[self.root_v : self.root_v + 3] = init.root_lin_vel
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, d.qpos[self.root_q + 3 : self.root_q + 7])
        d.qvel[self.root_v + 3 : self.root_v + 6] = rot.reshape(3, 3).T @ init.root_ang_vel
        d.qvel[self.vadr] = init.joint_vel
        mujoco.mj_forward(m, d)

    def state(self, stamp: float, *, unilab_imu_timing: bool = False) -> RobotState:
        """Pelvis IMU and joint encoders.

        Default: current values from qpos/qvel (the free joint's angular velocity is in the
        body frame). ``unilab_imu_timing`` reproduces UniLab's MuJoCo observation, where
        body poses and velocities (pelvis, gyro, torso) are the post-``mj_step`` derived
        fields, one substep older than the encoders; used only for parity checks.
        """
        d = self.data
        state = RobotState(
            pelvis_quat=d.qpos[self.root_q + 3 : self.root_q + 7].copy(),
            gyro=d.qvel[self.root_v + 3 : self.root_v + 6].copy(),
            joint_pos=d.qpos[self.qadr].copy(),
            joint_vel=d.qvel[self.vadr].copy(),
            stamp=stamp,
        )
        if unilab_imu_timing:
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis, vel, 1)
            state.pelvis_quat = d.xquat[self.pelvis].copy()
            state.gyro = vel[:3].copy()
            state.torso_quat_override = d.xquat[self.torso].copy()
        return state

    @property
    def root_pos(self) -> np.ndarray:
        return self.data.qpos[self.root_q : self.root_q + 3].copy()

    @property
    def root_pose(self) -> np.ndarray:
        return self.data.qpos[self.root_q : self.root_q + 7].copy()

    # --------------------------------------------------------------- control
    def command(self, cmd: MotorCommand) -> None:
        self._command = cmd

    def _apply(self) -> None:
        m, d, c = self.model, self.data, self._command
        if self.actuation == "position":
            m.actuator_gainprm[self.act, 0] = c.kp
            m.actuator_biasprm[self.act, 1] = -c.kp
            m.actuator_biasprm[self.act, 2] = -c.kd
            d.ctrl[self.act] = c.q
            if np.any(c.dq) or np.any(c.tau):
                d.qfrc_applied[self.vadr] = c.kd * c.dq + c.tau
        else:
            tau = c.tau + c.kp * (c.q - d.qpos[self.qadr]) + c.kd * (c.dq - d.qvel[self.vadr])
            d.ctrl[self.act] = np.clip(tau, -self.effort, self.effort)

    def _pin(self) -> None:
        d = self.data
        d.qpos[self.root_q : self.root_q + 7] = self.band
        d.qvel[self.root_v : self.root_v + 6] = 0.0

    def step(self) -> None:
        self._apply()
        if self.band is not None:  # gantry: pelvis pose held fixed, limbs simulated
            self._pin()
        mujoco.mj_step(self.model, self.data)
        if self.band is not None:
            self._pin()


def reference_initial_state(reference_npz: str | Path, frame: int = 0) -> InitialState:
    """UniLab nominal reset: robot placed exactly on the reference frame (pose and velocity).

    Reference bodies follow MuJoCo order: 0 is the world body, 1 the pelvis (root).
    """
    pelvis = 1
    with np.load(reference_npz) as d:
        if not np.allclose(d["body_quat_w"][:, 0], [1.0, 0.0, 0.0, 0.0]):
            raise ValueError("reference body 0 must be the world body")
        return InitialState(
            root_pos=np.asarray(d["body_pos_w"][frame, pelvis], dtype=np.float64),
            root_quat=np.asarray(d["body_quat_w"][frame, pelvis], dtype=np.float64),
            root_lin_vel=np.asarray(d["body_lin_vel_w"][frame, pelvis], dtype=np.float64),
            root_ang_vel=np.asarray(d["body_ang_vel_w"][frame, pelvis], dtype=np.float64),
            joint_pos=np.asarray(d["joint_pos"][frame], dtype=np.float64),
            joint_vel=np.asarray(d["joint_vel"][frame], dtype=np.float64),
        )
