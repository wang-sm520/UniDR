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

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .controller import MotorCommand
from .g1 import G1_29DOF_JOINT_NAMES, NUM_JOINTS, WAIST_PITCH, WAIST_YAW
from .math3d import quat_from_axis_angle, quat_mul, quat_rotate_inverse
from .observation import RobotState

# Unitree G1 29-DoF rated no-load motor angular speeds (rad/s, SDK motor order).
G1_29DOF_W_MAX = np.array(
    [
        32, 20, 32, 20, 37, 37,
        32, 20, 32, 20, 37, 37,
        32, 37, 37,
        37, 37, 37, 37, 37, 22, 22,
        37, 37, 37, 37, 37, 22, 22,
    ],
    dtype=np.float64,
)


def torso_gyro_from_pelvis(
    pelvis_gyro: np.ndarray,
    waist_q: np.ndarray,
    waist_dq: np.ndarray,
) -> np.ndarray:
    """Exact forward kinematics: pelvis body-frame angular velocity + waist encoders -> torso body-frame gyro.

    Exact inverse of ``g1_live_io.pelvis_from_torso_imu`` for the G1 waist chain
    Rz(waist_yaw) * Rx(waist_roll) * Ry(waist_pitch).
    """
    wy, wr, wp = float(waist_q[0]), float(waist_q[1]), float(waist_q[2])
    dwy, dwr, dwp = float(waist_dq[0]), float(waist_dq[1]), float(waist_dq[2])
    q_p2t = quat_mul(
        quat_mul(
            quat_from_axis_angle((0.0, 0.0, 1.0), wy),
            quat_from_axis_angle((1.0, 0.0, 0.0), wr),
        ),
        quat_from_axis_angle((0.0, 1.0, 0.0), wp),
    )
    cy, sy = math.cos(wy), math.sin(wy)
    cr, sr = math.cos(wr), math.sin(wr)
    w_waist_in_pelvis = np.array(
        [
            dwr * cy - dwp * sy * cr,
            dwr * sy + dwp * cy * cr,
            dwy + dwp * sr,
        ],
        dtype=np.float64,
    )
    return quat_rotate_inverse(q_p2t, np.asarray(pelvis_gyro, dtype=np.float64) + w_waist_in_pelvis)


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
        bemf_scale: float | None = None,
        w_max: np.ndarray | None = None,
        extra_torso_mass: float = 0.0,
        gear_fric: float = 0.0,
    ):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        if timestep is not None:
            self.model.opt.timestep = timestep
        self.data = mujoco.MjData(self.model)
        self.actuation = actuation
        self.bemf_scale = float(bemf_scale) if bemf_scale is not None else None
        self.w_max = (
            np.asarray(w_max, dtype=np.float64)
            if w_max is not None
            else G1_29DOF_W_MAX.copy()
        )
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
        if extra_torso_mass != 0.0:
            m.body_mass[self.torso] += float(extra_torso_mass)
        if gear_fric > 0.0:
            m.dof_frictionloss[self.vadr] += float(gear_fric)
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
            if self.bemf_scale is not None:
                raise ValueError("bemf_scale requires actuation='torque'")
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
        self.last_tau = np.zeros(NUM_JOINTS, dtype=np.float64)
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
        """Pelvis + torso IMU and joint encoders.

        Default: current values from qpos/qvel (pelvis free-joint angular velocity in body
        frame, torso gyro via exact waist FK matching ``torso_gyro`` sensor).
        ``unilab_imu_timing`` reproduces UniLab's MuJoCo observation, where body poses and
        velocities (pelvis, gyro, torso) are the post-``mj_step`` derived fields, one substep
        older than the encoders; used only for parity checks.
        """
        d = self.data
        joint_pos = d.qpos[self.qadr].copy()
        joint_vel = d.qvel[self.vadr].copy()
        pelvis_gyro = d.qvel[self.root_v + 3 : self.root_v + 6].copy()
        state = RobotState(
            pelvis_quat=d.qpos[self.root_q + 3 : self.root_q + 7].copy(),
            gyro=pelvis_gyro,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            stamp=stamp,
            torso_gyro=torso_gyro_from_pelvis(
                pelvis_gyro,
                joint_pos[WAIST_YAW : WAIST_PITCH + 1],
                joint_vel[WAIST_YAW : WAIST_PITCH + 1],
            ),
        )
        if unilab_imu_timing:
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis, vel, 1)
            state.pelvis_quat = d.xquat[self.pelvis].copy()
            state.gyro = vel[:3].copy()
            state.torso_quat_override = d.xquat[self.torso].copy()
            tvel = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_XBODY, self.torso, tvel, 1)
            state.torso_gyro = tvel[:3].copy()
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
            self.last_tau = np.clip(
                c.tau + c.kp * (c.q - d.qpos[self.qadr]) + c.kd * (c.dq - d.qvel[self.vadr]),
                -self.effort,
                self.effort,
            )
        else:
            dqs = d.qvel[self.vadr]
            tau = c.tau + c.kp * (c.q - d.qpos[self.qadr]) + c.kd * (c.dq - dqs)
            if self.bemf_scale is not None:
                sgn = np.sign(tau)
                v_dir = dqs * sgn
                w_eff = self.bemf_scale * self.w_max
                cap = np.where(
                    v_dir > 0.0, self.effort * np.clip(1.0 - v_dir / w_eff, 0.0, 1.0), self.effort
                )
                tau = np.clip(tau, -cap, cap)
            else:
                tau = np.clip(tau, -self.effort, self.effort)
            d.ctrl[self.act] = tau
            self.last_tau = tau.copy()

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
