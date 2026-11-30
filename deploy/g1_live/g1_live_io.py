"""Direct Unitree SDK2 low-level motor I/O for G1 29-DoF.

Uses Unitree's official DDS interface (rt/lowstate, rt/lowcmd) and
MotionSwitcherClient (CheckMode / ReleaseMode) with zero-allocation DDS
state reception and cached LowCmd CRC encoding for low-jitter 500 Hz control.
"""

from __future__ import annotations

import math
import struct
import threading
import time
from typing import Any

import numpy as np
from unidr_g1_deploy.controller import MotorCommand
from unidr_g1_deploy.g1 import (
    HG_MOTOR_SLOTS,
    MODE_PR,
    MOTOR_ENABLE,
    NUM_JOINTS,
    REMOTE_BUTTONS,
    WAIST_PITCH,
    WAIST_ROLL,
    WAIST_YAW,
    RemoteState,
)
from unidr_g1_deploy.math3d import (
    quat_conj,
    quat_from_axis_angle,
    quat_mul,
    quat_normalize,
    quat_rotate_inverse,
)
from unidr_g1_deploy.observation import RobotState

TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_SECONDARY_IMU = "rt/secondary_imu"
G1_29DOF_MODE_MACHINE = 5


def init_dds(domain_id: int, interface: str | None) -> None:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    if interface:
        ChannelFactoryInitialize(domain_id, interface)
    else:
        ChannelFactoryInitialize(domain_id)


def check_motion_mode(timeout: float = 3.0) -> tuple[int, dict[str, Any] | None]:
    """Query Unitree PC1 MotionSwitcherClient.CheckMode() (read-only)."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
        MotionSwitcherClient,
    )

    client = MotionSwitcherClient()
    client.SetTimeout(timeout)
    client.Init()
    code, result = client.CheckMode()
    return int(code), result


def release_motion_mode(
    timeout: float = 5.0,
    max_attempts: int = 8,
    sleep_s: float = 0.8,
) -> dict[str, Any]:
    """Release Unitree's built-in motion service (e.g. 'ai') via MotionSwitcherClient.

    Follows Unitree's official g1_low_level_example.py / MotionSwitcher protocol.
    Returns a summary dict of initial mode, attempts, and final mode.
    """
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
        MotionSwitcherClient,
    )

    client = MotionSwitcherClient()
    client.SetTimeout(timeout)
    client.Init()

    code, initial = client.CheckMode()
    if code != 0:
        raise RuntimeError(f"MotionSwitcher CheckMode failed (code={code})")
    if not (initial and initial.get("name")):
        return {"initial": initial, "attempts": 0, "final": initial, "released": True}

    last_result = initial
    for attempt in range(1, max_attempts + 1):
        rel_code, _ = client.ReleaseMode()
        if rel_code != 0:
            # Continue retrying; some firmware versions return transient RPC codes while stopping.
            pass
        time.sleep(sleep_s)
        code, last_result = client.CheckMode()
        if code == 0 and not (last_result and last_result.get("name")):
            return {
                "initial": initial,
                "attempts": attempt,
                "final": last_result,
                "released": True,
            }

    raise RuntimeError(
        f"MotionSwitcher did not release after {max_attempts} attempts; "
        f"last CheckMode=({code}, {last_result})"
    )


def lowcmd_in_use(seconds: float = 0.5) -> bool:
    """Return True if another process currently publishes rt/lowcmd."""
    from cyclonedds.core import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.core.channel import ChannelFactory
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

    participant = ChannelFactory()._ChannelFactory__participant
    topic = Topic(participant, TOPIC_LOWCMD, LowCmd_)
    qos = Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort)
    reader = DataReader(participant, topic, qos)
    try:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            samples = reader.take(4)
            if samples:
                return True
            time.sleep(0.01)
        return False
    finally:
        del reader


def decode_remote_fast(raw: Any) -> RemoteState:
    """Decode Unitree 40-byte wireless_remote without unnecessary copies."""
    if isinstance(raw, (bytes, bytearray)):
        data = raw
    else:
        data = bytes(int(b) & 0xFF for b in raw[:24])
    if len(data) < 24:
        raise ValueError("wireless_remote must contain at least 24 bytes")
    word = data[2] | (data[3] << 8)
    buttons = frozenset(name for name, bit in REMOTE_BUTTONS.items() if (word >> bit) & 1)
    lx, rx, ry = struct.unpack_from("<3f", data, 4)
    (ly,) = struct.unpack_from("<f", data, 20)
    return RemoteState(buttons, lx, rx, ry, ly)


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector ``v`` from local frame ``q`` to parent frame: q * (0, v) * conj(q)."""
    qv = np.concatenate((np.zeros(np.shape(v)[:-1] + (1,)), v), axis=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]


def pelvis_quat_from_torso_quat(
    torso_quat_wxyz: Any,
    waist_q: tuple[float, float, float] | np.ndarray,
) -> tuple[float, float, float, float] | None:
    """Fast scalar inverse kinematics: torso quaternion + waist (yaw, roll, pitch) -> pelvis wxyz tuple.

    Matches g1.xml / math3d.torso_quat: q_torso = q_pelvis * Rz(wy) * Rx(wr) * Ry(wp).
    Returns None if any input is non-finite or the quaternion norm is degenerate.
    """
    tw, tx, ty, tz = float(torso_quat_wxyz[0]), float(torso_quat_wxyz[1]), float(torso_quat_wxyz[2]), float(torso_quat_wxyz[3])
    wy, wr, wp = float(waist_q[0]), float(waist_q[1]), float(waist_q[2])
    if not (
        math.isfinite(tw)
        and math.isfinite(tx)
        and math.isfinite(ty)
        and math.isfinite(tz)
        and math.isfinite(wy)
        and math.isfinite(wr)
        and math.isfinite(wp)
    ):
        return None
    tnorm = math.sqrt(tw * tw + tx * tx + ty * ty + tz * tz)
    if tnorm < 1e-6:
        return None
    inv_tn = 1.0 / tnorm
    tw *= inv_tn
    tx *= inv_tn
    ty *= inv_tn
    tz *= inv_tn

    cz, sz = math.cos(0.5 * wy), math.sin(0.5 * wy)
    cx, sx = math.cos(0.5 * wr), math.sin(0.5 * wr)
    cy, sy = math.cos(0.5 * wp), math.sin(0.5 * wp)
    # q_p2t = Rz(wy) * Rx(wr) * Ry(wp)
    # First qzx = (cz, 0, 0, sz) * (cx, sx, 0, 0) = (cz*cx, cz*sx, sz*sx, sz*cx)
    z0, z1, z2, z3 = cz * cx, cz * sx, sz * sx, sz * cx
    # Multiply by (cy, 0, sy, 0):
    pw = z0 * cy - z2 * sy
    px = z1 * cy - z3 * sy
    py = z2 * cy + z0 * sy
    pz = z3 * cy + z1 * sy
    # q_pelvis = q_torso * conj(q_p2t) = (tw, tx, ty, tz) * (pw, -px, -py, -pz)
    qw = tw * pw + tx * px + ty * py + tz * pz
    qx = -tw * px + tx * pw - ty * pz + tz * py
    qy = -tw * py + tx * pz + ty * pw - tz * px
    qz = -tw * pz - tx * py + ty * px + tz * pw
    qnorm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qnorm < 1e-6:
        return None
    inv_qn = 1.0 / qnorm
    return (qw * inv_qn, qx * inv_qn, qy * inv_qn, qz * inv_qn)


def pelvis_from_torso_imu(
    torso_quat_wxyz: Any,
    torso_gyro: Any,
    waist_q: np.ndarray,
    waist_dq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact inverse kinematics from G1 torso IMU (±2000 deg/s rt/secondary_imu) + waist encoders
    to pelvis orientation (wxyz) and pelvis body-frame angular velocity (rad/s)."""
    tq = np.asarray(torso_quat_wxyz, dtype=np.float64)
    tw = np.asarray(torso_gyro, dtype=np.float64)
    wq = np.asarray(waist_q, dtype=np.float64)
    wdq = np.asarray(waist_dq, dtype=np.float64)
    if not (np.isfinite(tq).all() and np.isfinite(tw).all() and np.isfinite(wq).all() and np.isfinite(wdq).all()):
        raise ValueError("Non-finite torso IMU or waist encoder input")
    if float(np.linalg.norm(tq)) < 1e-6:
        raise ValueError("Degenerate torso IMU quaternion norm")

    wy, wr, wp = float(wq[0]), float(wq[1]), float(wq[2])
    dwy, dwr, dwp = float(wdq[0]), float(wdq[1]), float(wdq[2])
    q_p2t = quat_mul(
        quat_mul(
            quat_from_axis_angle((0.0, 0.0, 1.0), wy),
            quat_from_axis_angle((1.0, 0.0, 0.0), wr),
        ),
        quat_from_axis_angle((0.0, 1.0, 0.0), wp),
    )
    q_pelvis = quat_normalize(quat_mul(quat_normalize(tq), quat_conj(q_p2t)))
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
    w_pelvis = _quat_rotate(q_p2t, tw) - w_waist_in_pelvis
    return q_pelvis, w_pelvis


def gravity_angle_diff_deg(quat_a: Any, quat_b: Any) -> float:
    """Angle (deg) between the gravity vectors implied by two unit quaternions (yaw-invariant)."""
    ga = quat_rotate_inverse(quat_normalize(np.asarray(quat_a, dtype=np.float64)), np.array([0.0, 0.0, -1.0]))
    gb = quat_rotate_inverse(quat_normalize(np.asarray(quat_b, dtype=np.float64)), np.array([0.0, 0.0, -1.0]))
    return math.degrees(math.acos(float(np.clip(np.dot(ga, gb), -1.0, 1.0))))


def decode_robot_state(msg: Any, stamp: float, *, secondary_imu_msg: Any | None = None) -> RobotState:
    """Decode full 29-DoF RobotState from a unitree_hg LowState_ message.

    When ``secondary_imu_msg`` (rt/secondary_imu, ±2000 deg/s torso IMU) is provided,
    reconstructs unsaturated pelvis orientation and angular velocity via exact 3-DoF
    waist inverse kinematics instead of using the ±500 deg/s pelvis IMU in rt/lowstate.
    """
    motors = msg.motor_state
    q = np.empty(NUM_JOINTS, dtype=np.float64)
    dq = np.empty(NUM_JOINTS, dtype=np.float64)
    temp = np.empty(NUM_JOINTS, dtype=np.float64)
    tau = np.empty(NUM_JOINTS, dtype=np.float64)
    for i in range(NUM_JOINTS):
        m = motors[i]
        q[i] = m.q
        dq[i] = m.dq
        t = m.temperature
        temp[i] = t[0] if t[0] >= t[1] else t[1]
        tau[i] = m.tau_est
    torso_quat_override = None
    torso_gyro = None
    if secondary_imu_msg is not None:
        torso_quat_override = np.array(secondary_imu_msg.quaternion, dtype=np.float64)
        torso_gyro = np.array(secondary_imu_msg.gyroscope, dtype=np.float64)
        pelvis_quat, gyro = pelvis_from_torso_imu(
            torso_quat_override,
            torso_gyro,
            q[WAIST_YAW : WAIST_PITCH + 1],
            dq[WAIST_YAW : WAIST_PITCH + 1],
        )
    else:
        pelvis_quat = np.array(msg.imu_state.quaternion, dtype=np.float64)
        gyro = np.array(msg.imu_state.gyroscope, dtype=np.float64)
    return RobotState(
        pelvis_quat=pelvis_quat,
        gyro=gyro,
        joint_pos=q,
        joint_vel=dq,
        stamp=stamp,
        torso_quat_override=torso_quat_override,
        torso_gyro=torso_gyro,
        motor_temperature=temp,
        motor_tau_est=tau,
    )


class FastG1LowLevel:
    """Low-jitter Unitree SDK2 LowState/LowCmd transport.

    Uses a pure-C CycloneDDS KeepLast(1) BestEffort DataReader polled directly
    by the control loop instead of unitree_sdk2py's 1 kHz Python Listener
    callback + BQueue(10). This completely eliminates the 1 kHz GIL contention
    in CycloneDDS recvMC that otherwise backs up the OS UDP receive buffer by
    ~100 ms under load, while still caching CRC-signed LowCmd packets on hold
    ticks.
    """

    def __init__(self, *, publish: bool = False, use_torso_imu: bool = False) -> None:
        from cyclonedds.core import Policy, Qos
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from unitree_sdk2py.core.channel import ChannelFactory
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.use_torso_imu = bool(use_torso_imu)
        self._raw_msg: Any | None = None
        self._raw_stamp: float = 0.0
        self._sec_msg: Any | None = None
        self._sec_stamp: float = 0.0
        self.mode_machine: int | None = None
        self.state_count: int = 0
        self.secondary_imu_count: int = 0
        self.cmd_count: int = 0

        # Hardware tick-clock lag monitor (detects any hidden OS/DDS receive queue).
        self._hw_tick_origin_ms: float | None = None
        self._wall_origin_s: float | None = None
        self.hw_tick_lag_ms: float = 0.0
        self.max_hw_tick_lag_ms: float = 0.0
        self.last_hw_tick: int = 0

        self._crc = CRC()
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        for i in range(HG_MOTOR_SLOTS):
            m = self._cmd.motor_cmd[i]
            m.mode = MOTOR_ENABLE if i < NUM_JOINTS else 0
            m.q = 0.0
            m.dq = 0.0
            m.kp = 0.0
            m.kd = 0.0
            m.tau = 0.0
        self._last_cmd_obj: MotorCommand | None = None
        self._last_decoded_key: tuple[Any, Any] | None = None
        self._last_decoded_state: RobotState | None = None
        self._last_decoded_remote: RemoteState | None = None

        self._pub = None
        if publish:
            self.enable_publish()

        participant = ChannelFactory()._ChannelFactory__participant
        topic = Topic(participant, TOPIC_LOWSTATE, LowState_)
        qos = Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort)
        self._reader: Any | None = DataReader(participant, topic, qos)
        if self.use_torso_imu:
            sec_topic = Topic(participant, TOPIC_SECONDARY_IMU, IMUState_)
            self._sec_reader: Any | None = DataReader(participant, sec_topic, qos)
        else:
            self._sec_reader = None

    def enable_publish(self) -> None:
        """Open rt/lowcmd publisher (call only after MotionSwitcher release & lowcmd_in_use check)."""
        if self._pub is not None:
            return
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

        pub = ChannelPublisher(TOPIC_LOWCMD, LowCmd_)
        pub.Init()
        self._pub = pub

    def reset_lag_monitor(self) -> None:
        self._hw_tick_origin_ms = None
        self._wall_origin_s = None
        self.hw_tick_lag_ms = 0.0
        self.max_hw_tick_lag_ms = 0.0

    def poll(self) -> tuple[Any | None, float]:
        """Drain the C KeepLast(1) DataReader and keep only the newest valid LowState_."""
        if self._reader is None:
            return self._raw_msg, self._raw_stamp
        samples = self._reader.take(8)
        valid = None
        for s in samples:
            if s is not None and hasattr(s, "motor_state"):
                valid = s
        if valid is not None:
            now = time.monotonic()
            self._raw_msg = valid
            self._raw_stamp = now
            if self.mode_machine is None:
                self.mode_machine = int(valid.mode_machine)
            self.state_count += 1
            tick_val = int(getattr(valid, "tick", 0))
            if tick_val > 0:
                self.last_hw_tick = tick_val
                if self._hw_tick_origin_ms is None:
                    self._hw_tick_origin_ms = float(tick_val)
                    self._wall_origin_s = now
                    self.hw_tick_lag_ms = 0.0
                else:
                    # Handle uint32 wrap safely and re-anchor if clock runs slightly faster.
                    delta_tick = float((tick_val - int(self._hw_tick_origin_ms)) & 0xFFFFFFFF)
                    wall_ms = (now - self._wall_origin_s) * 1e3
                    lag = wall_ms - delta_tick
                    if lag < 0.0:
                        self._hw_tick_origin_ms = float(tick_val)
                        self._wall_origin_s = now
                        lag = 0.0
                    self.hw_tick_lag_ms = lag
                    if lag > self.max_hw_tick_lag_ms:
                        self.max_hw_tick_lag_ms = lag
        if self._sec_reader is not None:
            sec_samples = self._sec_reader.take(8)
            sec_valid = None
            for s in sec_samples:
                if s is not None and hasattr(s, "quaternion"):
                    sec_valid = s
            if sec_valid is not None:
                self._sec_msg = sec_valid
                self._sec_stamp = time.monotonic()
                self.secondary_imu_count += 1
        return self._raw_msg, self._raw_stamp

    def wait_for_state(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while self.mode_machine is None or (self.use_torso_imu and self._sec_msg is None):
            self.poll()
            if self.mode_machine is not None and (not self.use_torso_imu or self._sec_msg is not None):
                return
            if time.monotonic() > deadline:
                if self.mode_machine is None:
                    raise TimeoutError("No rt/lowstate received; check interface/domain")
                raise TimeoutError("No rt/secondary_imu received; check torso IMU topic or omit --use-torso-imu")
            time.sleep(0.005)

    def latest_raw(self) -> tuple[Any | None, float]:
        return self.poll()

    def imu_alignment_deg(self) -> float | None:
        """Startup sanity check: gravity angle diff (deg) between torso->pelvis IK and pelvis IMU."""
        if not self.use_torso_imu or self._raw_msg is None or self._sec_msg is None:
            return None
        motors = self._raw_msg.motor_state
        pq_ik = pelvis_quat_from_torso_quat(
            self._sec_msg.quaternion,
            (motors[WAIST_YAW].q, motors[WAIST_ROLL].q, motors[WAIST_PITCH].q),
        )
        if pq_ik is None:
            return None
        return gravity_angle_diff_deg(pq_ik, self._raw_msg.imu_state.quaternion)

    def latest_secondary_imu_snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Return (raw_pelvis_gyro, raw_torso_gyro, raw_torso_quat) for diagnostics logging."""
        if self._raw_msg is None or self._sec_msg is None:
            return None
        return (
            np.array(self._raw_msg.imu_state.gyroscope, dtype=np.float64),
            np.array(self._sec_msg.gyroscope, dtype=np.float64),
            np.array(self._sec_msg.quaternion, dtype=np.float64),
        )

    def latest_raw_pelvis_imu(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (raw_pelvis_quat, raw_pelvis_gyro) from rt/lowstate.imu_state."""
        if self._raw_msg is None:
            return None
        return (
            np.array(self._raw_msg.imu_state.quaternion, dtype=np.float64),
            np.array(self._raw_msg.imu_state.gyroscope, dtype=np.float64),
        )

    def latest_remote_and_quat(self) -> tuple[Any | None, float, RemoteState | None, tuple[float, float, float, float] | None]:
        """Cheap per-tick read: polls KeepLast(1) and returns (raw_msg, stamp, remote, pelvis_quat_tuple)."""
        msg, low_stamp = self.poll()
        if msg is None:
            return None, 0.0, None, None
        sec = self._sec_msg if self.use_torso_imu else None
        if self.use_torso_imu:
            if sec is None:
                return None, 0.0, None, None
            stamp = low_stamp if low_stamp <= self._sec_stamp else self._sec_stamp
            motors = msg.motor_state
            q_tuple = pelvis_quat_from_torso_quat(
                sec.quaternion,
                (motors[WAIST_YAW].q, motors[WAIST_ROLL].q, motors[WAIST_PITCH].q),
            )
            if q_tuple is None:
                return None, 0.0, None, None
        else:
            stamp = low_stamp
            q = msg.imu_state.quaternion
            q_tuple = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        key = (msg, sec)
        if key == self._last_decoded_key and self._last_decoded_remote is not None:
            return msg, stamp, self._last_decoded_remote, q_tuple
        remote = decode_remote_fast(msg.wireless_remote)
        return msg, stamp, remote, q_tuple

    def decode_full(self, msg: Any, stamp: float) -> tuple[RobotState, RemoteState]:
        """Full 29-joint + IMU + remote decode (called on 50 Hz ticks & mode transitions)."""
        sec = self._sec_msg if self.use_torso_imu else None
        key = (msg, sec)
        if key == self._last_decoded_key and self._last_decoded_state is not None and self._last_decoded_remote is not None:
            return self._last_decoded_state, self._last_decoded_remote
        state = decode_robot_state(msg, stamp, secondary_imu_msg=sec)
        remote = decode_remote_fast(msg.wireless_remote)
        self._last_decoded_key = key
        self._last_decoded_state = state
        self._last_decoded_remote = remote
        return state, remote

    def publish(self, cmd: MotorCommand) -> None:
        if self._pub is None:
            raise RuntimeError("FastG1LowLevel opened read-only (publish=False)")
        if self.mode_machine is None:
            raise RuntimeError("mode_machine unknown before the first rt/lowstate")
        if cmd is not self._last_cmd_obj:
            if not (
                np.isfinite(cmd.q).all()
                and np.isfinite(cmd.dq).all()
                and np.isfinite(cmd.kp).all()
                and np.isfinite(cmd.kd).all()
                and np.isfinite(cmd.tau).all()
            ):
                raise ValueError("Refusing to publish non-finite MotorCommand")
            out = self._cmd
            out.mode_pr = MODE_PR
            out.mode_machine = self.mode_machine
            q, dq, kp, kd, tau = cmd.q, cmd.dq, cmd.kp, cmd.kd, cmd.tau
            for i in range(NUM_JOINTS):
                motor = out.motor_cmd[i]
                motor.mode = MOTOR_ENABLE
                motor.q = float(q[i])
                motor.dq = float(dq[i])
                motor.kp = float(kp[i])
                motor.kd = float(kd[i])
                motor.tau = float(tau[i])
            out.crc = self._crc.Crc(out)
            self._last_cmd_obj = cmd
        self._pub.Write(self._cmd)
        self.cmd_count += 1

    def close(self) -> None:
        try:
            self._reader = None
            self._sec_reader = None
        finally:
            if self._pub is not None:
                self._pub.Close()
