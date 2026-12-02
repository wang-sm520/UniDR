"""Unitree SDK2 (DDS, ``unitree_hg``) low-level I/O for the G1.

Hardware: domain 0 on the robot network interface (e.g. ``enp3s0``); the official app's
motion control must be released first. Simulation (``bridge.py``): domain 1 on ``lo``.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from .controller import MotorCommand
from .g1 import HG_MOTOR_SLOTS, MODE_PR, MOTOR_ENABLE, NUM_JOINTS, RemoteState
from .observation import RobotState

TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_SECONDARY_IMU = "rt/secondary_imu"


def init_channels(domain_id: int, interface: str | None) -> None:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    if interface:
        ChannelFactoryInitialize(domain_id, interface)
    else:
        ChannelFactoryInitialize(domain_id)


def lowcmd_in_use(seconds: float = 0.5) -> bool:
    """True if another process already publishes rt/lowcmd (two writers fight the motors)."""
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

    seen = threading.Event()
    sub = ChannelSubscriber(TOPIC_LOWCMD, LowCmd_)
    sub.Init(lambda _msg: seen.set(), 1)
    seen.wait(seconds)
    sub.Close()
    return seen.is_set()


def release_motion_mode(timeout: float = 5.0) -> None:
    """Release the robot's built-in locomotion service (hardware only)."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    client = MotionSwitcherClient()
    client.SetTimeout(timeout)
    client.Init()
    _, result = client.CheckMode()
    while result and result.get("name"):
        client.ReleaseMode()
        time.sleep(1.0)
        _, result = client.CheckMode()


class G1LowLevel:
    def __init__(self, *, publish: bool = True) -> None:
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self._lock = threading.Lock()
        self._state: RobotState | None = None
        self._remote: RemoteState | None = None
        self.mode_machine: int | None = None
        self.state_count = 0
        self._crc = CRC()
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        self._pub = None
        if publish:
            self._pub = ChannelPublisher(TOPIC_LOWCMD, LowCmd_)
            self._pub.Init()
        self._sub = ChannelSubscriber(TOPIC_LOWSTATE, LowState_)
        self._sub.Init(self._on_state, 10)

    def _on_state(self, msg) -> None:
        now = time.monotonic()
        motors = msg.motor_state
        state = RobotState(
            pelvis_quat=np.array(msg.imu_state.quaternion, dtype=np.float64),
            gyro=np.array(msg.imu_state.gyroscope, dtype=np.float64),
            joint_pos=np.array([motors[i].q for i in range(NUM_JOINTS)], dtype=np.float64),
            joint_vel=np.array([motors[i].dq for i in range(NUM_JOINTS)], dtype=np.float64),
            stamp=now,
            motor_temperature=np.array(
                [max(motors[i].temperature) for i in range(NUM_JOINTS)], dtype=np.float64
            ),
            motor_tau_est=np.array(
                [motors[i].tau_est for i in range(NUM_JOINTS)], dtype=np.float64
            ),
        )
        remote = RemoteState.decode(msg.wireless_remote)
        with self._lock:
            self._state, self._remote = state, remote
            if self.mode_machine is None:
                self.mode_machine = int(msg.mode_machine)
            self.state_count += 1

    def wait_for_state(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while self.mode_machine is None:
            if time.monotonic() > deadline:
                raise TimeoutError("No rt/lowstate received; check interface/domain")
            time.sleep(0.01)

    def latest(self) -> tuple[RobotState | None, RemoteState | None]:
        with self._lock:
            return self._state, self._remote

    def publish(self, cmd: MotorCommand) -> None:
        if self._pub is None:
            raise RuntimeError("opened read-only")
        if self.mode_machine is None:
            raise RuntimeError("mode_machine unknown before the first rt/lowstate")
        out = self._cmd
        out.mode_pr = MODE_PR
        out.mode_machine = self.mode_machine
        for i in range(HG_MOTOR_SLOTS):
            motor = out.motor_cmd[i]
            if i < NUM_JOINTS:
                motor.mode = MOTOR_ENABLE
                motor.q = float(cmd.q[i])
                motor.dq = float(cmd.dq[i])
                motor.kp = float(cmd.kp[i])
                motor.kd = float(cmd.kd[i])
                motor.tau = float(cmd.tau[i])
            else:
                motor.mode, motor.q, motor.dq, motor.kp, motor.kd, motor.tau = (
                    0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
        out.crc = self._crc.Crc(out)
        self._pub.Write(out)

    def close(self) -> None:
        self._sub.Close()
        if self._pub is not None:
            self._pub.Close()
