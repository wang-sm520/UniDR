"""Unitree G1 29-DoF hardware facts used by the deployment runtime.

The joint order is the Unitree SDK ``LowCmd``/``LowState`` motor order
(``unitree_hg``), which is also the MJCF actuator order of the UniLab G1 model.
The exported UniDR policies use this order directly, so no index map is needed
(unitree_rl_lab policies need ``joint_ids_map`` because IsaacLab reorders joints).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

G1_29DOF_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
NUM_JOINTS = len(G1_29DOF_JOINT_NAMES)
HG_MOTOR_SLOTS = 35
WAIST_YAW, WAIST_ROLL, WAIST_PITCH = 12, 13, 14
MODE_PR = 0  # ankle pitch/roll (serial) joint convention, as trained
MOTOR_ENABLE = 1

# unitree_rl_lab FixStand gains for G1 29-DoF (deploy/robots/g1_29dof/config/config.yaml).
FIXSTAND_KP = np.array(
    [100, 100, 100, 150, 40, 40] * 2 + [200, 200, 200] + [40] * 14, dtype=np.float64
)
FIXSTAND_KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5, 5, 5] + [10] * 14, dtype=np.float64)
PASSIVE_KD = np.full(NUM_JOINTS, 3.0)

# Bit index of each button in the little-endian 16-bit word wireless_remote[2:4].
REMOTE_BUTTONS = {
    "R1": 0,
    "L1": 1,
    "start": 2,
    "select": 3,
    "R2": 4,
    "L2": 5,
    "F1": 6,
    "F2": 7,
    "A": 8,
    "B": 9,
    "X": 10,
    "Y": 11,
    "up": 12,
    "right": 13,
    "down": 14,
    "left": 15,
}


@dataclass(frozen=True)
class RemoteState:
    """Decoded Unitree wireless remote (``LowState.wireless_remote``, 40 bytes)."""

    buttons: frozenset[str]
    lx: float
    rx: float
    ry: float
    ly: float

    @classmethod
    def decode(cls, raw: bytes | bytearray | list[int]) -> RemoteState:
        data = bytes(bytearray(int(b) & 0xFF for b in raw))
        if len(data) < 24:
            raise ValueError("wireless_remote must contain at least 24 bytes")
        word = data[2] | (data[3] << 8)
        buttons = frozenset(name for name, bit in REMOTE_BUTTONS.items() if word >> bit & 1)
        lx, rx, ry = struct.unpack("<3f", data[4:16])
        (ly,) = struct.unpack("<f", data[20:24])
        return cls(buttons, lx, rx, ry, ly)

    @staticmethod
    def encode(buttons: set[str] | frozenset[str]) -> list[int]:
        """Build a 40-byte payload; used by the simulator to script remote presses."""
        word = 0
        for name in buttons:
            word |= 1 << REMOTE_BUTTONS[name]
        payload = [0] * 40
        payload[2], payload[3] = word & 0xFF, word >> 8
        return payload

    def pressed(self, *names: str) -> bool:
        return all(name in self.buttons for name in names)
