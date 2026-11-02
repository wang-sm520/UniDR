"""unitree_rl_lab G1 29-DoF velocity policy (``deploy/robots/g1_29dof/config/policy/velocity``).

Reproduces unitree_rl_lab's C++ deploy semantics so the same exported policy can stand/walk
inside this runtime and hand over to a motion policy without leaving low-level control:

* policy joint order is IsaacLab's; ``joint_ids_map[i]`` is the SDK motor of policy joint i;
* each observation term keeps ``history_length`` frames, oldest first, concatenated term by
  term (``use_gym_history`` false); on reset every slot is filled with the current frame and
  the last action is zero;
* terms are clipped then scaled; joint targets are ``scale * action + offset`` (policy order);
* ``stiffness``/``damping`` are listed in SDK motor order.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import yaml

from .g1 import NUM_JOINTS
from .math3d import quat_normalize, quat_rotate_inverse
from .observation import RobotState

SUPPORTED_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
)


class LocomotionPolicy:
    def __init__(self, policy_dir: str | Path, command=(0.0, 0.0, 0.0)):
        import onnxruntime as ort

        root = Path(policy_dir)
        cfg = yaml.safe_load((root / "params" / "deploy.yaml").read_text())
        self.ids = np.asarray(cfg["joint_ids_map"], dtype=int)
        if sorted(self.ids.tolist()) != list(range(NUM_JOINTS)):
            raise ValueError("joint_ids_map must be a permutation of the 29 SDK motors")
        self.default = np.asarray(cfg["default_joint_pos"], dtype=np.float64)
        action = cfg["actions"]["JointPositionAction"]
        if action.get("clip") is not None or action.get("joint_ids") is not None:
            raise ValueError("Unsupported velocity action options")
        self.scale = np.asarray(action["scale"], dtype=np.float64)
        self.offset = np.asarray(action.get("offset") or self.default, dtype=np.float64)
        self.kp = np.asarray(cfg["stiffness"], dtype=np.float64)  # SDK order
        self.kd = np.asarray(cfg["damping"], dtype=np.float64)
        self.control_dt = float(cfg["step_dt"])
        ranges = cfg["commands"]["base_velocity"]["ranges"]
        lo = np.array([ranges["lin_vel_x"][0], ranges["lin_vel_y"][0], ranges["ang_vel_z"][0]])
        hi = np.array([ranges["lin_vel_x"][1], ranges["lin_vel_y"][1], ranges["ang_vel_z"][1]])
        self.command = np.clip(np.asarray(command, dtype=np.float64), lo, hi)
        self.terms = []
        for name, term in cfg["observations"].items():
            if name in ("scale_first", "use_gym_history"):
                if term:
                    raise ValueError(f"Unsupported observation option {name}")
                continue
            if name not in SUPPORTED_TERMS:
                raise ValueError(f"Unsupported velocity observation {name}")
            scale = np.asarray(term["scale"], dtype=np.float64) if term.get("scale") else None
            clip = term.get("clip")
            self.terms.append((name, int(term.get("history_length", 1)), scale, clip))
        for array in (self.default, self.scale, self.offset, self.kp, self.kd):
            if array.shape != (NUM_JOINTS,):
                raise ValueError("velocity deploy.yaml arrays must have 29 entries")
        self._session = ort.InferenceSession(
            str(root / "exported" / "policy.onnx"), providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self._dim = int(self._session.get_inputs()[0].shape[1])
        self._history: list[deque] = []
        self.last_action = np.zeros(NUM_JOINTS)
        self.target_sdk = np.zeros(NUM_JOINTS)

    def _frame(self, name: str, state: RobotState) -> np.ndarray:
        q_policy = np.asarray(state.joint_pos)[self.ids]
        dq_policy = np.asarray(state.joint_vel)[self.ids]
        if name == "base_ang_vel":
            return np.asarray(state.gyro, dtype=np.float64)
        if name == "projected_gravity":
            return quat_rotate_inverse(
                quat_normalize(state.pelvis_quat), np.array([0.0, 0.0, -1.0])
            )
        if name == "velocity_commands":
            return self.command.copy()
        if name == "joint_pos_rel":
            return q_policy - self.default
        if name == "joint_vel_rel":
            return dq_policy
        return self.last_action.copy()

    def _processed(self, name: str, state: RobotState, scale, clip) -> np.ndarray:
        value = self._frame(name, state)
        if clip is not None:
            value = np.clip(value, clip[0], clip[1])
        return value * scale if scale is not None else value

    def reset(self, state: RobotState) -> None:
        self.last_action = np.zeros(NUM_JOINTS)
        self._history = []
        for name, length, scale, clip in self.terms:
            frame = self._processed(name, state, scale, clip)
            self._history.append(deque([frame] * length, maxlen=length))

    def step(self, state: RobotState) -> np.ndarray:
        """One 50 Hz step; returns joint targets in SDK motor order."""
        for (name, _, scale, clip), buf in zip(self.terms, self._history):
            buf.append(self._processed(name, state, scale, clip))
        obs = np.concatenate([np.concatenate(list(buf)) for buf in self._history]).astype(
            np.float32
        )
        if obs.shape != (self._dim,):
            raise ValueError(
                f"velocity observation has {obs.size} values, policy expects {self._dim}"
            )
        (action,) = self._session.run(None, {self._input: obs[None]})
        action = np.asarray(action, dtype=np.float64).reshape(NUM_JOINTS)
        if not np.isfinite(action).all():
            raise FloatingPointError("locomotion policy produced non-finite actions")
        self.last_action = action
        target_policy = self.scale * action + self.offset
        self.target_sdk = np.empty(NUM_JOINTS)
        self.target_sdk[self.ids] = target_policy
        return self.target_sdk.copy()
