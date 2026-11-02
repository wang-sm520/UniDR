"""Deployable future-reference observations for the opt-in mimic profile.

Windows flatten step first, then all components of that step. History is owned
by ObservationManager's history_lags pipeline, so partial resets never advance
other environments and stored sensor noise is not drawn again on retrieval.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from unilab.managers import ManagerTermBase, ManagerTermBaseCfg
from unilab.utils.rotation import (
    np_matrix_first_two_cols_from_quat,
    np_quat_apply_inverse_batched,
    np_quat_conjugate_batched,
    np_quat_mul_batched,
    np_yaw_quat,
)

from .manager_terms import _command

if TYPE_CHECKING:
    from unilab.managers._types import ManagerBasedRlEnv


FUTURE_STEPS = (-8, -4, -2, 0, 1, 2, 3, 4)
HISTORY_LAGS = (0, 1, 2, 3, 4, 8, 16)


class _FutureReference(ManagerTermBase):
    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.command = _command(env, cfg.params.get("command_name", "motion"))
        # The critic/rewards may keep torso_link as their motion anchor. Actor
        # root windows are explicitly pelvis-based and do not change that owner.
        self._root_body_idx = self.command.cfg.body_names.index("pelvis")
        steps = cfg.params.get("future_steps", FUTURE_STEPS)
        if (
            not isinstance(steps, (tuple, list))
            or not steps
            or any(isinstance(step, bool) or not isinstance(step, int) for step in steps)
        ):
            raise ValueError("future_steps must be a non-empty sequence of integer control steps")
        if not np.isclose(self.command.motion.fps * env.step_dt, 1.0):
            raise ValueError(
                "Future-reference observations require one motion frame per control step"
            )
        self._steps = np.asarray(steps, dtype=np.int64)

    def _frames(self) -> np.ndarray:
        command = self.command
        clip_ids = command.sampler.current_clip_indices
        return np.clip(
            command.time_steps[:, None] + self._steps[None, :],
            command.motion.clip_offsets[clip_ids, None],
            command.motion.clip_end_frames[clip_ids, None],
        )


class ref_joint_pos_future(_FutureReference):
    """Absolute reference joint angles, with windows clamped to the active clip."""

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "motion",
        future_steps: tuple[int, ...] | list[int] = FUTURE_STEPS,
    ) -> np.ndarray:
        del env, command_name, future_steps
        return self.command.motion.joint_pos[self._frames()].reshape(self.num_envs, -1)


class ref_root_ori_future_b(_FutureReference):
    """Reference pelvis orientation in the current robot pelvis frame.

    Matches motion_anchor_ori_b: [R00, R01, R10, R11, R20, R21], the first
    two matrix columns flattened by rows. MimicLite's first-two-rows layout is
    deliberately not used because existing UniLab deployment uses columns.
    """

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "motion",
        future_steps: tuple[int, ...] | list[int] = FUTURE_STEPS,
    ) -> np.ndarray:
        del env, command_name, future_steps
        command = self.command
        reference = command.motion.body_quat_w[self._frames(), self._root_body_idx]
        robot_pelvis = command.robot_body_quat_w[:, self._root_body_idx]
        robot_inverse = np_quat_conjugate_batched(robot_pelvis)[:, None, :]
        relative = np_quat_mul_batched(robot_inverse, reference)
        return np_matrix_first_two_cols_from_quat(relative).reshape(self.num_envs, -1)


class ref_root_pos_future_local(_FutureReference):
    """Reference displacement from t, expressed in the reference t pelvis yaw frame."""

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "motion",
        future_steps: tuple[int, ...] | list[int] = FUTURE_STEPS,
    ) -> np.ndarray:
        del env, command_name, future_steps
        command = self.command
        motion = command.motion
        pelvis = self._root_body_idx
        current_pos = motion.body_pos_w[command.time_steps, pelvis]
        current_yaw = np_yaw_quat(motion.body_quat_w[command.time_steps, pelvis])
        displacement = motion.body_pos_w[self._frames(), pelvis] - current_pos[:, None, :]
        local = np_quat_apply_inverse_batched(current_yaw[:, None, :], displacement)
        return local.reshape(self.num_envs, -1)
