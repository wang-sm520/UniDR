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
)

from .kernels import configure_motion_kernel_runtime, ref_root_ori_future_b_kernel
from .manager_terms import _command

if TYPE_CHECKING:
    from unilab.managers._types import ManagerBasedRlEnv


FUTURE_STEPS = (-8, -4, -2, 0, 1, 2, 3, 4)
HISTORY_LAGS = (0, 1, 2, 3, 4, 8, 16)


def projected_yaw_quat(quat: np.ndarray, x_axis_xy_threshold: float = 0.1) -> np.ndarray:
    """MimicLite heading from projected x, or signed z when x is nearly vertical.

    Input is a unit quaternion in wxyz order. The strict threshold and fallback
    sign match mimic_lite.tasks.transforms.projected_yaw_quat. Keep the standalone
    deployment implementation numerically identical; parity tests cover both.
    """
    w, x, y, z = np.moveaxis(np.asarray(quat, dtype=np.float64), -1, 0)
    x_axis_xy = np.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)), axis=-1)
    x_axis_z = 2.0 * (x * z - w * y)
    z_axis_xy = np.stack((2.0 * (x * z + w * y), 2.0 * (y * z - w * x)), axis=-1)
    fallback = np.where((x_axis_z < 0.0)[..., None], z_axis_xy, -z_axis_xy)
    heading = np.where(
        (np.linalg.norm(x_axis_xy, axis=-1) > x_axis_xy_threshold)[..., None],
        x_axis_xy,
        fallback,
    )
    half_yaw = 0.5 * np.arctan2(heading[..., 1], heading[..., 0])
    zeros = np.zeros_like(half_yaw)
    return np.stack((np.cos(half_yaw), zeros, zeros, np.sin(half_yaw)), axis=-1)


class _FutureReference(ManagerTermBase):
    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.command = _command(env, cfg.params.get("command_name", "motion"))
        # Actor root windows default to pelvis for backward compatibility, and can
        # opt into another tracked body (e.g. torso_link for torso-IMU policies)
        # without changing the critic/reward motion anchor owner.
        body_name = cfg.params.get("body_name", "pelvis")
        if not isinstance(body_name, str) or not body_name:
            raise ValueError("body_name must be a non-empty string")
        if body_name not in self.command.cfg.body_names:
            raise ValueError(
                f"body_name {body_name!r} is not in motion command body_names "
                f"{list(self.command.cfg.body_names)}"
            )
        self._body_name = body_name
        self._root_body_idx = self.command.cfg.body_names.index(body_name)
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
        self._cached_motion: object | None = None
        self._all_frames_table: np.ndarray | None = None

    def _get_all_frames_table(self) -> np.ndarray | None:
        """Build a per-frame clamped future-index table if clips partition [0, T)."""
        motion = self.command.motion
        if motion is self._cached_motion:
            return self._all_frames_table
        self._cached_motion = motion
        offsets = np.asarray(motion.clip_offsets, dtype=np.int64)
        ends = np.asarray(motion.clip_end_frames, dtype=np.int64)
        total = int(motion.joint_pos.shape[0])
        if (
            offsets.ndim == 1
            and ends.ndim == 1
            and offsets.size > 0
            and offsets.size == ends.size
            and offsets[0] == 0
            and ends[-1] == total - 1
            and np.all(ends >= offsets)
            and np.all(offsets[1:] == ends[:-1] + 1)
        ):
            all_t = np.arange(total, dtype=np.int64)
            clip_ids = np.searchsorted(offsets, all_t, side="right") - 1
            self._all_frames_table = np.clip(
                all_t[:, None] + self._steps[None, :],
                offsets[clip_ids, None],
                ends[clip_ids, None],
            )
        else:
            self._all_frames_table = None
        return self._all_frames_table

    def _frames(self) -> np.ndarray:
        table = self._get_all_frames_table()
        if table is not None:
            return table[self.command.time_steps]
        command = self.command
        clip_ids = command.sampler.current_clip_indices
        return np.clip(
            command.time_steps[:, None] + self._steps[None, :],
            command.motion.clip_offsets[clip_ids, None],
            command.motion.clip_end_frames[clip_ids, None],
        )


class ref_joint_pos_future(_FutureReference):
    """Absolute reference joint angles, with windows clamped to the active clip."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._table_motion: object | None = None
        self._joint_pos_table: np.ndarray | None = None

    def _get_table(self) -> np.ndarray | None:
        motion = self.command.motion
        if motion is self._table_motion:
            return self._joint_pos_table
        self._table_motion = motion
        all_frames = self._get_all_frames_table()
        if all_frames is None:
            self._joint_pos_table = None
        else:
            self._joint_pos_table = np.ascontiguousarray(
                motion.joint_pos[all_frames].reshape(all_frames.shape[0], -1)
            )
        return self._joint_pos_table

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "motion",
        future_steps: tuple[int, ...] | list[int] = FUTURE_STEPS,
    ) -> np.ndarray:
        del env, command_name, future_steps
        table = self._get_table()
        if table is not None:
            return table[self.command.time_steps]
        return self.command.motion.joint_pos[self._frames()].reshape(self.num_envs, -1)


class ref_root_ori_future_b(_FutureReference):
    """Reference root-body orientation in the current robot body frame.

    Matches motion_anchor_ori_b: [R00, R01, R10, R11, R20, R21], the first
    two matrix columns flattened by rows. MimicLite's first-two-rows layout is
    deliberately not used because existing UniLab deployment uses columns.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._table_motion: object | None = None
        self._ref_quat_table: np.ndarray | None = None
        configure_motion_kernel_runtime()

    def _get_ref_quats(self) -> np.ndarray | None:
        motion = self.command.motion
        if motion is self._table_motion:
            return self._ref_quat_table
        self._table_motion = motion
        all_frames = self._get_all_frames_table()
        if all_frames is None:
            self._ref_quat_table = None
        else:
            self._ref_quat_table = np.ascontiguousarray(
                motion.body_quat_w[all_frames, self._root_body_idx]
            )
        return self._ref_quat_table

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "motion",
        future_steps: tuple[int, ...] | list[int] = FUTURE_STEPS,
        body_name: str = "pelvis",
    ) -> np.ndarray:
        del env, command_name, future_steps
        if body_name != self._body_name:
            raise ValueError(
                f"ref_root_ori_future_b was bound to body_name {self._body_name!r}, got {body_name!r}"
            )
        command = self.command
        ref_table = self._get_ref_quats()
        if ref_table is not None:
            robot_quats = command.robot_body_quat_w
            out = np.empty(
                (self.num_envs, ref_table.shape[1] * 6),
                dtype=np.result_type(ref_table.dtype, robot_quats.dtype),
            )
            ref_root_ori_future_b_kernel(
                command.time_steps,
                ref_table,
                robot_quats,
                self._root_body_idx,
                out,
            )
            return out
        reference = command.motion.body_quat_w[self._frames(), self._root_body_idx]
        robot_body = command.robot_body_quat_w[:, self._root_body_idx]
        robot_inverse = np_quat_conjugate_batched(robot_body)[:, None, :]
        relative = np_quat_mul_batched(robot_inverse, reference)
        return np_matrix_first_two_cols_from_quat(relative).reshape(self.num_envs, -1)


class ref_root_pos_future_local(_FutureReference):
    """Reference xy relative to t, absolute height, in the projected reference yaw."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._table_motion: object | None = None
        self._pos_table: np.ndarray | None = None

    def _get_table(self) -> np.ndarray | None:
        motion = self.command.motion
        if motion is self._table_motion:
            return self._pos_table
        self._table_motion = motion
        all_frames = self._get_all_frames_table()
        if all_frames is None:
            self._pos_table = None
        else:
            body = self._root_body_idx
            current_pos = motion.body_pos_w[:, body].copy()
            current_pos[:, 2] = 0.0
            current_yaw = projected_yaw_quat(motion.body_quat_w[:, body])
            displacement = motion.body_pos_w[all_frames, body] - current_pos[:, None, :]
            local = np_quat_apply_inverse_batched(current_yaw[:, None, :], displacement)
            self._pos_table = np.ascontiguousarray(
                local.reshape(all_frames.shape[0], -1), dtype=np.float32
            )
        return self._pos_table

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "motion",
        future_steps: tuple[int, ...] | list[int] = FUTURE_STEPS,
        body_name: str = "pelvis",
    ) -> np.ndarray:
        del env, command_name, future_steps
        if body_name != self._body_name:
            raise ValueError(
                f"ref_root_pos_future_local was bound to body_name {self._body_name!r}, got {body_name!r}"
            )
        table = self._get_table()
        if table is not None:
            return table[self.command.time_steps]
        command = self.command
        motion = command.motion
        body = self._root_body_idx
        current_pos = motion.body_pos_w[command.time_steps, body].copy()
        current_pos[:, 2] = 0.0
        current_yaw = projected_yaw_quat(motion.body_quat_w[command.time_steps, body])
        displacement = motion.body_pos_w[self._frames(), body] - current_pos[:, None, :]
        local = np_quat_apply_inverse_batched(current_yaw[:, None, :], displacement)
        # Heading projection uses float64 in both independent implementations.
        # Preserve the environment/IPC float32 observation contract at this seam.
        return local.reshape(self.num_envs, -1).astype(np.float32, copy=False)
