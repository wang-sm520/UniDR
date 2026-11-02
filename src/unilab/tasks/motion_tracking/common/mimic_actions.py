"""Opt-in MimicLite action delay and smoothing, expressed in physics substeps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .manager_terms import MotionJointPositionAction, MotionJointPositionActionCfg

if TYPE_CHECKING:
    from unilab.managers._types import ManagerBasedRlEnv


@dataclass(kw_only=True)
class MimicJointPositionActionCfg(MotionJointPositionActionCfg):
    """Per-episode integer substep delay and per-substep raw-action low-pass filter."""

    min_delay: int = 0
    max_delay: int = 0
    alpha_range: tuple[float, float] = (1.0, 1.0)

    def build(self, env: ManagerBasedRlEnv) -> MimicJointPositionAction:
        return MimicJointPositionAction(self, env)


class MimicJointPositionAction(MotionJointPositionAction):
    """Reproduce MimicLite JointPosition without backend-specific callbacks.

    Raw action history is newest first, filled with zeros at reset. Each physics
    substep selects the delayed raw command and updates ``applied += alpha *
    (delayed - applied)`` before applying the unchanged motion target transform.
    """

    cfg: MimicJointPositionActionCfg  # pyright: ignore[reportIncompatibleVariableOverride]
    requires_substep_action_updates = True

    def __init__(self, cfg: MimicJointPositionActionCfg, env: ManagerBasedRlEnv):
        for name in ("min_delay", "max_delay"):
            value = getattr(cfg, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if cfg.min_delay > cfg.max_delay:
            raise ValueError("min_delay must not exceed max_delay")
        alpha = np.asarray(cfg.alpha_range, dtype=np.float64)
        if alpha.shape != (2,) or not np.isfinite(alpha).all() or not 0 < alpha[0] <= alpha[1] <= 1:
            raise ValueError("alpha_range must satisfy 0 < low <= high <= 1")
        if cfg.simulate_action_latency:
            raise ValueError("Mimic delay cannot be combined with simulate_action_latency")
        if cfg.clip is not None:
            raise ValueError("MimicJointPositionAction requires unclipped targets (clip=None)")
        super().__init__(cfg, env)
        self._decimation = round(env.step_dt / env.physics_dt)
        if self._decimation < 1:
            raise ValueError("Mimic action requires at least one physics substep")
        # Include the current sample plus every possible delayed control step.
        # For the requested 1..3-substep range this is MimicLite's three samples.
        length = max((cfg.max_delay + self._decimation - 1) // self._decimation + 1, 3)
        self._action_history = np.zeros(
            (self.num_envs, length, self.action_dim), dtype=self._raw_actions.dtype
        )
        self.applied_action = np.zeros_like(self._raw_actions)
        self.delay = np.zeros((self.num_envs, 1), dtype=np.int32)
        self.alpha = np.ones((self.num_envs, 1), dtype=self._raw_actions.dtype)
        self._env_ids = np.arange(self.num_envs)
        self._substep = 0

    def reset(self, env_ids: np.ndarray | slice | None = None) -> None:
        super().reset(env_ids)
        ids = self._env_ids if env_ids is None else self._env_ids[env_ids]
        self._action_history[ids] = 0
        self.applied_action[ids] = 0
        self.delay[ids] = self._env.rng.integers(
            self.cfg.min_delay, self.cfg.max_delay + 1, (len(ids), 1)
        )
        self.alpha[ids] = self._env.rng.uniform(*self.cfg.alpha_range, (len(ids), 1))

    def process_actions(self, actions: np.ndarray) -> None:
        super().process_actions(actions)
        self._action_history[:, 1:] = self._action_history[:, :-1].copy()
        self._action_history[:, 0] = self._raw_actions
        self._substep = 0

    def apply_actions(self) -> None:
        lag = (self.delay[:, 0] - self._substep + self._decimation - 1) // self._decimation
        lag = np.clip(lag, 0, self._action_history.shape[1] - 1)
        delayed = self._action_history[self._env_ids, lag]
        self.applied_action += self.alpha * (delayed - self.applied_action)
        np.multiply(self.applied_action, self._scale, out=self._processed_actions)
        np.add(self._processed_actions, self._offset, out=self._processed_actions)
        super().apply_actions()
        self._substep += 1
