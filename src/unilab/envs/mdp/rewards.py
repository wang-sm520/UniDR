# Derived from mujocolab/mjlab v1.6.0 (0fb8a681),
# src/mjlab/envs/mdp/rewards.py and src/mjlab/tasks/velocity/mdp/rewards.py.
# Copyright 2025, The mjlab Developers.
# Modified by UniLab for NumPy and the base-owned entity facade; Apache-2.0.
"""Community-style reward terms for the NumPy manager runtime."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np

from unilab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.utils.rotation import np_quat_apply_inverse

if TYPE_CHECKING:
    from unilab.base.entity import Entity
    from unilab.managers._types import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _positive_std(term_name: str, std: float) -> float:
    if isinstance(std, bool) or not isinstance(std, (int, float, np.number)):
        raise TypeError(f"{term_name} std must be a real number")
    value = float(std)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{term_name} std must be finite and positive")
    return value


def _nonnegative_threshold(term_name: str, name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{term_name} {name} must be a real number")
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{term_name} {name} must be finite and non-negative")
    return result


def _resolve_matching_joint_values(
    term_name: str,
    param: str,
    data: object,
    joint_names: list[str],
    *,
    validator,
) -> np.ndarray:
    """Resolve a ``{regex: value}`` mapping into one validated float per joint name.

    Mirrors mjlab ``resolve_matching_names_values`` with ``preserve_order=False``:
    full-regex matching, every pattern must match at least one joint, and every
    joint must match exactly one pattern.
    """
    if not isinstance(data, dict) or not data:
        raise TypeError(f"{term_name} {param} must be a non-empty dict of regex patterns to values")
    values: list[float] = []
    matched_patterns: set[str] = set()
    for name in joint_names:
        matches: list[float] = []
        for pattern, raw_val in data.items():
            if not isinstance(pattern, str):
                raise TypeError(f"{term_name} {param} keys must be regex strings")
            try:
                matched = re.fullmatch(pattern, name) is not None
            except re.error as exc:
                raise ValueError(f"{term_name} {param} invalid regex {pattern!r}: {exc}") from exc
            if matched:
                matches.append(validator(f"{term_name} {param}[{pattern!r}]", raw_val))
                matched_patterns.add(pattern)
        if len(matches) != 1:
            raise ValueError(
                f"{term_name} {param} must match joint '{name}' exactly once, "
                f"got {len(matches)} matches"
            )
        values.append(matches[0])
    unmatched = [pattern for pattern in data if pattern not in matched_patterns]
    if unmatched:
        raise ValueError(f"{term_name} {param} patterns matched no joints: {unmatched}")
    return np.asarray(values, dtype=np.float64)


def _resolve_std_dict(
    term_name: str, param: str, data: object, joint_names: list[str]
) -> np.ndarray:
    """Resolve a ``{regex: std}`` mapping into one positive std per joint name."""
    return _resolve_matching_joint_values(
        term_name, param, data, joint_names, validator=_positive_std
    )


def _resolve_scalar_or_joint_dict(
    term_name: str,
    param: str,
    data: object,
    joint_names: list[str],
    *,
    validator,
) -> np.ndarray:
    """Resolve either a broadcast scalar or a ``{regex: value}`` mapping per joint."""
    if not isinstance(data, bool) and isinstance(data, (int, float, np.number)):
        val = validator(f"{term_name} {param}", data)
        return np.full(len(joint_names), val, dtype=np.float64)
    return _resolve_matching_joint_values(
        term_name, param, data, joint_names, validator=validator
    )


def _command(env: ManagerBasedRlEnv, command_name: str) -> np.ndarray:
    try:
        command = env.command_manager.get_command(command_name)
    except KeyError as exc:
        raise KeyError(f"Command term '{command_name}' not found") from exc
    if command is None:
        raise KeyError(f"Command term '{command_name}' not found")
    return command


def is_alive(env: ManagerBasedRlEnv) -> np.ndarray:
    """Reward environments that have not reached a non-timeout termination."""
    return np.logical_not(env.termination_manager.terminated).astype(np.float32, copy=False)


def is_terminated(env: ManagerBasedRlEnv) -> np.ndarray:
    """Return one for non-timeout terminations."""
    return env.termination_manager.terminated.astype(np.float32, copy=False)


def root_height(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> np.ndarray:
    """Return the world-frame root height as a scalar reward or metric term."""
    asset = cast("Entity", env.scene[asset_cfg.name])
    return np.asarray(asset.data.root_link_pos_w[:, 2])


def joint_vel_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> np.ndarray:
    """Penalize selected joint velocities with an L2-squared kernel."""
    asset = cast("Entity", env.scene[asset_cfg.name])
    return np.sum(np.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), axis=1)


def action_rate_l2(env: ManagerBasedRlEnv) -> np.ndarray:
    """Penalize the first difference of raw policy actions."""
    delta = env.action_manager.action - env.action_manager.prev_action
    return np.sum(np.square(delta), axis=1)


def action_acc_l2(env: ManagerBasedRlEnv) -> np.ndarray:
    """Penalize the second difference of raw policy actions."""
    action_acc = (
        env.action_manager.action
        - 2.0 * env.action_manager.prev_action
        + env.action_manager.prev_prev_action
    )
    return np.sum(np.square(action_acc), axis=1)


def flat_orientation_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> np.ndarray:
    """Penalize non-flat base orientation."""
    asset = cast("Entity", env.scene[asset_cfg.name])
    return np.sum(np.square(asset.data.projected_gravity_b[:, :2]), axis=1)


def upright(
    env: ManagerBasedRlEnv,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> np.ndarray:
    """Gaussian reward for keeping one selected body upright (mjlab ``upright``).

    The reward is ``exp(-||pg_xy||^2 / std^2)`` where ``pg`` is the world
    gravity vector expressed in the selected body's link frame.  Flat-ground
    form only: mjlab's optional terrain-normal sensors are not ported.
    """
    scale = _positive_std("upright", std)
    asset = cast("Entity", env.scene[asset_cfg.name])
    body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
    if body_quat_w.shape != (env.num_envs, 1, 4):
        raise ValueError(
            f"upright requires exactly one body; received state shape {body_quat_w.shape}"
        )
    gravity = np.asarray(asset.data.gravity_vec_w)
    projected_gravity_b = np_quat_apply_inverse(body_quat_w[:, 0, :], gravity)
    xy_squared = np.sum(np.square(projected_gravity_b[:, :2]), axis=1)
    return np.exp(-xy_squared / scale**2)


def track_linear_velocity(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> np.ndarray:
    """Reward commanded base linear velocity, assuming commanded z is zero."""
    scale = _positive_std("track_linear_velocity", std)
    asset = cast("Entity", env.scene[asset_cfg.name])
    command = _command(env, command_name)
    actual = asset.data.root_link_lin_vel_b
    xy_error = np.sum(np.square(command[:, :2] - actual[:, :2]), axis=1)
    z_error = np.square(actual[:, 2])
    return np.exp(-(xy_error + z_error) / scale**2)


def track_angular_velocity(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> np.ndarray:
    """Reward commanded yaw rate while keeping roll/pitch rates near zero."""
    scale = _positive_std("track_angular_velocity", std)
    asset = cast("Entity", env.scene[asset_cfg.name])
    command = _command(env, command_name)
    actual = asset.data.root_link_ang_vel_b
    z_error = np.square(command[:, 2] - actual[:, 2])
    xy_error = np.sum(np.square(actual[:, :2]), axis=1)
    return np.exp(-(z_error + xy_error) / scale**2)


def body_angular_velocity_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> np.ndarray:
    """Penalize roll/pitch angular velocity of one selected body."""
    asset = cast("Entity", env.scene[asset_cfg.name])
    ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
    if ang_vel.shape != (env.num_envs, 1, 3):
        raise ValueError(
            "body_angular_velocity_penalty requires exactly one body; "
            f"received state shape {ang_vel.shape}"
        )
    return np.sum(np.square(ang_vel[:, 0, :2]), axis=1)


def joint_pos_limits(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> np.ndarray:
    """Penalize joint positions if they cross the soft limits."""
    asset = cast("Entity", env.scene[asset_cfg.name])
    limits = np.asarray(asset.data.soft_joint_pos_limits)[asset_cfg.joint_ids]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    out_of_limits = -np.clip(joint_pos - limits[:, 0], min=None, max=0.0)
    out_of_limits += np.clip(joint_pos - limits[:, 1], min=0.0, max=None)
    return np.sum(out_of_limits, axis=1)


def _selected_joint_names(asset: Entity, asset_cfg: SceneEntityCfg) -> list[str]:
    if asset_cfg.joint_names is None:
        return list(asset.joint_names)
    if isinstance(asset_cfg.joint_names, str):
        return [asset_cfg.joint_names]
    return list(asset_cfg.joint_names)


class posture(ManagerTermBase):
    """Penalize joint deviation from default pose with a per-joint-std Gaussian kernel.

    ``params["std"]`` maps joint-name regexes to per-joint standard deviations;
    the reward is ``exp(-mean(error^2 / std^2))`` over the selected joints.
    """

    _allowed_params: ClassVar[frozenset[str]] = frozenset({"std", "asset_cfg"})

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        unexpected = set(cfg.params) - self._allowed_params
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
        if not isinstance(asset_cfg, SceneEntityCfg):
            raise TypeError(f"{self.name} asset_cfg must be a SceneEntityCfg")
        asset = cast("Entity", env.scene[asset_cfg.name])
        self._asset_cfg = asset_cfg
        self._std = _resolve_std_dict(
            self.name, "std", cfg.params.get("std"), _selected_joint_names(asset, asset_cfg)
        )
        self._default_joint_pos = np.asarray(asset.data.default_joint_pos)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> np.ndarray:
        del params
        asset = cast("Entity", env.scene[self._asset_cfg.name])
        current = asset.data.joint_pos[:, self._asset_cfg.joint_ids]
        desired = self._default_joint_pos[:, self._asset_cfg.joint_ids]
        error_squared = np.square(current - desired)
        return np.exp(-np.mean(error_squared / np.square(self._std), axis=1))


class variable_posture(ManagerTermBase):
    """``posture`` with speed-dependent tolerance: standing/walking/running std maps.

    The per-joint std is selected from ``std_standing`` / ``std_walking`` /
    ``std_running`` by the total command speed (planar norm plus yaw magnitude)
    against ``walking_threshold`` and ``running_threshold``.
    """

    _allowed_params: ClassVar[frozenset[str]] = frozenset(
        {
            "std_standing",
            "std_walking",
            "std_running",
            "asset_cfg",
            "command_name",
            "walking_threshold",
            "running_threshold",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        unexpected = set(cfg.params) - self._allowed_params
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
        if not isinstance(asset_cfg, SceneEntityCfg):
            raise TypeError(f"{self.name} asset_cfg must be a SceneEntityCfg")
        asset = cast("Entity", env.scene[asset_cfg.name])
        joint_names = _selected_joint_names(asset, asset_cfg)
        self._asset_cfg = asset_cfg
        self._std_standing = _resolve_std_dict(
            self.name, "std_standing", cfg.params.get("std_standing"), joint_names
        )
        self._std_walking = _resolve_std_dict(
            self.name, "std_walking", cfg.params.get("std_walking"), joint_names
        )
        self._std_running = _resolve_std_dict(
            self.name, "std_running", cfg.params.get("std_running"), joint_names
        )
        command_name = cfg.params.get("command_name")
        if not isinstance(command_name, str) or not command_name:
            raise ValueError(f"{self.name} command_name must be a non-empty string")
        self._command_name = command_name
        self._walking_threshold = _nonnegative_threshold(
            self.name, "walking_threshold", cfg.params.get("walking_threshold", 0.5)
        )
        self._running_threshold = _nonnegative_threshold(
            self.name, "running_threshold", cfg.params.get("running_threshold", 1.5)
        )
        if self._walking_threshold >= self._running_threshold:
            raise ValueError(
                f"{self.name} walking_threshold must be below running_threshold, got "
                f"{self._walking_threshold} >= {self._running_threshold}"
            )
        self._default_joint_pos = np.asarray(asset.data.default_joint_pos)

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> np.ndarray:
        del params
        asset = cast("Entity", env.scene[self._asset_cfg.name])
        command = _command(env, self._command_name)
        linear_speed = np.linalg.norm(command[:, :2], axis=1)
        total_speed = linear_speed + np.abs(command[:, 2])
        standing = total_speed < self._walking_threshold
        running = total_speed >= self._running_threshold
        walking = ~(standing | running)
        std = (
            self._std_standing[None, :] * standing[:, None]
            + self._std_walking[None, :] * walking[:, None]
            + self._std_running[None, :] * running[:, None]
        )
        current = asset.data.joint_pos[:, self._asset_cfg.joint_ids]
        desired = self._default_joint_pos[:, self._asset_cfg.joint_ids]
        error_squared = np.square(current - desired)
        return np.exp(-np.mean(error_squared / np.square(std), axis=1))


class joint_vel_limits_l2(ManagerTermBase):
    """Hinge L2 penalty when ``|dq|`` exceeds ``margin * velocity_limit`` per joint.

    Zero inside the safe speed band; strictly backend-agnostic.
    """

    _allowed_params: ClassVar[frozenset[str]] = frozenset(
        {"velocity_limits", "margin", "asset_cfg"}
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        unexpected = set(cfg.params) - self._allowed_params
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
        if not isinstance(asset_cfg, SceneEntityCfg):
            raise TypeError(f"{self.name} asset_cfg must be a SceneEntityCfg")
        asset = cast("Entity", env.scene[asset_cfg.name])
        margin = _positive_std(f"{self.name} margin", cfg.params.get("margin", 0.85))
        if margin > 1.0:
            raise ValueError(f"{self.name} margin must be in (0, 1], got {margin}")
        self._asset_cfg = asset_cfg
        self._margin = margin
        self._vel_limits = _resolve_std_dict(
            self.name,
            "velocity_limits",
            cfg.params.get("velocity_limits"),
            _selected_joint_names(asset, asset_cfg),
        )

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> np.ndarray:
        del params
        asset = cast("Entity", env.scene[self._asset_cfg.name])
        dq = asset.data.joint_vel[:, self._asset_cfg.joint_ids]
        excess = np.maximum(np.abs(dq) / self._vel_limits - self._margin, 0.0)
        return np.sum(np.square(excess), axis=1).astype(np.float32, copy=False)


class actuator_bemf_excess_l2(ManagerTermBase):
    """Hinge L2 penalty for positive-power PD torque exceeding a linear BEMF envelope.

    For each selected joint:
      ``tau_pd = kp * (q_target - q) - kd * dq``
      ``tau_safe = effort_margin * tau_max * clip(1 - |dq| / (velocity_margin * w_max), 0, 1)``
    Penalizes only motoring (``tau_pd * dq > 0``) where ``|tau_pd| > tau_safe``:
      ``sum((ReLU(|tau_pd| - tau_safe) / tau_max)^2)``
    Braking / energy absorption (``tau_pd * dq <= 0``) and operation inside the
    safe envelope receive zero penalty.
    """

    _allowed_params: ClassVar[frozenset[str]] = frozenset(
        {
            "effort_limits",
            "velocity_limits",
            "effort_margin",
            "velocity_margin",
            "action_name",
            "asset_cfg",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        unexpected = set(cfg.params) - self._allowed_params
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
        if not isinstance(asset_cfg, SceneEntityCfg):
            raise TypeError(f"{self.name} asset_cfg must be a SceneEntityCfg")
        action_name = cfg.params.get("action_name", "joint_pos")
        if not isinstance(action_name, str) or not action_name:
            raise ValueError(f"{self.name} action_name must be a non-empty string")
        effort_margin = _positive_std(
            f"{self.name} effort_margin", cfg.params.get("effort_margin", 0.90)
        )
        velocity_margin = _positive_std(
            f"{self.name} velocity_margin", cfg.params.get("velocity_margin", 0.85)
        )
        if effort_margin > 1.0:
            raise ValueError(f"{self.name} effort_margin must be in (0, 1], got {effort_margin}")
        if velocity_margin > 1.0:
            raise ValueError(
                f"{self.name} velocity_margin must be in (0, 1], got {velocity_margin}"
            )
        asset = cast("Entity", env.scene[asset_cfg.name])
        joint_names = _selected_joint_names(asset, asset_cfg)
        if tuple(asset.actuator_names) != tuple(asset.joint_names):
            raise ValueError(
                f"{self.name} requires matching actuator and joint order on entity '{asset.name}'"
            )
        _, default_kp, default_kd = asset.bind_actuator_gain_write(
            asset_cfg.joint_ids,
            term_name=self.name,
        )
        kp_arr = np.asarray(default_kp, dtype=np.float64)
        kd_arr = np.asarray(default_kd, dtype=np.float64)
        if kp_arr.ndim == 2:
            kp_arr = kp_arr[0]
        if kd_arr.ndim == 2:
            kd_arr = kd_arr[0]
        if kp_arr.shape != (len(joint_names),) or kd_arr.shape != (len(joint_names),):
            raise ValueError(
                f"{self.name} nominal gains shape mismatch: kp={kp_arr.shape}, kd={kd_arr.shape}, "
                f"expected ({len(joint_names)},)"
            )
        self._asset_cfg = asset_cfg
        self._action_name = action_name
        self._kp = kp_arr
        self._kd = kd_arr
        self._effort_limits = _resolve_std_dict(
            self.name, "effort_limits", cfg.params.get("effort_limits"), joint_names
        )
        self._vel_limits = _resolve_std_dict(
            self.name, "velocity_limits", cfg.params.get("velocity_limits"), joint_names
        )
        self._safe_effort = effort_margin * self._effort_limits
        self._safe_vel = velocity_margin * self._vel_limits

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> np.ndarray:
        del params
        asset = cast("Entity", env.scene[self._asset_cfg.name])
        action_term = env.action_manager.get_term(self._action_name)
        q_target = np.asarray(action_term.target, dtype=np.float64)[:, self._asset_cfg.joint_ids]
        q = np.asarray(asset.data.joint_pos, dtype=np.float64)[:, self._asset_cfg.joint_ids]
        dq = np.asarray(asset.data.joint_vel, dtype=np.float64)[:, self._asset_cfg.joint_ids]
        tau_pd = self._kp * (q_target - q) - self._kd * dq
        tau_safe = self._safe_effort * np.clip(1.0 - np.abs(dq) / self._safe_vel, 0.0, 1.0)
        motoring = (tau_pd * dq) > 0.0
        excess = np.where(motoring, np.maximum(np.abs(tau_pd) - tau_safe, 0.0), 0.0)
        return np.sum(np.square(excess / self._effort_limits), axis=1).astype(
            np.float32, copy=False
        )


class actuator_torque_envelope_l2(ManagerTermBase):
    """Hinge L2 penalty for positive-power PD torque exceeding a two-region nonlinear envelope.

    For each selected joint:
      ``tau_pd = kp * (q_target - q) - kd * dq``
      ``x = clip((|dq| - w_c) / (w_0 - w_c), 0, 1)``
      ``tau_env = tau_peak * clip(1 - x^p, 0, 1)``
    Penalizes motoring (``tau_pd * dq > 0``) where ``|tau_pd| > tau_env`` (normalized by
    nominal ``effort_limits``), and optionally braking (``tau_pd * dq <= 0``) above
    ``braking_effort_scale * effort_limits``. Zero penalty inside the envelope.
    """

    _allowed_params: ClassVar[frozenset[str]] = frozenset(
        {
            "effort_limits",
            "peak_effort_limits",
            "corner_velocity_limits",
            "cutoff_velocity_limits",
            "rolloff_power",
            "braking_effort_scale",
            "action_name",
            "asset_cfg",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        unexpected = set(cfg.params) - self._allowed_params
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
        if not isinstance(asset_cfg, SceneEntityCfg):
            raise TypeError(f"{self.name} asset_cfg must be a SceneEntityCfg")
        action_name = cfg.params.get("action_name", "joint_pos")
        if not isinstance(action_name, str) or not action_name:
            raise ValueError(f"{self.name} action_name must be a non-empty string")
        asset = cast("Entity", env.scene[asset_cfg.name])
        joint_names = _selected_joint_names(asset, asset_cfg)
        if tuple(asset.actuator_names) != tuple(asset.joint_names):
            raise ValueError(
                f"{self.name} requires matching actuator and joint order on entity '{asset.name}'"
            )
        _, default_kp, default_kd = asset.bind_actuator_gain_write(
            asset_cfg.joint_ids,
            term_name=self.name,
        )
        kp_arr = np.asarray(default_kp, dtype=np.float64)
        kd_arr = np.asarray(default_kd, dtype=np.float64)
        if kp_arr.ndim == 2:
            kp_arr = kp_arr[0]
        if kd_arr.ndim == 2:
            kd_arr = kd_arr[0]
        if kp_arr.shape != (len(joint_names),) or kd_arr.shape != (len(joint_names),):
            raise ValueError(
                f"{self.name} nominal gains shape mismatch: kp={kp_arr.shape}, kd={kd_arr.shape}, "
                f"expected ({len(joint_names)},)"
            )
        self._asset_cfg = asset_cfg
        self._action_name = action_name
        self._kp = kp_arr
        self._kd = kd_arr
        self._effort_limits = _resolve_std_dict(
            self.name, "effort_limits", cfg.params.get("effort_limits"), joint_names
        )
        peak_raw = cfg.params.get("peak_effort_limits")
        if peak_raw is None:
            self._peak_effort = self._effort_limits.copy()
        else:
            self._peak_effort = _resolve_std_dict(
                self.name, "peak_effort_limits", peak_raw, joint_names
            )
        corner_raw = cfg.params.get("corner_velocity_limits")
        if corner_raw is None:
            self._corner_vel = np.zeros(len(joint_names), dtype=np.float64)
        else:
            self._corner_vel = _resolve_scalar_or_joint_dict(
                self.name,
                "corner_velocity_limits",
                corner_raw,
                joint_names,
                validator=lambda label, v: _nonnegative_threshold(label, "limit", v),
            )
        self._cutoff_vel = _resolve_std_dict(
            self.name, "cutoff_velocity_limits", cfg.params.get("cutoff_velocity_limits"), joint_names
        )
        if np.any(self._cutoff_vel <= self._corner_vel):
            bad = [
                joint_names[i]
                for i in np.where(self._cutoff_vel <= self._corner_vel)[0]
            ]
            raise ValueError(
                f"{self.name} cutoff_velocity_limits must be strictly greater than "
                f"corner_velocity_limits; violated for joints: {bad}"
            )
        rolloff_raw = cfg.params.get("rolloff_power", 1.0)
        if rolloff_raw is None:
            rolloff_raw = 1.0
        self._rolloff_power = _resolve_scalar_or_joint_dict(
            self.name, "rolloff_power", rolloff_raw, joint_names, validator=_positive_std
        )
        braking_raw = cfg.params.get("braking_effort_scale")
        if braking_raw is None:
            self._braking_effort = None
        else:
            braking_scale = _positive_std(f"{self.name} braking_effort_scale", braking_raw)
            self._braking_effort = braking_scale * self._effort_limits

    def __call__(self, env: ManagerBasedRlEnv, **params: object) -> np.ndarray:
        del params
        asset = cast("Entity", env.scene[self._asset_cfg.name])
        action_term = env.action_manager.get_term(self._action_name)
        q_target = np.asarray(action_term.target, dtype=np.float64)[:, self._asset_cfg.joint_ids]
        q = np.asarray(asset.data.joint_pos, dtype=np.float64)[:, self._asset_cfg.joint_ids]
        dq = np.asarray(asset.data.joint_vel, dtype=np.float64)[:, self._asset_cfg.joint_ids]
        tau_pd = self._kp * (q_target - q) - self._kd * dq
        adq = np.abs(dq)
        x = np.clip((adq - self._corner_vel) / (self._cutoff_vel - self._corner_vel), 0.0, 1.0)
        tau_env = self._peak_effort * np.clip(1.0 - np.power(x, self._rolloff_power), 0.0, 1.0)
        motoring = (tau_pd * dq) > 0.0
        excess = np.where(motoring, np.maximum(np.abs(tau_pd) - tau_env, 0.0), 0.0)
        if self._braking_effort is not None:
            braking_excess = np.where(
                ~motoring, np.maximum(np.abs(tau_pd) - self._braking_effort, 0.0), 0.0
            )
            excess = excess + braking_excess
        return np.sum(np.square(excess / self._effort_limits), axis=1).astype(
            np.float32, copy=False
        )


__all__ = [
    "action_acc_l2",
    "action_rate_l2",
    "actuator_bemf_excess_l2",
    "actuator_torque_envelope_l2",
    "body_angular_velocity_penalty",
    "flat_orientation_l2",
    "is_alive",
    "is_terminated",
    "joint_pos_limits",
    "joint_vel_l2",
    "joint_vel_limits_l2",
    "posture",
    "root_height",
    "track_angular_velocity",
    "track_linear_velocity",
    "upright",
    "variable_posture",
]
