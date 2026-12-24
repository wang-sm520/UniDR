# Derived from mujocolab/mjlab v1.6.0 (0fb8a681), src/mjlab/managers/observation_manager.py.
# Copyright 2025, The mjlab Developers.
# Modified by UniLab for NumPy and UniLab contracts; licensed under Apache-2.0.
"""Observation manager for computing observations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Sequence

import numpy as np
from prettytable import PrettyTable

from unilab.base.config_overrides import (
    CONFIG_MAPPING_POLICY_KEY,
    MANAGER_TERM_MAPPING_POLICY,
)
from unilab.managers._buffers import CircularBuffer, DelayBuffer
from unilab.managers._noise import noise_cfg, noise_model
from unilab.managers._noise.noise_cfg import NoiseCfg, NoiseModelCfg
from unilab.managers.manager_base import ManagerBase, ManagerTermBaseCfg

if TYPE_CHECKING:
    from unilab.managers._types import ManagerBasedRlEnv


def _is_row_safe_noise_model(mod: noise_model.NoiseModel) -> bool:
    """True when ``mod.apply_rows(obs, env_ids)`` matches full-batch semantics.

    Custom ``NoiseModel`` subclasses may override ``__call__``, and an
    uninitialized ``NoiseModelWithAdditiveBias`` has not sampled its per-env
    bias yet; both must route through ``mod(obs)`` instead of ``apply_rows``.
    """
    return type(mod) is noise_model.NoiseModel or (
        type(mod) is noise_model.NoiseModelWithAdditiveBias and mod._bias_initialized
    )


@dataclass
class ObservationTermCfg(ManagerTermBaseCfg):
    """Configuration for an observation term.

    Processing pipeline: compute → noise → clip → scale → delay → history.
    Delay models sensor latency. History provides temporal context. Both are optional
    and can be combined.
    """

    noise: NoiseCfg | NoiseModelCfg | None = None
    """Noise model to apply to the observation."""

    clip: tuple[float, float] | None = None
    """Range (min, max) to clip the observation values."""

    scale: tuple[float, ...] | float | np.ndarray | None = None
    """Scaling factor(s) to multiply the observation by."""

    delay_min_lag: int = 0
    """Minimum lag (in steps) for delayed observations. Lag sampled uniformly from
  [min_lag, max_lag]. Convert to ms: lag * (1000 / control_hz)."""

    delay_max_lag: int = 0
    """Maximum lag (in steps) for delayed observations. Use min=max for constant delay."""

    delay_per_env: bool = True
    """If True, each environment samples its own lag. If False, all environments share
  the same lag at each step."""

    delay_hold_prob: float = 0.0
    """Probability of reusing the previous lag instead of resampling. Useful for
  temporally correlated latency patterns."""

    delay_update_period: int = 0
    """Resample lag every N steps (models multi-rate sensors). If 0, update every step."""

    delay_per_env_phase: bool = True
    """If True and update_period > 0, stagger update timing across envs to avoid
  synchronized resampling."""

    history_length: int = 0
    """Number of past observations to keep in history. 0 = no history."""

    history_lags: tuple[int, ...] | list[int] | None = None
    """Optional control-step lags, returned in the supplied order (0 = current).

    Allocates ``max(history_lags) + 1`` frames. ``history_length`` may be zero
    (automatic) or that capacity. Each stored frame has already passed through
    noise, clip and scale; reset fills every slot with one post-reset frame.
    With None, the existing oldest-to-newest ``history_length`` order is retained.
    """

    flatten_history_dim: bool = True
    """Whether to flatten the history dimension into observation.

  When True and concatenate_terms=True, uses term-major ordering:
  [A_t0, A_t1, ..., A_tH-1, B_t0, B_t1, ..., B_tH-1, ...]
  See docs/source/observation.rst for details on ordering."""


@dataclass
class ObservationGroupCfg:
    """Configuration for an observation group.

    An observation group bundles multiple observation terms together. Groups are
    typically used to separate observations for different purposes (e.g., "actor"
    for the actor, "critic" for the value function).
    """

    terms: dict[str, ObservationTermCfg | None] = field(
        metadata={CONFIG_MAPPING_POLICY_KEY: MANAGER_TERM_MAPPING_POLICY}
    )
    """Dictionary mapping term names to their configurations."""

    concatenate_terms: bool = True
    """Whether to concatenate all terms into a single tensor. If False, returns
  a dict mapping term names to their individual tensors."""

    concatenate_dim: int = -1
    """Dimension along which to concatenate terms. Default -1 (last dimension)."""

    enable_corruption: bool = False
    """Whether to apply noise corruption to observations. Set to True during
  training for domain randomization, False during evaluation."""

    history_length: int | None = None
    """Group-level history length override. If set, applies to all terms in
  this group. If None, each term uses its own ``history_length`` setting."""

    flatten_history_dim: bool = True
    """Whether to flatten history into the observation dimension. If True,
  observations have shape ``(num_envs, obs_dim * history_length)``. If False,
  shape is ``(num_envs, history_length, obs_dim)``."""

    nan_policy: Literal["disabled", "warn", "sanitize", "error"] = "error"
    """NaN/Inf handling policy for observations in this group.

  - 'disabled': No checks (explicit opt-out)
  - 'warn': Log warning with term name and env IDs, then sanitize (debugging)
  - 'sanitize': Silent sanitization to 0.0 like reward manager (safe for production)
  - 'error': Raise ValueError on NaN/Inf (strict development mode)
  """

    nan_check_per_term: bool = True
    """If True, check each observation term individually to identify NaN source.
  If False, check only the final concatenated output (faster but less informative).
  Only applies when nan_policy != 'disabled'."""


class ObservationManager(ManagerBase):
    """Manages observation computation for the environment.

    The observation manager computes observations from multiple terms organized
    into groups. Each term can have noise, clipping, scaling, delay, and history
    applied. Groups can optionally concatenate their terms into a single tensor.
    """

    def __init__(self, cfg: dict[str, ObservationGroupCfg | None], env: ManagerBasedRlEnv):
        self.cfg = deepcopy(cfg)
        super().__init__(env=env)

        self._group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = dict()

        for group_name, group_term_dims in self._group_obs_term_dim.items():
            if self._group_obs_concatenate[group_name]:
                term_dims = np.stack([np.asarray(dims) for dims in group_term_dims], axis=0)
                if len(term_dims.shape) > 1:
                    if self._group_obs_concatenate_dim[group_name] >= 0:
                        dim = self._group_obs_concatenate_dim[group_name] - 1
                    else:
                        dim = self._group_obs_concatenate_dim[group_name]
                    dim_sum = np.sum(term_dims[:, dim], axis=0)
                    term_dims[0, dim] = dim_sum
                    term_dims = term_dims[0]
                else:
                    term_dims = np.sum(term_dims, axis=0)
                self._group_obs_dim[group_name] = tuple(term_dims.tolist())
            else:
                self._group_obs_dim[group_name] = group_term_dims

        self._obs_buffer: dict[str, np.ndarray | dict[str, np.ndarray]] | None = None

    def __str__(self) -> str:
        msg = f"<ObservationManager> contains {len(self._group_obs_term_names)} groups.\n"
        for group_name, group_dim in self._group_obs_dim.items():
            table = PrettyTable()
            table.title = f"Active Observation Terms in Group: '{group_name}'"
            if self._group_obs_concatenate[group_name]:
                table.title += f" (shape: {group_dim})"  # type: ignore
            table.field_names = ["Index", "Name", "Shape"]
            table.align["Name"] = "l"
            obs_terms = zip(
                self._group_obs_term_names[group_name],
                self._group_obs_term_dim[group_name],
                self._group_obs_term_cfgs[group_name],
                strict=False,
            )
            for index, (name, dims, term_cfg) in enumerate(obs_terms):
                if term_cfg.history_length > 0 and term_cfg.flatten_history_dim:
                    # Flattened history: show (9,) ← 3×(3,)
                    history_count = (
                        len(term_cfg.history_lags)
                        if term_cfg.history_lags is not None
                        else term_cfg.history_length
                    )
                    original_size = int(np.prod(dims)) // history_count
                    original_shape = (original_size,) if len(dims) == 1 else dims[1:]
                    shape_str = f"{dims}  ← {history_count}×{original_shape}"
                else:
                    shape_str = str(tuple(dims))
                table.add_row([index, name, shape_str])
            msg += str(table.get_string())
            msg += "\n"
        return msg

    def get_active_iterable_terms(self, env_idx: int) -> Sequence[tuple[str, Sequence[float]]]:
        terms = []

        if self._obs_buffer is None:
            self.compute()
        assert self._obs_buffer is not None
        obs_buffer: dict[str, np.ndarray | dict[str, np.ndarray]] = self._obs_buffer

        for group_name, _ in self.group_obs_dim.items():
            if not self.group_obs_concatenate[group_name]:
                buffers = obs_buffer[group_name]
                assert isinstance(buffers, dict)
                for name, term in buffers.items():
                    terms.append((group_name + "-" + name, term[env_idx].tolist()))
                continue

            idx = 0
            data = obs_buffer[group_name]
            assert isinstance(data, np.ndarray)
            for name, shape in zip(
                self._group_obs_term_names[group_name],
                self._group_obs_term_dim[group_name],
                strict=False,
            ):
                data_length = np.prod(shape)
                term = data[env_idx, idx : idx + data_length]
                terms.append((group_name + "-" + name, term.tolist()))
                idx += data_length

        return terms

    # Properties.

    @property
    def active_terms(self) -> dict[str, list[str]]:
        return self._group_obs_term_names

    @property
    def group_obs_dim(self) -> dict[str, tuple[int, ...] | list[tuple[int, ...]]]:
        return self._group_obs_dim

    @property
    def group_obs_term_dim(self) -> dict[str, list[tuple[int, ...]]]:
        return self._group_obs_term_dim

    @property
    def group_obs_concatenate(self) -> dict[str, bool]:
        return self._group_obs_concatenate

    # Methods.

    def get_term_cfg(self, group_name: str, term_name: str) -> ObservationTermCfg:
        if group_name not in self._group_obs_term_names:
            raise ValueError(f"Group '{group_name}' not found in active groups.")
        if term_name not in self._group_obs_term_names[group_name]:
            raise ValueError(f"Term '{term_name}' not found in group '{group_name}'.")
        index = self._group_obs_term_names[group_name].index(term_name)
        return self._group_obs_term_cfgs[group_name][index]

    def reset(self, env_ids: np.ndarray | slice | None = None) -> dict[str, float]:
        # Invalidate cache since reset envs will have different observations.
        self._obs_buffer = None

        for group_name, group_cfg in self._group_obs_class_term_cfgs.items():
            for term_cfg in group_cfg:
                term_cfg.func.reset(env_ids=env_ids)
            for term_name in self._group_obs_term_names[group_name]:
                batch_ids = env_ids
                if term_name in self._group_obs_term_delay_buffer[group_name]:
                    self._group_obs_term_delay_buffer[group_name][term_name].reset(
                        batch_ids=batch_ids
                    )
                if term_name in self._group_obs_term_history_buffer[group_name]:
                    self._group_obs_term_history_buffer[group_name][term_name].reset(
                        batch_ids=batch_ids
                    )
        for group_mods in self._group_obs_class_instances.values():
            for mod in group_mods.values():
                mod.reset(env_ids=env_ids)
        return {}

    def _check_and_handle_nans(
        self,
        tensor: np.ndarray,
        context: str,
        policy: str,
        env_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Check for NaN/Inf and handle according to policy.

        Args:
          tensor: Observation tensor to check. On the reset path this holds only
            the reset rows; pass env_ids so diagnostics report real env indices.
          context: Context string for error/warning messages (e.g., "actor/base_lin_vel").
          policy: NaN handling policy ("disabled", "warn", "sanitize", "error").
          env_ids: Optional mapping from tensor rows to env indices (reset path).

        Returns:
          The tensor, potentially sanitized depending on policy.

        Raises:
          ValueError: If policy is "error" and NaN/Inf detected.
        """
        if policy == "disabled":
            return tensor

        # The overwhelmingly common path is finite.  Use one full tensor scan
        # here instead of separate isnan/isinf scans for every term.  On the
        # exceptional path the same allocation is reused as the invalid mask
        # so diagnostics and sanitization retain their existing semantics.
        finite = np.isfinite(tensor)
        if finite.all():
            return tensor
        invalid = np.logical_not(finite, out=finite)
        invalid_values = tensor[invalid]
        has_nan = np.isnan(invalid_values).any()
        has_inf = np.isinf(invalid_values).any()

        def _row_env_ids(mask: np.ndarray) -> list[int]:
            rows = np.flatnonzero(np.asarray(mask, dtype=bool))
            if env_ids is not None:
                rows = np.asarray(env_ids)[rows]
            result: list[int] = rows.tolist()
            return result

        if policy == "error":
            nan_mask = np.asarray(invalid.reshape(tensor.shape[0], -1).any(axis=1))
            nan_env_ids = _row_env_ids(nan_mask)
            invalid_kind = (
                "NaN"
                if has_nan and not has_inf
                else "Inf"
                if has_inf and not has_nan
                else "NaN/Inf"
            )
            raise ValueError(
                f"{invalid_kind} detected in ObservationManager term '{context}' "
                f"for environments: {nan_env_ids[:10]}"
            )

        if policy == "warn":
            nan_mask = np.asarray(invalid.reshape(tensor.shape[0], -1).any(axis=1))
            nan_env_ids = _row_env_ids(nan_mask)
            print(
                f"[ObservationManager] NaN/Inf in '{context}' "
                f"(envs: {nan_env_ids[:5]}). Sanitizing to 0."
            )

        # Sanitize (applies to both "warn" and "sanitize" policies).
        return np.nan_to_num(tensor, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    def compute(
        self,
        update_history: bool = False,
        env_ids: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
        """Compute observations for all groups.

        With env_ids=None (the per-step path), history and delay buffers advance
        for all envs and the returned arrays cover the full batch. With env_ids
        (the reset path), only the reset envs' buffers receive their post-reset
        frame (a backfill); other envs' buffers, delay schedules, and lag draws
        are untouched, so a partial reset does not advance their observation
        timelines. The returned arrays then hold only the reset rows, in env_ids
        order, and the observation cache is left invalidated (the next per-step
        compute refreshes it). On row-scoped (non-temporal) groups, noise is
        drawn only for the reset rows: issue #1349 removed the requirement that
        the reset path consume the shared RNG stream identically to a
        full-batch compute, so reset-path noise values and RNG consumption no
        longer match the full-batch path.
        """
        if env_ids is not None and not update_history:
            raise ValueError("env_ids is only meaningful with update_history=True.")
        # Return cached observations if not updating and cache exists.
        # This prevents double-pushing to delay buffers when compute() is called
        # multiple times per control step (e.g., in get_observations() after step()).
        if not update_history and self._obs_buffer is not None:
            return self._obs_buffer

        obs_buffer: dict[str, np.ndarray | dict[str, np.ndarray]] = dict()
        # Cross-group sharing of identical term computations (issue #1351):
        # within one compute() call, terms with the same func and params yield
        # the same raw output (the per-term pipeline never mutates func outputs
        # in place), so later groups reuse the first group's raw result.
        share_cache: dict[tuple, np.ndarray] = {}
        for group_name in self._group_obs_term_names:
            obs_buffer[group_name] = self.compute_group(
                group_name, update_history, env_ids, share_cache=share_cache
            )
        if env_ids is None:
            self._obs_buffer = obs_buffer
        return obs_buffer

    def compute_group(
        self,
        group_name: str,
        update_history: bool = False,
        env_ids: np.ndarray | None = None,
        *,
        share_cache: dict[tuple, np.ndarray] | None = None,
    ) -> np.ndarray | dict[str, np.ndarray]:
        group_cfg = self.cfg[group_name]
        if group_cfg is None:
            raise KeyError(f"Observation group '{group_name}' is disabled.")
        group_term_names = self._group_obs_term_names[group_name]
        group_obs: dict[str, np.ndarray] = {}
        obs_terms = zip(group_term_names, self._group_obs_term_cfgs[group_name], strict=False)
        if share_cache is None:
            share_cache = {}
        share_map = self._group_obs_term_share.get(group_name, {})
        # In the strict default policy a finite result is by far the common
        # case.  For concatenated groups, scan the assembled output once and
        # only inspect individual slices when an error is actually found; this
        # retains the per-term diagnostic while removing repeated full scans
        # from the hot path.
        defer_error_nan_check = (
            self._group_obs_concatenate[group_name]
            and not self._group_obs_temporal[group_name]
            and group_cfg.nan_check_per_term
            and group_cfg.nan_policy == "error"
        )
        # Reset path (issue #1259 R2): process only the reset rows whenever all
        # temporal buffers and built-in noise models in the group are already
        # initialized. Term calls stay full-batch per ADR-0006, while downstream
        # noise, clip, scale, backfill, history readout, concatenation, and NaN
        # checks touch only the reset rows.
        row_scoped = False
        if env_ids is not None:
            if not self._group_obs_temporal[group_name]:
                row_scoped = True
            else:
                delay_bufs = self._group_obs_term_delay_buffer[group_name]
                hist_bufs = self._group_obs_term_history_buffer[group_name]
                noise_mods = self._group_obs_class_instances[group_name]
                row_scoped = (
                    all(buf.is_initialized for buf in delay_bufs.values())
                    and all(buf.is_initialized for buf in hist_bufs.values())
                    and all(_is_row_safe_noise_model(mod) for mod in noise_mods.values())
                )

        # Direct-into-output fast path for 2-D concatenated groups: writes each
        # term (including history lags) directly into the assembled array,
        # avoiding full-buffer swapaxes copies and a final np.concatenate copy.
        concat_layout = self._group_obs_2d_concat_layout.get(group_name)
        direct_out: np.ndarray | None = None
        if concat_layout is not None:
            total_width, out_dtype, term_slices = concat_layout
            num_rows = len(env_ids) if row_scoped and env_ids is not None else self.num_envs
            direct_out = np.empty((num_rows, total_width), dtype=out_dtype)
        else:
            term_slices = None

        for term_idx, (term_name, term_cfg) in enumerate(obs_terms):
            share_key = share_map.get(term_name)
            if share_key is not None and share_key in share_cache:
                obs = share_cache[share_key]
            else:
                obs = term_cfg.func(self._env, **term_cfg.params)
                if share_key is not None:
                    share_cache[share_key] = obs
            if not isinstance(obs, np.ndarray):
                raise TypeError(
                    f"ObservationManager term '{group_name}/{term_name}' returned "
                    f"{type(obs).__name__}, expected np.ndarray."
                )
            if obs.ndim < 2 or obs.shape[0] != self.num_envs:
                raise ValueError(
                    f"ObservationManager term '{group_name}/{term_name}' returned shape "
                    f"{obs.shape}, expected (num_envs, ...) with num_envs={self.num_envs}."
                )
            fresh = False
            if row_scoped:
                # Slice before noise: reset-path noise is drawn for the reset
                # rows only (issue #1349 removed the full-batch RNG-stream
                # parity requirement). Fancy indexing already returns a fresh
                # row copy, safe for the in-place clip/scale below.
                obs = obs[env_ids]
                fresh = True
            if isinstance(term_cfg.noise, noise_cfg.NoiseCfg):
                # NoiseCfg.apply always returns a newly allocated array.
                obs = term_cfg.noise.apply(obs, rng=self._env.rng)
                fresh = True
            elif isinstance(term_cfg.noise, noise_cfg.NoiseModelCfg):
                # NoiseModel.__call__ / apply_rows likewise returns a new array.
                mod = self._group_obs_class_instances[group_name][term_name]
                if row_scoped and env_ids is not None and _is_row_safe_noise_model(mod):
                    obs = mod.apply_rows(obs, env_ids)
                else:
                    obs = mod(obs)
                fresh = True
            sanitizes_per_term = group_cfg.nan_check_per_term and group_cfg.nan_policy in (
                "warn",
                "sanitize",
            )
            exposes_term_output = (
                not self._group_obs_concatenate[group_name]
                and term_cfg.delay_max_lag == 0
                and term_cfg.history_length == 0
            )
            if (
                not row_scoped
                and not fresh
                and (
                    term_cfg.clip is not None
                    or term_cfg.scale is not None
                    or sanitizes_per_term
                    or exposes_term_output
                )
            ):
                # Concatenation and temporal buffers already copy their inputs.
                # Only take a defensive copy when this pipeline may mutate the
                # term or expose it directly to callers.
                obs = obs.copy()
            if term_cfg.clip:
                np.clip(obs, term_cfg.clip[0], term_cfg.clip[1], out=obs)
            if term_cfg.scale is not None:
                scale = term_cfg.scale
                assert isinstance(scale, np.ndarray)
                np.multiply(obs, scale, out=obs)

            # Check for NaN/Inf before delay/history buffers (per-term checking).
            if (
                group_cfg.nan_check_per_term
                and group_cfg.nan_policy != "disabled"
                and not defer_error_nan_check
            ):
                obs = self._check_and_handle_nans(
                    obs,
                    context=f"{group_name}/{term_name}",
                    policy=group_cfg.nan_policy,
                    env_ids=env_ids if row_scoped else None,
                )

            if term_cfg.delay_max_lag > 0:
                delay_buffer = self._group_obs_term_delay_buffer[group_name][term_name]
                if env_ids is None or not delay_buffer.is_initialized:
                    delay_buffer.append(obs)
                    obs = delay_buffer.compute()
                elif row_scoped:
                    delay_buffer.backfill_rows(obs, env_ids)
                    obs = delay_buffer.peek_rows(env_ids)
                else:
                    delay_buffer.backfill(obs, env_ids)
                    obs = delay_buffer.peek()

            if direct_out is not None and term_slices is not None:
                if obs.dtype != direct_out.dtype:
                    # Fallback cleanly if a term's runtime dtype differs from
                    # its initialization dtype (e.g., mixed-dtype unit tests).
                    prev_names = group_term_names[:term_idx]
                    for prev_idx, prev_name in enumerate(prev_names):
                        p_off, p_wid, _ = term_slices[prev_idx]
                        group_obs[prev_name] = direct_out[:, p_off : p_off + p_wid]
                    direct_out = None

            if term_cfg.history_length > 0:
                circular_buffer = self._group_obs_term_history_buffer[group_name][term_name]
                if env_ids is None or not circular_buffer.is_initialized:
                    if update_history or not circular_buffer.is_initialized:
                        circular_buffer.append(obs)
                elif row_scoped:
                    circular_buffer.backfill_rows(obs, env_ids)
                else:
                    circular_buffer.backfill(obs, env_ids)

                lags = self._group_obs_term_lags[group_name].get(term_name)
                read_ids = env_ids if row_scoped else None
                if direct_out is not None and term_slices is not None:
                    offset, width, history_count = term_slices[term_idx]
                    dest_view = direct_out[:, offset : offset + width].reshape(
                        direct_out.shape[0], history_count, *obs.shape[1:]
                    )
                    circular_buffer.read_history(lags=lags, batch_ids=read_ids, out=dest_view)
                else:
                    history = circular_buffer.read_history(lags=lags, batch_ids=read_ids)
                    if term_cfg.flatten_history_dim:
                        group_obs[term_name] = history.reshape(history.shape[0], -1)
                    else:
                        group_obs[term_name] = history
            else:
                if direct_out is not None and term_slices is not None:
                    offset, width, _ = term_slices[term_idx]
                    direct_out[:, offset : offset + width] = obs
                else:
                    group_obs[term_name] = obs

        # Final NaN check for non-per-term checking.
        if not group_cfg.nan_check_per_term and group_cfg.nan_policy != "disabled":
            if self._group_obs_concatenate[group_name]:
                # Will check after concatenation below.
                pass
            else:
                for term_name in group_obs:
                    group_obs[term_name] = self._check_and_handle_nans(
                        group_obs[term_name],
                        context=f"{group_name}/{term_name}",
                        policy=group_cfg.nan_policy,
                        env_ids=env_ids if row_scoped else None,
                    )

        if self._group_obs_concatenate[group_name]:
            if direct_out is not None:
                result = direct_out
            else:
                result = np.concatenate(
                    list(group_obs.values()), axis=self._group_obs_concatenate_dim[group_name]
                )
            if defer_error_nan_check:
                finite = np.isfinite(result)
                if not finite.all():
                    axis = self._group_obs_concatenate_dim[group_name]
                    axis = axis if axis >= 0 else result.ndim + axis
                    offset = 0
                    for term_name, term_dims in zip(
                        group_term_names,
                        self._group_obs_term_dim[group_name],
                        strict=True,
                    ):
                        width = int(term_dims[axis - 1])
                        selectors = [slice(None)] * result.ndim
                        selectors[axis] = slice(offset, offset + width)
                        selector = tuple(selectors)
                        if not finite[selector].all():
                            # Reuse the established diagnostic path so the
                            # error still names the first offending term and
                            # reports reset-row IDs when applicable.
                            self._check_and_handle_nans(
                                result[selector],
                                context=f"{group_name}/{term_name}",
                                policy=group_cfg.nan_policy,
                                env_ids=env_ids if row_scoped else None,
                            )
                            break
                        offset += width
            # Final check for concatenated result (non-per-term checking).
            if not group_cfg.nan_check_per_term and group_cfg.nan_policy != "disabled":
                result = self._check_and_handle_nans(
                    result,
                    context=group_name,
                    policy=group_cfg.nan_policy,
                    env_ids=env_ids if row_scoped else None,
                )
        else:
            result = group_obs

        if env_ids is not None and not row_scoped:
            # Groups with delay/history terms ran the full-batch pipeline above
            # (buffer readout stays full-batch); slice the reset rows to match
            # the reset-path return contract.
            if isinstance(result, dict):
                result = {name: values[env_ids] for name, values in result.items()}
            else:
                result = result[env_ids]

        return result

    def _prepare_terms(self) -> None:
        self._group_obs_term_names: dict[str, list[str]] = dict()
        self._group_obs_term_dim: dict[str, list[tuple[int, ...]]] = dict()
        self._group_obs_term_cfgs: dict[str, list[ObservationTermCfg]] = dict()
        self._group_obs_class_term_cfgs: dict[str, list[ObservationTermCfg]] = dict()
        self._group_obs_concatenate: dict[str, bool] = dict()
        self._group_obs_concatenate_dim: dict[str, int] = dict()
        self._group_obs_class_instances: dict[str, dict[str, noise_model.NoiseModel]] = {}
        self._group_obs_term_delay_buffer: dict[str, dict[str, DelayBuffer]] = dict()
        self._group_obs_term_history_buffer: dict[str, dict[str, CircularBuffer]] = dict()
        self._group_obs_term_lags: dict[str, dict[str, np.ndarray]] = dict()
        self._group_obs_2d_concat_layout: dict[
            str, tuple[int, np.dtype, list[tuple[int, int, int]]]
        ] = dict()
        # Whether any term in the group uses delay/history buffers.
        self._group_obs_temporal: dict[str, bool] = dict()

        for group_name, group_cfg in self.cfg.items():
            if group_cfg is None:
                print(f"group: {group_name} set to None, skipping...")
                continue

            if not any(t is not None for t in group_cfg.terms.values()):
                print(f"group: {group_name} has no active terms, skipping...")
                continue

            if group_cfg.nan_policy not in ("disabled", "warn", "sanitize", "error"):
                raise ValueError(
                    f"Observation group '{group_name}' has unsupported NaN policy "
                    f"'{group_cfg.nan_policy}'."
                )
            if group_cfg.history_length is not None and group_cfg.history_length < 0:
                raise ValueError(
                    f"Observation group '{group_name}' has negative history_length "
                    f"{group_cfg.history_length}."
                )

            self._group_obs_term_names[group_name] = list()
            self._group_obs_term_dim[group_name] = list()
            self._group_obs_term_cfgs[group_name] = list()
            self._group_obs_class_term_cfgs[group_name] = list()
            self._group_obs_class_instances[group_name] = {}
            group_entry_delay_buffer: dict[str, DelayBuffer] = dict()
            group_entry_history_buffer: dict[str, CircularBuffer] = dict()
            group_entry_lags: dict[str, np.ndarray] = dict()
            group_initial_dtypes: list[np.dtype] = []
            group_raw_2d_ok = True
            group_term_history_counts: list[int] = []

            self._group_obs_concatenate[group_name] = group_cfg.concatenate_terms
            self._group_obs_concatenate_dim[group_name] = (
                group_cfg.concatenate_dim + 1
                if group_cfg.concatenate_dim >= 0
                else group_cfg.concatenate_dim
            )

            for term_name, term_cfg in group_cfg.terms.items():
                if term_cfg is None:
                    print(f"term: {term_name} set to None, skipping...")
                    continue

                if term_cfg.delay_min_lag < 0 or term_cfg.delay_max_lag < term_cfg.delay_min_lag:
                    raise ValueError(
                        f"ObservationManager term '{group_name}/{term_name}' has invalid "
                        f"delay range [{term_cfg.delay_min_lag}, {term_cfg.delay_max_lag}]."
                    )
                if term_cfg.history_length < 0:
                    raise ValueError(
                        f"ObservationManager term '{group_name}/{term_name}' has negative "
                        f"history_length {term_cfg.history_length}."
                    )
                if term_cfg.clip is not None and term_cfg.clip[0] > term_cfg.clip[1]:
                    raise ValueError(
                        f"ObservationManager term '{group_name}/{term_name}' has invalid "
                        f"clip range {term_cfg.clip}."
                    )

                # NOTE: This deepcopy is important to avoid cross-group contamination of term
                # configs.
                term_cfg = deepcopy(term_cfg)
                self._resolve_common_term_cfg(term_name, term_cfg)

                if not group_cfg.enable_corruption:
                    term_cfg.noise = None
                if group_cfg.history_length is not None:
                    term_cfg.history_length = group_cfg.history_length
                    term_cfg.flatten_history_dim = group_cfg.flatten_history_dim
                if term_cfg.history_lags is not None:
                    lags = term_cfg.history_lags
                    if (
                        not isinstance(lags, (tuple, list))
                        or not lags
                        or any(
                            isinstance(lag, bool) or not isinstance(lag, int) or lag < 0
                            for lag in lags
                        )
                    ):
                        raise ValueError(
                            f"ObservationManager term '{group_name}/{term_name}' "
                            "history_lags must be a non-empty sequence of non-negative integers."
                        )
                    capacity = max(lags) + 1
                    if term_cfg.history_length not in (0, capacity):
                        raise ValueError(
                            f"ObservationManager term '{group_name}/{term_name}' "
                            f"history_length must be 0 or {capacity} for history_lags={lags}."
                        )
                    term_cfg.history_lags = tuple(lags)
                    term_cfg.history_length = capacity
                self._group_obs_term_names[group_name].append(term_name)
                self._group_obs_term_cfgs[group_name].append(term_cfg)
                if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
                    self._group_obs_class_term_cfgs[group_name].append(term_cfg)

                initial_obs = term_cfg.func(self._env, **term_cfg.params)
                if not isinstance(initial_obs, np.ndarray):
                    raise TypeError(
                        f"ObservationManager term '{group_name}/{term_name}' returned "
                        f"{type(initial_obs).__name__}, expected np.ndarray."
                    )
                if initial_obs.ndim < 2 or initial_obs.shape[0] != self.num_envs:
                    raise ValueError(
                        f"ObservationManager term '{group_name}/{term_name}' returned shape "
                        f"{initial_obs.shape}, expected (num_envs, ...) with "
                        f"num_envs={self.num_envs}."
                    )
                obs_dims = tuple(initial_obs.shape)
                group_initial_dtypes.append(initial_obs.dtype)
                if initial_obs.ndim != 2:
                    group_raw_2d_ok = False

                if term_cfg.scale is not None:
                    term_cfg.scale = np.asarray(term_cfg.scale, dtype=np.float32).copy()

                if term_cfg.noise is not None and isinstance(
                    term_cfg.noise, noise_cfg.NoiseModelCfg
                ):
                    noise_model_cls = term_cfg.noise.class_type
                    if not issubclass(noise_model_cls, noise_model.NoiseModel):
                        raise TypeError(
                            f"ObservationManager term '{group_name}/{term_name}' noise model "
                            f"{noise_model_cls} is not a NoiseModel subclass."
                        )
                    self._group_obs_class_instances[group_name][term_name] = noise_model_cls(
                        term_cfg.noise, num_envs=self._env.num_envs, rng=self._env.rng
                    )

                if term_cfg.delay_max_lag > 0:
                    group_entry_delay_buffer[term_name] = DelayBuffer(
                        min_lag=term_cfg.delay_min_lag,
                        max_lag=term_cfg.delay_max_lag,
                        batch_size=self._env.num_envs,
                        per_env=term_cfg.delay_per_env,
                        hold_prob=term_cfg.delay_hold_prob,
                        update_period=term_cfg.delay_update_period,
                        per_env_phase=term_cfg.delay_per_env_phase,
                        generator=self._env.rng,
                    )

                if term_cfg.history_length > 0:
                    group_entry_history_buffer[term_name] = CircularBuffer(
                        max_len=term_cfg.history_length,
                        batch_size=self._env.num_envs,
                    )
                    if term_cfg.history_lags is not None:
                        group_entry_lags[term_name] = np.asarray(
                            term_cfg.history_lags, dtype=np.int64
                        )
                    old_dims = list(obs_dims)
                    history_count = (
                        len(term_cfg.history_lags)
                        if term_cfg.history_lags is not None
                        else term_cfg.history_length
                    )
                    group_term_history_counts.append(history_count)
                    old_dims.insert(1, history_count)
                    obs_dims = tuple(old_dims)
                    if term_cfg.flatten_history_dim:
                        obs_dims = (obs_dims[0], int(np.prod(obs_dims[1:])))
                    else:
                        group_raw_2d_ok = False
                else:
                    group_term_history_counts.append(1)

                self._group_obs_term_dim[group_name].append(obs_dims[1:])

            self._group_obs_term_delay_buffer[group_name] = group_entry_delay_buffer
            self._group_obs_term_history_buffer[group_name] = group_entry_history_buffer
            self._group_obs_term_lags[group_name] = group_entry_lags
            self._group_obs_temporal[group_name] = any(
                term_cfg.delay_max_lag > 0 or term_cfg.history_length > 0
                for term_cfg in self._group_obs_term_cfgs[group_name]
            )
            if (
                self._group_obs_concatenate[group_name]
                and self._group_obs_concatenate_dim[group_name] in (-1, 1)
                and group_raw_2d_ok
                and group_initial_dtypes
                and len(set(group_initial_dtypes)) == 1
                and all(len(d) == 1 for d in self._group_obs_term_dim[group_name])
            ):
                slices: list[tuple[int, int, int]] = []
                offset = 0
                for term_dim, hist_count in zip(
                    self._group_obs_term_dim[group_name],
                    group_term_history_counts,
                    strict=True,
                ):
                    width = int(term_dim[0])
                    slices.append((offset, width, hist_count))
                    offset += width
                self._group_obs_2d_concat_layout[group_name] = (
                    offset,
                    group_initial_dtypes[0],
                    slices,
                )

        # Cross-group sharing of identical term computations (issue #1351):
        # within one compute() call, terms with the same func and params yield
        # the same raw output, so later groups reuse the first group's result.
        # Class-based terms (possibly stateful per call) and terms with
        # unhashable params are never shared.
        self._group_obs_term_share: dict[str, dict[str, tuple]] = {}
        for share_group, share_terms in self._group_obs_term_cfgs.items():
            share_entry: dict[str, tuple] = {}
            for share_name, share_cfg in zip(
                self._group_obs_term_names[share_group], share_terms, strict=False
            ):
                func = share_cfg.func
                if hasattr(func, "reset") and callable(func.reset):
                    continue
                try:
                    share_key = (func, tuple(sorted(share_cfg.params.items())))
                    hash(share_key)
                except TypeError:
                    continue
                share_entry[share_name] = share_key
            self._group_obs_term_share[share_group] = share_entry
