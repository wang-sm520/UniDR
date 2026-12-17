"""Dual-motion (Walk + Dance + Flip) controller for G1 29-DoF live deployment.

State machine:
  PASSIVE  --[L2 + up / s]--> FIXSTAND (3.0 s smooth interp to official upright pose)
  FIXSTAND --[L1 + up / w]--> LOCO     (Unitree official velocity/balance policy)
  LOCO     --[F1 + A  / d]--> DANCE    (154-D / 839-D dance policy -> auto returns LOCO)
  LOCO     --[F1 + X  / f]--> FLIP     (839-D backflip policy, inversion allowed -> auto returns LOCO)
  DANCE/FLIP --[L1 + up / w]-> LOCO    (early abort back to active balance)
  ANY      --[L2 + B  / p]--> PASSIVE  (immediate damping kp=0, kd=3)
"""

from __future__ import annotations

import dataclasses
import gc
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from unidr_g1_deploy.bundle import OnnxPolicy, PolicyBundle, load_bundle
from unidr_g1_deploy.controller import ControllerConfig, Mode, MotorCommand, MotionController
from unidr_g1_deploy.g1 import NUM_JOINTS, REMOTE_BUTTONS, RemoteState
from unidr_g1_deploy.locomotion import LocomotionPolicy
from unidr_g1_deploy.observation import ObservationBuilder, RobotState

# Unitree official unitree_rl_lab G1 29-DoF upright FixStand pose (SDK motor order).
OFFICIAL_FIXSTAND_POSE = np.array(
    [
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,       # left leg
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,       # right leg
        0.0, 0.0, 0.0,                         # waist
        0.0, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0,  # left arm
        0.0, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0,  # right arm
    ],
    dtype=np.float64,
)

STOP_CHORD = frozenset(("L2", "B"))
BASE_CHORDS = {
    "stand": frozenset(("L2", "up")),
    "loco": frozenset(("L1", "up")),
}
DEFAULT_LAYOUT = {
    "dance": ["F1", "A"],
    "flip": ["F1", "X"],
}


def _tilt_from_quat_tuple(q: tuple[float, float, float, float]) -> float:
    w, x, y, z = q
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm < 1e-6:
        return math.pi
    inv = 1.0 / norm
    w *= inv
    x *= inv
    y *= inv
    z *= inv
    # world +z in body frame has z-component: 1 - 2*(x^2 + y^2) = w^2 - x^2 - y^2 + z^2
    cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.acos(cos_t)


def _make_single_thread_locomotion(policy_dir: str | Path) -> LocomotionPolicy:
    """Create LocomotionPolicy with single-threaded ONNX Runtime and warmup."""
    import onnxruntime as ort

    gait = LocomotionPolicy(policy_dir)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    gait._session = ort.InferenceSession(
        str(Path(policy_dir) / "exported" / "policy.onnx"),
        opts,
        providers=["CPUExecutionProvider"],
    )
    # Warmup inference to eliminate first-step JIT/allocation latency.
    dummy = np.zeros((1, gait._dim), dtype=np.float32)
    gait._session.run(None, {gait._input: dummy})
    return gait


def _warmup_motion_policy(bundle: PolicyBundle, policy: OnnxPolicy) -> None:
    dummy = np.zeros(bundle.obs_dim, dtype=np.float32)
    policy(dummy)


class ChordBindings:
    """Edge-triggered handset chord decoder with immediate un-debounced STOP."""

    def __init__(self, layout: dict[str, list[str]]) -> None:
        self.by_buttons: dict[frozenset[str], str] = {
            chord: name for name, chord in BASE_CHORDS.items()
        }
        if set(layout) != {"dance", "flip"}:
            raise ValueError("Layout must specify both 'dance' and 'flip'")
        for name, keys in layout.items():
            chord = frozenset(keys)
            if (
                len(chord) != 2
                or len(keys) != 2
                or not chord <= REMOTE_BUTTONS.keys()
                or chord == STOP_CHORD
                or chord in self.by_buttons
            ):
                raise ValueError(f"Unknown or conflicting {name} chord: {keys}")
            self.by_buttons[chord] = name
        self.layout = {k: list(v) for k, v in layout.items()}
        self.armed = False

    def reset(self) -> None:
        # Require full button release after startup, stale stream, or trigger.
        self.armed = False

    def read(self, buttons: frozenset[str]) -> str | None:
        if STOP_CHORD <= buttons:
            self.reset()
            return "passive"
        if not buttons:
            self.armed = True
            return None
        if self.armed and len(buttons) >= 2:
            self.armed = False
            return self.by_buttons.get(buttons)
        return None


def parse_chord_arg(spec: str) -> list[str]:
    parts = [p.strip() for p in spec.split("+") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected 2-key chord like 'F1+A', got {spec!r}")
    return parts


class G1LiveController:
    """Low-jitter dual-motion live controller built on unidr_g1_deploy."""

    def __init__(
        self,
        walk_dir: str | Path,
        dance_bundle_dir: str | Path,
        flip_bundle_dir: str | Path,
        *,
        layout: dict[str, list[str]] | None = None,
        max_tilt: float | None = 1.0,
        allow_flip_inversion: bool = True,
        fixstand_duration: float = 3.0,
        tick_dt: float = 0.010,
        stick_deadzone: float = 0.08,
        stick_smooth_alpha: float = 0.25,
        center_hold_s: float = 0.5,
        verify_hashes: bool = True,
        manage_gc: bool = True,
        flip_start_frame: int = 0,
        flip_end_frame: int | None = None,
        flip_stand_only_s: float | None = None,
        flip_stand_frame: int = 200,
    ) -> None:
        self.bindings = ChordBindings(layout or DEFAULT_LAYOUT)
        self.motions: dict[str, tuple[PolicyBundle, OnnxPolicy]] = {}
        self.flip_stand_only_s = (
            float(flip_stand_only_s)
            if flip_stand_only_s is not None and flip_stand_only_s > 0.0
            else None
        )
        self.flip_stand_frame = int(flip_stand_frame)
        for name, path in (("dance", dance_bundle_dir), ("flip", flip_bundle_dir)):
            bundle = load_bundle(path, verify_hashes=verify_hashes)
            if abs(bundle.control_dt - 0.02) > 1e-12:
                raise ValueError(f"{name} bundle control_dt must be 0.02s, got {bundle.control_dt}")
            if name == "flip" and self.flip_stand_only_s is not None:
                bundle = dataclasses.replace(
                    bundle,
                    reference=bundle.reference.stand_hold(
                        self.flip_stand_frame, self.flip_stand_only_s
                    ),
                )
            policy = OnnxPolicy(bundle)
            _warmup_motion_policy(bundle, policy)
            self.motions[name] = (bundle, policy)

        flip_n = self.motions["flip"][0].reference.num_frames
        start_f = 0 if self.flip_stand_only_s is not None else int(flip_start_frame)
        end_f = (
            flip_n - 1
            if (self.flip_stand_only_s is not None or flip_end_frame is None)
            else int(flip_end_frame)
        )
        if not (0 <= start_f < end_f <= flip_n - 1):
            raise ValueError(
                f"Invalid flip frame range [{start_f}, {end_f}] for {flip_n}-frame clip"
            )
        self.flip_start_frame = start_f
        self.flip_end_frame = end_f

        self.gait = _make_single_thread_locomotion(walk_dir)
        cfg = yaml.safe_load((Path(walk_dir) / "params" / "deploy.yaml").read_text())
        vel_ranges = cfg["commands"]["base_velocity"]["ranges"]
        self.ranges = np.array(
            [vel_ranges[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")],
            dtype=np.float64,
        )

        self.allow_flip_inversion = (
            False if self.flip_stand_only_s is not None else allow_flip_inversion
        )
        self.base_max_tilt = max_tilt
        self.stick_deadzone = float(stick_deadzone)
        self.stick_smooth_alpha = float(stick_smooth_alpha)
        self.center_hold_s = float(center_hold_s)
        self.manage_gc = bool(manage_gc)
        self._gc_paused = False

        self.skill = "dance"
        self.ctrl = MotionController(
            *self.motions[self.skill],
            config=ControllerConfig(
                tick_dt=tick_dt,
                end_mode="loco",
                fixstand_duration=fixstand_duration,
                max_tilt=max_tilt,
            ),
            locomotion=self.gait,
        )
        # Always stand up into the official symmetrical upright Unitree FixStand pose.
        self.ctrl.start_pose = OFFICIAL_FIXSTAND_POSE.copy()

        self.centered_since: float | None = None
        self.stood_at: float | None = None
        self._filtered_axes = np.zeros(3, dtype=np.float64)
        self._cached_cmd: MotorCommand | None = None
        self._pending_keyboard: str | None = None
        self._was_in_mimic = False

    @property
    def mode(self) -> str:
        return self.skill if self.ctrl.mode is Mode.MIMIC else self.ctrl.mode.value

    def request_keyboard(self, event: str) -> None:
        """Queue a terminal keyboard event ('stand', 'loco', 'dance', 'flip', 'passive')."""
        if event not in ("stand", "loco", "dance", "flip", "passive"):
            raise ValueError(f"Unknown keyboard event: {event!r}")
        self._pending_keyboard = event

    def _sync_gc(self) -> None:
        if not self.manage_gc:
            return
        in_mimic = self.ctrl.mode is Mode.MIMIC
        if in_mimic and not self._gc_paused:
            gc.disable()
            self._gc_paused = True
        elif not in_mimic and self._gc_paused:
            gc.enable()
            self._gc_paused = False

    def restore_gc(self) -> None:
        if self._gc_paused:
            gc.enable()
            self._gc_paused = False

    def step(
        self,
        now: float,
        state_stamp: float,
        remote: RemoteState | None,
        pelvis_quat_tuple: tuple[float, float, float, float] | None,
        get_full_state: Callable[[], RobotState | None],
    ) -> tuple[MotorCommand, str | None, bool]:
        """Run one 500 Hz control tick.

        Returns (cmd, event_note, ran_policy_step).
        On the 9 intermediate 2 ms hold ticks of LOCO/MIMIC (when no event,
        fresh state, and tilt ok), skips full 29-joint decoding and returns the
        cached MotorCommand object so publish() skips redundant CRC calculation.
        """
        kb_event, self._pending_keyboard = self._pending_keyboard, None

        fresh = (
            remote is not None
            and pelvis_quat_tuple is not None
            and 0.0 <= (now - state_stamp) <= self.ctrl.config.state_timeout
        )

        raw_axes = np.zeros(3, dtype=np.float64)
        event: str | None = None
        if fresh:
            # Official unitree_rl_lab velocity sign convention: (+ly, -lx, -rx).
            raw_axes[0] = remote.ly
            raw_axes[1] = -remote.lx
            raw_axes[2] = -remote.rx
            if not (np.isfinite(raw_axes).all() and math.isfinite(remote.ry)):
                fresh = False
        if fresh:
            handset_event = self.bindings.read(remote.buttons)
            # Handset STOP always wins over keyboard; otherwise handset takes priority over keyboard.
            if handset_event == "passive" or kb_event == "passive":
                event = "passive"
            else:
                event = handset_event or kb_event
        else:
            self.bindings.reset()
            self.centered_since = None
            self._filtered_axes.fill(0.0)
            event = "passive"

        raw_axes = np.where(
            np.abs(raw_axes) <= self.stick_deadzone, 0.0, np.clip(raw_axes, -1.0, 1.0)
        )

        in_walk = self.ctrl.mode is Mode.LOCO
        in_mimic = self.ctrl.mode is Mode.MIMIC

        if in_walk and fresh and not np.any(raw_axes):
            if self.centered_since is None:
                self.centered_since = now
        else:
            self.centered_since = None
            if not in_walk:
                self._filtered_axes.fill(0.0)

        # Fast path for the 9/10 intermediate 2 ms hold ticks in LOCO / MIMIC:
        can_fast_hold = (
            fresh
            and event is None
            and (in_walk or in_mimic)
            and self._cached_cmd is not None
            and (self.ctrl._tick % self.ctrl.decimation != 0)
        )
        if can_fast_hold:
            # Still verify tilt guard at full 500 Hz whenever tilt guard is active!
            tilt_guard_active = (
                self.base_max_tilt is not None
                and not (in_mimic and self.skill == "flip" and self.allow_flip_inversion)
            )
            if not tilt_guard_active or _tilt_from_quat_tuple(pelvis_quat_tuple) <= self.base_max_tilt:
                self.ctrl._tick += 1
                return self._cached_cmd, None, False

        # Full tick path (50 Hz policy step, FIXSTAND, PASSIVE, transition, or safety trigger).
        state = get_full_state() if fresh else None
        if state is None:
            fresh = False
            event = "passive"

        # Update smoothed locomotion velocity command on 50 Hz LOCO ticks.
        if in_walk and fresh:
            alpha = self.stick_smooth_alpha
            self._filtered_axes = (1.0 - alpha) * self._filtered_axes + alpha * raw_axes
            if not np.any(raw_axes) and float(np.max(np.abs(self._filtered_axes))) < 1e-3:
                self._filtered_axes.fill(0.0)
            self.gait.command[:] = self._filtered_axes * np.where(
                self._filtered_axes >= 0.0, self.ranges[:, 1], -self.ranges[:, 0]
            )
        else:
            self.gait.command[:] = 0.0

        before = self.ctrl.mode
        note: str | None = event
        early_abort_to_loco = False

        if event in self.motions:
            if (
                in_walk
                and self.centered_since is not None
                and (now - self.centered_since) >= self.center_hold_s
            ):
                self.skill = event
                bundle, policy = self.motions[event]
                start_f = self.flip_start_frame if event == "flip" else 0
                end_f = self.flip_end_frame if event == "flip" else (bundle.reference.num_frames - 1)
                self.ctrl.bundle = bundle
                self.ctrl.policy = policy
                self.ctrl.builder = ObservationBuilder(bundle)
                self.ctrl.config.start_frame = start_f
                self.ctrl.start_pose = bundle.reference.joint_pos[start_f].copy()
                self.ctrl.end_frame = end_f
                self.ctrl.request("start")
            else:
                note = "ignored: enter LOCO and center stick for 0.5s first"
        elif event == "loco":
            if before is Mode.FIXSTAND:
                if (
                    self.stood_at is not None
                    and (now - self.stood_at) >= self.ctrl.config.fixstand_duration
                ):
                    self.ctrl.request("loco")
                else:
                    note = "ignored: wait for 3s FixStand interpolation to finish"
            elif before is Mode.MIMIC and state is not None:
                early_abort_to_loco = True
            elif before is Mode.END:
                self.ctrl.request("loco")
            else:
                note = "ignored: stand up first (L2+up)"
        elif event == "stand":
            if before in (Mode.PASSIVE, Mode.END):
                self.ctrl.start_pose = OFFICIAL_FIXSTAND_POSE.copy()
                self.ctrl.request("stand")
            else:
                note = f"ignored: already in {self.mode}"
        elif event == "passive":
            self.ctrl.request("passive")

        obs_before = len(self.ctrl.log.rows["obs"])
        will_run_loco = before is Mode.LOCO and (self.ctrl._tick % self.ctrl.decimation == 0)

        # Configure per-mode tilt guard cleanly: allow inversion ONLY once actively executing FLIP.
        saved_max_tilt = self.ctrl.config.max_tilt
        try:
            if early_abort_to_loco and state is not None:
                self._filtered_axes.fill(0.0)
                self.gait.command[:] = 0.0
                self.ctrl.config.max_tilt = self.base_max_tilt
                self.ctrl._enter_loco(state, now, "operator abort to loco")
                cmd = self.ctrl.tick(state, now)
                will_run_loco = True
            else:
                if before is Mode.MIMIC and self.skill == "flip" and self.allow_flip_inversion:
                    self.ctrl.config.max_tilt = None
                else:
                    self.ctrl.config.max_tilt = self.base_max_tilt
                cmd = self.ctrl.tick(state if fresh else None, now)
        finally:
            self.ctrl.config.max_tilt = saved_max_tilt
            # Always keep FixStand target restored to the official upright stance.
            if self.ctrl.mode is not Mode.MIMIC:
                self.ctrl.start_pose = OFFICIAL_FIXSTAND_POSE.copy()

        if self.ctrl.mode != before:
            self.stood_at = now if self.ctrl.mode is Mode.FIXSTAND else None
            self.centered_since = None
            if self.ctrl.mode is Mode.LOCO:
                self._filtered_axes.fill(0.0)
                self.gait.command[:] = 0.0

        self._sync_gc()
        self._cached_cmd = cmd
        ran_mimic = len(self.ctrl.log.rows["obs"]) > obs_before
        ran_loco = (self.ctrl.mode is Mode.LOCO) and (will_run_loco or before is not Mode.LOCO)
        ran_policy = ran_mimic or ran_loco
        return cmd, note, ran_policy

    def summary_info(self) -> dict:
        dance_b, _ = self.motions["dance"]
        flip_b, _ = self.motions["flip"]
        return {
            "layout": self.bindings.layout,
            "dance": {
                "obs_dim": dance_b.obs_dim,
                "imu_frame": dance_b.imu_frame,
                "frames": dance_b.reference.num_frames,
                "duration_s": dance_b.reference.duration,
                "sha256": dance_b.checkpoint_sha256[:12],
            },
            "flip": {
                "obs_dim": flip_b.obs_dim,
                "imu_frame": flip_b.imu_frame,
                "frames": flip_b.reference.num_frames,
                "start_frame": self.flip_start_frame,
                "end_frame": self.flip_end_frame,
                "duration_s": round((self.flip_end_frame - self.flip_start_frame) / flip_b.reference.fps, 3),
                "stand_only": self.flip_stand_only_s is not None,
                "stand_frame": self.flip_stand_frame if self.flip_stand_only_s is not None else None,
                "sha256": flip_b.checkpoint_sha256[:12],
            },
            "allow_flip_inversion": self.allow_flip_inversion,
            "max_tilt": self.base_max_tilt,
        }


def load_layout(path: Path | None, dance_keys: str | None = None, flip_keys: str | None = None) -> dict[str, list[str]]:
    layout = json.loads(path.read_text()) if path is not None else dict(DEFAULT_LAYOUT)
    if dance_keys:
        layout["dance"] = parse_chord_arg(dance_keys)
    if flip_keys:
        layout["flip"] = parse_chord_arg(flip_keys)
    return layout
