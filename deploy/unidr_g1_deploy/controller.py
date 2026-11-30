"""Transport-independent finite-state controller.

States follow unitree_rl_lab: PASSIVE (damping) -> FIXSTAND (interpolate to the clip's
first frame) -> MIMIC (policy at 50 Hz) -> END (stand interpolation or damping).
With a locomotion policy, LOCO (stand/walk at zero command) can be entered from FIXSTAND or
END, MIMIC can start directly from LOCO, and the clip can end back in LOCO.
``tick`` is called at the motor-command rate (500 Hz on hardware); the policy runs every
``control_dt / tick_dt`` ticks and the joint target is held in between, like the
zero-order hold of the 200 Hz training simulator.

Any missing/stale state, non-finite value, policy error or excessive tilt drops to PASSIVE.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .bundle import OnnxPolicy, PolicyBundle
from .g1 import FIXSTAND_KD, FIXSTAND_KP, NUM_JOINTS, PASSIVE_KD
from .math3d import quat_normalize, tilt_angle
from .observation import ObservationBuilder, RobotState


class Mode(str, Enum):
    PASSIVE = "passive"
    FIXSTAND = "fixstand"
    MIMIC = "mimic"
    END = "end"
    LOCO = "loco"


@dataclass
class MotorCommand:
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    dq: np.ndarray = field(default_factory=lambda: np.zeros(NUM_JOINTS))
    tau: np.ndarray = field(default_factory=lambda: np.zeros(NUM_JOINTS))


@dataclass
class ControllerConfig:
    tick_dt: float = 0.002
    fixstand_duration: float = 3.0
    start_frame: int = 0
    end_frame: int | None = None  # last reference frame the policy tracks; None = clip end
    end_mode: str = "stand"  # "stand", "passive" or "loco" (needs a locomotion policy)
    end_duration: float = 2.0
    align_heading: bool = True
    # rad, unitree_rl_lab bad_orientation. None disables it: a flip passes through
    # inversion, so flips need a phase-aware check instead (not implemented yet).
    max_tilt: float | None = 1.0
    max_start_tilt: float = 0.35  # rad
    max_start_joint_error: float = 0.3  # rad, robot vs clip start pose before MIMIC
    # PD targets are sent as the policy computed them, like UniLab training: flip policies
    # command targets beyond the joint limits to get peak torque. Clipping to the soft limits
    # changes that behaviour (the flip then under-rotates); kept only as an explicit opt-in.
    clip_targets: bool = False
    state_timeout: float = 0.1  # s
    fixstand_kp: np.ndarray = field(default_factory=lambda: FIXSTAND_KP.copy())
    fixstand_kd: np.ndarray = field(default_factory=lambda: FIXSTAND_KD.copy())

    def validate(self, bundle: PolicyBundle) -> None:
        decimation = bundle.control_dt / self.tick_dt
        if abs(decimation - round(decimation)) > 1e-9 or round(decimation) < 1:
            raise ValueError("control_dt must be an integer multiple of tick_dt")
        last = bundle.reference.num_frames - 1
        end = last if self.end_frame is None else self.end_frame
        if not 0 <= self.start_frame < end <= last:
            raise ValueError(f"Need 0 <= start_frame < end_frame <= {last}")
        if self.end_mode not in ("stand", "passive", "loco"):
            raise ValueError("end_mode must be 'stand', 'passive' or 'loco'")


def _or_nan(value: np.ndarray | None) -> np.ndarray:
    return np.full(NUM_JOINTS, np.nan) if value is None else np.asarray(value, dtype=np.float64)


class StepLog:
    """Per-policy-step record, saved as NPZ for offline metrics."""

    KEYS = (
        "time",
        "frame",
        "obs",
        "action",
        "target",
        "pelvis_quat",
        "gyro",
        "joint_pos",
        "joint_vel",
        "state_age",
        "inference_ms",
        "motor_temperature",
        "motor_tau_est",
    )

    def __init__(self) -> None:
        self.rows: dict[str, list] = {k: [] for k in self.KEYS}
        self.events: list[dict] = []

    def add(self, **row) -> None:
        for key in self.KEYS:
            self.rows[key].append(np.asarray(row[key]))

    def event(self, now: float, mode: Mode, reason: str) -> None:
        self.events.append({"time": now, "mode": mode.value, "reason": reason})

    def arrays(self) -> dict[str, np.ndarray]:
        out = {}
        for key, values in self.rows.items():
            out[key] = np.stack(values) if values else np.zeros((0,))
        return out


class MotionController:
    def __init__(
        self,
        bundle: PolicyBundle,
        policy: OnnxPolicy | None = None,
        config: ControllerConfig | None = None,
        locomotion=None,
    ):
        self.bundle = bundle
        self.config = config or ControllerConfig()
        self.config.validate(bundle)
        self.policy = policy or OnnxPolicy(bundle)
        self.locomotion = locomotion
        if self.config.end_mode == "loco" and locomotion is None:
            raise ValueError("end_mode 'loco' needs a locomotion policy")
        self.builder = ObservationBuilder(bundle)
        self.decimation = int(round(bundle.control_dt / self.config.tick_dt))
        ref = bundle.reference
        self.end_frame = (
            ref.num_frames - 1 if self.config.end_frame is None else self.config.end_frame
        )
        self.start_pose = ref.joint_pos[self.config.start_frame].copy()
        self.log = StepLog()
        self.mode = Mode.PASSIVE
        self.reason = "init"
        self._pending: str | None = None
        self._enter_time = 0.0
        self._interp_from = np.zeros(NUM_JOINTS)
        self._interp_to = np.zeros(NUM_JOINTS)
        self._interp_duration = 1.0
        self._target = np.zeros(NUM_JOINTS)
        self._last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._frame = self.config.start_frame
        self._tick = 0
        self._last_q = np.zeros(NUM_JOINTS)
        self.completed = False

    # ------------------------------------------------------------------ requests
    def request(self, event: str) -> None:
        """Operator request: 'stand', 'loco', 'start' or 'passive' (applied on the next tick)."""
        if event not in ("stand", "loco", "start", "passive"):
            raise ValueError(f"Unknown request {event!r}")
        self._pending = event

    @property
    def frame(self) -> int:
        return self._frame

    # ---------------------------------------------------------------- internals
    def _enter(self, mode: Mode, now: float, reason: str) -> None:
        self.mode, self.reason, self._enter_time = mode, reason, now
        self.log.event(now, mode, reason)

    def _passive(self, now: float, reason: str) -> None:
        if self.mode is not Mode.PASSIVE:
            self._enter(Mode.PASSIVE, now, reason)

    def _interp(self, now: float) -> np.ndarray:
        if self._interp_duration <= 0.0:
            return self._interp_to.copy()
        ratio = np.clip((now - self._enter_time) / self._interp_duration, 0.0, 1.0)
        return (1.0 - ratio) * self._interp_from + ratio * self._interp_to

    def _start_mimic(self, state: RobotState, now: float) -> str | None:
        if self.mode not in (Mode.FIXSTAND, Mode.LOCO):
            return "start ignored: not in FIXSTAND or LOCO"
        if self.mode is Mode.FIXSTAND and now - self._enter_time < self.config.fixstand_duration:
            return "start ignored: FIXSTAND interpolation not finished"
        tilt = tilt_angle(quat_normalize(state.pelvis_quat))
        if tilt > self.config.max_start_tilt:
            return f"start refused: pelvis tilt {tilt:.3f} rad"
        error = float(np.max(np.abs(state.joint_pos - self.start_pose)))
        # From LOCO the robot balances itself in the locomotion stance; the joint-error check
        # is the operator's choice there (reported, not enforced).
        if self.mode is Mode.FIXSTAND and error > self.config.max_start_joint_error:
            return f"start refused: joint error {error:.3f} rad to clip start pose"
        self._frame = self.config.start_frame
        self._last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.builder.reset()
        self._tick = 0
        self.completed = False
        if self.config.align_heading:
            self.builder.align_heading(state, self._frame)
        source = self.mode.value
        self._enter(
            Mode.MIMIC, now, f"start at frame {self._frame} from {source} (joint error {error:.3f})"
        )
        return None

    def _enter_loco(self, state: RobotState, now: float, reason: str) -> None:
        self.locomotion.reset(state)
        self._tick = 0
        self._enter(Mode.LOCO, now, reason)

    def _policy_step(self, state: RobotState, now: float) -> None:
        begin = time.perf_counter()
        obs = self.builder.build(state, self._frame, self._last_action)
        action = self.policy(obs)
        if not np.isfinite(action).all():
            raise FloatingPointError("policy produced non-finite actions")
        target = self.bundle.action_scale * action + self.bundle.action_offset
        if self.config.clip_targets:
            target = np.clip(target, self.bundle.joint_limits[:, 0], self.bundle.joint_limits[:, 1])
        self.log.add(
            time=now,
            frame=self._frame,
            obs=obs,
            action=action,
            target=target,
            pelvis_quat=state.pelvis_quat,
            gyro=state.gyro,
            joint_pos=state.joint_pos,
            joint_vel=state.joint_vel,
            state_age=now - state.stamp,
            inference_ms=1e3 * (time.perf_counter() - begin),
            motor_temperature=_or_nan(state.motor_temperature),
            motor_tau_est=_or_nan(state.motor_tau_est),
        )
        self._target = target
        self._last_action = action
        self._frame += 1

    # --------------------------------------------------------------------- tick
    def tick(self, state: RobotState | None, now: float) -> MotorCommand:
        pending, self._pending = self._pending, None
        try:
            if state is None or now - state.stamp > self.config.state_timeout:
                self._passive(now, "robot state missing or stale")
            else:
                state.validate()
                self._last_q = np.asarray(state.joint_pos, dtype=np.float64).copy()
                self._update(state, now, pending)
        except Exception as error:  # every failure ends in damping, never in a held target
            self._passive(now, f"error: {type(error).__name__}: {error}")
        return self._command()

    def _update(self, state: RobotState, now: float, pending: str | None) -> None:
        if pending == "passive":
            self._passive(now, "operator")
            return
        if self.mode in (Mode.MIMIC, Mode.END, Mode.LOCO) and self.config.max_tilt is not None:
            tilt = tilt_angle(quat_normalize(state.pelvis_quat))
            if tilt > self.config.max_tilt:
                self._passive(now, f"tilt {tilt:.3f} rad > {self.config.max_tilt}")
                return
        if pending == "stand" and self.mode in (Mode.PASSIVE, Mode.END):
            self._interp_from = self._last_q.copy()
            self._interp_to = self.start_pose
            self._interp_duration = self.config.fixstand_duration
            self._enter(Mode.FIXSTAND, now, "operator")
        elif pending == "loco":
            if self.locomotion is None:
                self.log.event(now, self.mode, "loco ignored: no locomotion policy")
            elif self.mode in (Mode.FIXSTAND, Mode.END):
                self._enter_loco(state, now, "operator")
        elif pending == "start":
            refusal = self._start_mimic(state, now)
            if refusal is not None:
                self.log.event(now, self.mode, refusal)

        if self.mode is Mode.FIXSTAND:
            self._target = self._interp(now)
        elif self.mode is Mode.MIMIC:
            if self._tick % self.decimation == 0:
                if self._frame >= self.end_frame:
                    self._finish(state, now)
                else:
                    self._policy_step(state, now)
            self._tick += 1
        elif self.mode is Mode.END:
            self._target = self._interp(now)
        elif self.mode is Mode.LOCO:
            if self._tick % self.decimation == 0:
                self._target = self.locomotion.step(state)
            self._tick += 1

    def _finish(self, state: RobotState, now: float) -> None:
        self.completed = True
        if self.config.end_mode == "loco":
            self._enter_loco(state, now, f"clip end at frame {self._frame}")
            self._target = self.locomotion.step(state)
            return
        if self.config.end_mode == "passive":
            self._passive(now, f"clip end at frame {self._frame}")
            return
        self._interp_from = self._target.copy()
        self._interp_to = self.start_pose.copy()  # same stance as before the start
        self._interp_duration = self.config.end_duration
        self._enter(Mode.END, now, f"clip end at frame {self._frame}")

    def _command(self) -> MotorCommand:
        if self.mode is Mode.PASSIVE:
            return MotorCommand(
                q=self._last_q.copy(), kp=np.zeros(NUM_JOINTS), kd=PASSIVE_KD.copy()
            )
        if self.mode is Mode.MIMIC:
            return MotorCommand(
                q=self._target.copy(), kp=self.bundle.kp.copy(), kd=self.bundle.kd.copy()
            )
        if self.mode is Mode.LOCO:
            return MotorCommand(
                q=self._target.copy(), kp=self.locomotion.kp.copy(), kd=self.locomotion.kd.copy()
            )
        return MotorCommand(
            q=self._target.copy(),
            kp=self.config.fixstand_kp.copy(),
            kd=self.config.fixstand_kd.copy(),
        )
