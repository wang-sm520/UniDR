"""Load and validate an exported UniLab motion-policy bundle (``export_motion_policy.py``).

The bundle directory holds ``manifest.json``, ``policy.onnx`` (observation normalizer
embedded), ``reference_motion.npz`` and ``run_config.json``. Everything the runtime needs is
read from the manifest. Only observation terms that a robot can measure are accepted (no
base linear velocity, no anchor position); anything else is rejected instead of being
adapted silently.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .g1 import G1_29DOF_JOINT_NAMES, NUM_JOINTS, WAIST_PITCH, WAIST_YAW
from .math3d import quat_conj, quat_mul, quat_normalize, quat_slerp, torso_quat, yaw_quat

TASK_NAMES = ("G1MotionTrackingDeploy", "G1FlipTracking")
_MT = "unilab.tasks.motion_tracking.common.manager_terms"
# Supported actor terms: name -> (width, owner func, owner params). Order comes from the
# manifest; ``projected_gravity`` is optional (154-D without it, 157-D with it).
KNOWN_TERMS = {
    "command": (58, "unilab.envs.mdp.generated_commands", {"command_name": "motion"}),
    "motion_anchor_ori_b": (6, f"{_MT}.motion_anchor_ori_b", {"command_name": "motion"}),
    "base_ang_vel": (3, "unilab.envs.mdp.builtin_sensor", {"sensor_name": "pelvis_gyro"}),
    "joint_pos": (29, f"{_MT}.motion_joint_pos_rel", {"command_name": "motion"}),
    "joint_vel": (29, "unilab.envs.mdp.joint_vel_rel", None),
    "actions": (29, "unilab.envs.mdp.last_action", None),
    "projected_gravity": (3, "unilab.envs.mdp.projected_gravity", None),
}
REQUIRED_TERMS = frozenset(KNOWN_TERMS) - {"projected_gravity"}
_MIMIC = "unilab.tasks.motion_tracking.common.mimic_observations"
FUTURE_STEPS = (-8, -4, -2, 0, 1, 2, 3, 4)
HISTORY_LAGS = (0, 1, 2, 3, 4, 8, 16)
MIMIC_TERMS = {
    "ref_joint_pos_future": (232, f"{_MIMIC}.ref_joint_pos_future"),
    "ref_root_ori_future_b": (48, f"{_MIMIC}.ref_root_ori_future_b"),
    "ref_root_pos_future_local": (24, f"{_MIMIC}.ref_root_pos_future_local"),
    "root_ang_vel_history": (21, "unilab.envs.mdp.builtin_sensor"),
    "projected_gravity_history": (21, "unilab.envs.mdp.projected_gravity"),
    "joint_pos_history": (203, f"{_MT}.motion_joint_pos_rel"),
    "joint_vel_history": (203, "unilab.envs.mdp.joint_vel_rel"),
    "prev_actions": (87, "unilab.envs.mdp.last_action"),
}


@dataclass(frozen=True)
class ObsTerm:
    name: str
    offset: int
    width: int
    future_steps: tuple[int, ...] = ()
    history_lags: tuple[int, ...] = ()


def _is_valid_train_noise(noise: object) -> bool:
    if noise is None:
        return True
    if not isinstance(noise, dict):
        return False
    if noise.get("_target_") != "unilab.managers._noise.UniformNoiseCfg":
        return False
    if noise.get("operation", "add") != "add":
        return False
    n_min = noise.get("n_min")
    n_max = noise.get("n_max")
    if isinstance(n_min, bool) or isinstance(n_max, bool):
        return False
    if not isinstance(n_min, (int, float)) or not isinstance(n_max, (int, float)):
        return False
    return bool(np.isfinite(n_min) and np.isfinite(n_max) and n_min <= n_max)


def _is_torso_gravity_params(params: object) -> bool:
    if not isinstance(params, dict) or set(params) != {"asset_cfg"}:
        return False
    asset_cfg = params["asset_cfg"]
    if not isinstance(asset_cfg, dict):
        return False
    if asset_cfg.get("_target_") != "unilab.managers.SceneEntityCfg":
        return False
    if asset_cfg.get("name") != "robot":
        return False
    body_names = asset_cfg.get("body_names")
    if body_names not in ("torso_link", ["torso_link"], ("torso_link",)):
        return False
    allowed_keys = {"_target_", "name", "body_names"}
    return set(asset_cfg) <= allowed_keys


def infer_imu_frame(manifest: dict) -> str:
    declared = manifest.get("imu_frame")
    if declared is not None:
        if declared not in ("pelvis", "torso"):
            raise ValueError(f"Unsupported imu_frame {declared!r}; expected 'pelvis' or 'torso'")
        return str(declared)
    for term in manifest["input"]["layout"]:
        if term["name"] in ("root_ang_vel_history", "base_ang_vel"):
            sensor = (term["owner"].get("params") or {}).get("sensor_name")
            if sensor == "torso_gyro":
                return "torso"
            break
    return "pelvis"


def _parse_mimic_layout(manifest: dict) -> tuple[ObsTerm, ...]:
    layout = manifest["input"]["layout"]
    if [term["name"] for term in layout] != list(MIMIC_TERMS):
        raise ValueError("Mimic observations require the complete ordered eight-term layout")
    imu_frame = infer_imu_frame(manifest)
    torso = imu_frame == "torso"
    terms, offset = [], 0
    for term in layout:
        name = term["name"]
        width, func = MIMIC_TERMS[name]
        future = name.startswith("ref_")
        lags = () if future else (0, 1, 2) if name == "prev_actions" else HISTORY_LAGS
        owner = term["owner"]
        if owner["func"] != func:
            raise ValueError(f"Unexpected owner for {name}: {owner}")
        actual_params = owner.get("params")
        if name == "ref_joint_pos_future":
            expected_params: object = {
                "command_name": "motion",
                "future_steps": list(FUTURE_STEPS),
            }
            params_ok = actual_params == expected_params
        elif name in ("ref_root_ori_future_b", "ref_root_pos_future_local"):
            base_params = {"command_name": "motion", "future_steps": list(FUTURE_STEPS)}
            if torso:
                params_ok = actual_params == {**base_params, "body_name": "torso_link"}
            else:
                params_ok = actual_params in (base_params, {**base_params, "body_name": "pelvis"})
        elif name == "root_ang_vel_history":
            params_ok = actual_params == {
                "sensor_name": "torso_gyro" if torso else "pelvis_gyro"
            }
        elif name == "projected_gravity_history":
            params_ok = _is_torso_gravity_params(actual_params) if torso else actual_params is None
        elif name == "joint_pos_history":
            params_ok = actual_params == {"command_name": "motion"}
        else:
            params_ok = actual_params is None
        if not params_ok:
            raise ValueError(f"Unexpected owner for {name}: {owner}")
        if (
            not _is_valid_train_noise(owner.get("noise"))
            or any(owner.get(key) is not None for key in ("clip", "scale"))
            or any(
                owner.get(key, 0) != 0
                for key in (
                    "delay_min_lag",
                    "delay_max_lag",
                    "delay_hold_prob",
                    "delay_update_period",
                )
            )
        ):
            raise ValueError(f"Mimic term {name} must have no invalid noise, clip, scale or delay")
        capacity = 1 if future else max(lags) + 1
        if (
            term["offset"] != offset
            or term["width"] != width
            or term.get("size") != width
            or term["history_length"] != capacity
            or owner.get("flatten_history_dim", True) is not True
        ):
            raise ValueError(f"Unexpected offset/width/history for {name}")
        expected = {
            "flatten_order": "steps_then_components" if future else "lags_then_components",
            "reset_fill": "not_applicable"
            if future
            else "zeros"
            if name == "prev_actions"
            else "current_frame",
        }
        if future:
            expected.update(future_steps=list(FUTURE_STEPS), window_clamp="clip_boundaries")
            if name == "ref_root_pos_future_local":
                expected.update(
                    yaw_method="projected_yaw_quat",
                    x_axis_xy_threshold=0.1,
                    z_convention="absolute_height",
                )
            if owner.get("history_lags") is not None or owner.get("history_length", 0) > 1:
                raise ValueError(f"Unexpected owner history for {name}")
        else:
            expected.update(
                history_lags=list(lags),
                history_order="listed_lags_newest_first",
                history_storage="after_noise_clip_scale",
            )
            if owner.get("history_lags") != list(lags) or owner.get("history_length", 0) not in (
                0,
                capacity,
            ):
                raise ValueError(f"Unexpected owner history for {name}")
        if any(term.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected mimic layout semantics for {name}")
        terms.append(ObsTerm(name, offset, width, FUTURE_STEPS if future else (), lags))
        offset += width
    if manifest["input"]["shape"] != [1, offset]:
        raise ValueError("Manifest input width differs from its layout")
    return tuple(terms)


def parse_layout(manifest: dict) -> tuple[ObsTerm, ...]:
    if any(term["name"] in MIMIC_TERMS for term in manifest["input"]["layout"]):
        return _parse_mimic_layout(manifest)
    terms, offset = [], 0
    for term in manifest["input"]["layout"]:
        name = term["name"]
        if name not in KNOWN_TERMS:
            raise ValueError(f"Observation term {name!r} is not measurable by this runtime")
        width, func, params = KNOWN_TERMS[name]
        owner = term["owner"]
        if owner["func"] != func or owner.get("params") != params:
            raise ValueError(f"Unexpected owner for {name}: {owner}")
        if term["offset"] != offset or term["width"] != width or term["history_length"] != 1:
            raise ValueError(f"Unexpected offset/width/history for {name}")
        terms.append(ObsTerm(name, offset, width))
        offset += width
    names = [t.name for t in terms]
    if len(set(names)) != len(names) or not REQUIRED_TERMS <= set(names):
        raise ValueError(f"Observation terms {names} lack a required term or repeat one")
    if manifest["input"]["shape"] != [1, offset]:
        raise ValueError("Manifest input width differs from its layout")
    return tuple(terms)


ACTION_EQUATION = "target = scale * raw_action + offset + joint_default_bias - encoder_bias"
ANCHOR_FK_TOLERANCE = 1e-4


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ReferenceMotion:
    """Reference clip at the policy rate; frame ``k`` is the command at control step ``k``."""

    fps: int
    joint_pos: np.ndarray  # (N, 29)
    joint_vel: np.ndarray  # (N, 29)
    pelvis_quat: np.ndarray  # (N, 4) world
    anchor_quat: np.ndarray  # (N, 4) torso_link, world
    anchor_body_index: int
    pelvis_pos: np.ndarray | None = None  # (N, 3) world; optional for legacy constructors
    anchor_pos: np.ndarray | None = None  # (N, 3) torso_link, world; optional for legacy constructors

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])

    @property
    def duration(self) -> float:
        return (self.num_frames - 1) / self.fps

    @classmethod
    def load(cls, path: Path) -> ReferenceMotion:
        with np.load(path) as data:
            fps = int(np.asarray(data["fps"]).reshape(-1)[0])
            joint_pos = np.asarray(data["joint_pos"], dtype=np.float64)
            joint_vel = np.asarray(data["joint_vel"], dtype=np.float64)
            body_quat = np.asarray(data["body_quat_w"], dtype=np.float64)
            body_pos = np.asarray(data["body_pos_w"], dtype=np.float64)
        if joint_pos.ndim != 2 or joint_pos.shape[1] != NUM_JOINTS:
            raise ValueError(f"reference joint_pos must be (N, {NUM_JOINTS})")
        if (
            joint_vel.shape != joint_pos.shape
            or body_quat.shape[:1] != joint_pos.shape[:1]
            or body_pos.shape != (*body_quat.shape[:2], 3)
        ):
            raise ValueError("reference arrays have inconsistent frame counts")
        if not (
            np.isfinite(joint_pos).all()
            and np.isfinite(body_quat).all()
            and np.isfinite(body_pos).all()
        ):
            raise ValueError("reference motion contains non-finite values")
        # Bodies follow the MuJoCo model order; body 0 is the static world body, 1 the pelvis.
        if not (
            np.allclose(body_quat[:, 0], [1.0, 0.0, 0.0, 0.0]) and np.allclose(body_pos[:, 0], 0.0)
        ):
            raise ValueError("reference body 0 must be the world body (MuJoCo body order)")
        pelvis = quat_normalize(body_quat[:, 1])
        # The anchor is torso_link. Identify it as the stored body that equals the waist FK
        # of the stored pelvis; this also proves the FK used for the real robot is right.
        fk = torso_quat(pelvis, joint_pos[:, WAIST_YAW : WAIST_PITCH + 1])
        errors = []
        for index in range(2, body_quat.shape[1]):
            rel = quat_mul(quat_conj(fk), quat_normalize(body_quat[:, index]))
            errors.append(float(np.max(1.0 - np.abs(rel[:, 0]))))
        index = int(np.argmin(errors)) + 2
        if errors[index - 2] > ANCHOR_FK_TOLERANCE:
            raise ValueError(
                "No reference body matches the torso FK (pelvis * Rz Rx Ry); "
                f"best body {index} error {errors[index - 2]:.3g}"
            )
        return cls(
            fps,
            joint_pos,
            joint_vel,
            pelvis,
            quat_normalize(body_quat[:, index]),
            index,
            body_pos[:, 1],
            body_pos[:, index],
        )

    def frame(self, k: int) -> int:
        return int(min(max(k, 0), self.num_frames - 1))

    def with_prehold(self, seconds: float) -> ReferenceMotion:
        """Prepend the first frame with zero velocity: the policy balances the start pose
        (e.g. while the gantry is lowered) before the clip itself begins."""
        n = int(round(seconds * self.fps))
        if n < 1:
            raise ValueError("prehold must cover at least one frame")
        rep = lambda a: np.concatenate((np.repeat(a[:1], n, 0), a))  # noqa: E731
        vel = np.concatenate((np.zeros((n, NUM_JOINTS)), self.joint_vel))
        return ReferenceMotion(
            self.fps,
            rep(self.joint_pos),
            vel,
            rep(self.pelvis_quat),
            rep(self.anchor_quat),
            self.anchor_body_index,
            None if self.pelvis_pos is None else rep(self.pelvis_pos),
            None if self.anchor_pos is None else rep(self.anchor_pos),
        )

    def stand_hold(self, frame: int, seconds: float) -> ReferenceMotion:
        """Build a pure-standing clip by holding ``frame`` with zero joint velocity."""
        k = self.frame(frame)
        n = int(round(seconds * self.fps)) + 1
        if n < 2:
            raise ValueError("stand_hold must cover at least two frames")
        rep = lambda a: np.repeat(a[k : k + 1], n, axis=0).copy()  # noqa: E731
        vel = np.zeros((n, NUM_JOINTS), dtype=np.float64)
        return ReferenceMotion(
            self.fps,
            rep(self.joint_pos),
            vel,
            rep(self.pelvis_quat),
            rep(self.anchor_quat),
            self.anchor_body_index,
            None if self.pelvis_pos is None else rep(self.pelvis_pos),
            None if self.anchor_pos is None else rep(self.anchor_pos),
        )

    def with_hold(self, hold_seconds: float) -> ReferenceMotion:
        """Append the last frame with zero velocity (the policy keeps tracking the end pose)."""
        hold = int(round(hold_seconds * self.fps))
        if hold < 1:
            raise ValueError("hold_seconds must cover at least one frame")
        rep = lambda a: np.concatenate((a, np.repeat(a[-1:], hold, 0)))  # noqa: E731
        vel = np.concatenate((self.joint_vel, np.zeros((hold, NUM_JOINTS))))
        return ReferenceMotion(
            self.fps,
            rep(self.joint_pos),
            vel,
            rep(self.pelvis_quat),
            rep(self.anchor_quat),
            self.anchor_body_index,
            None if self.pelvis_pos is None else rep(self.pelvis_pos),
            None if self.anchor_pos is None else rep(self.anchor_pos),
        )

    def with_settle(self, blend_seconds: float, hold_seconds: float) -> ReferenceMotion:
        """Append a synthetic ending: blend back to the calm frame-0 pose, then hold it.

        The clip ends in mid-motion (joint speed up to ~8 rad/s); stopping the reference there
        makes the policy fall. The appended frames move every joint with a smoothstep from the
        last frame to frame 0, slerp the torso from its last orientation to frame 0's
        orientation turned to the final heading, and then hold with zero velocity. These
        frames were never seen in training: validate on the gantry before relying on them.
        """
        blend = int(round(blend_seconds * self.fps))
        hold = int(round(hold_seconds * self.fps))
        if blend < 1 or hold < 0:
            raise ValueError("settle needs blend_seconds >= one frame and hold_seconds >= 0")
        tau = np.arange(1, blend + 1) / blend
        s = (3.0 * tau**2 - 2.0 * tau**3)[:, None]
        q_end, q_start = self.joint_pos[-1], self.joint_pos[0]
        pos = np.concatenate(((1 - s) * q_end + s * q_start, np.repeat(q_start[None], hold, 0)))
        vel = np.gradient(np.concatenate((q_end[None], pos)), axis=0)[1:] * self.fps
        vel[blend:] = 0.0
        turn = quat_mul(yaw_quat(self.anchor_quat[-1]), quat_conj(yaw_quat(self.anchor_quat[0])))
        anchor_goal = quat_mul(turn, self.anchor_quat[0])
        pelvis_goal = quat_mul(turn, self.pelvis_quat[0])
        anchor = np.concatenate(
            (
                quat_slerp(self.anchor_quat[-1], anchor_goal, s[:, 0]),
                np.repeat(anchor_goal[None], hold, 0),
            )
        )
        pelvis = np.concatenate(
            (
                quat_slerp(self.pelvis_quat[-1], pelvis_goal, s[:, 0]),
                np.repeat(pelvis_goal[None], hold, 0),
            )
        )
        return ReferenceMotion(
            self.fps,
            np.concatenate((self.joint_pos, pos)),
            np.concatenate((self.joint_vel, vel)),
            np.concatenate((self.pelvis_quat, pelvis)),
            np.concatenate((self.anchor_quat, anchor)),
            self.anchor_body_index,
            None
            if self.pelvis_pos is None
            else np.concatenate(
                (self.pelvis_pos, np.repeat(self.pelvis_pos[-1:], blend + hold, axis=0))
            ),
            None
            if self.anchor_pos is None
            else np.concatenate(
                (self.anchor_pos, np.repeat(self.anchor_pos[-1:], blend + hold, axis=0))
            ),
        )


@dataclass(frozen=True)
class PolicyBundle:
    root: Path
    manifest: dict
    joint_names: tuple[str, ...]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    action_offset: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    joint_limits: np.ndarray  # (29, 2)
    control_dt: float
    reference: ReferenceMotion
    onnx_path: Path
    input_name: str
    output_name: str
    layout: tuple[ObsTerm, ...]
    imu_frame: str = "pelvis"

    @property
    def obs_dim(self) -> int:
        return self.layout[-1].offset + self.layout[-1].width

    @property
    def task_name(self) -> str:
        return str(self.manifest["task_name"])

    @property
    def checkpoint_sha256(self) -> str:
        return str(self.manifest["checkpoint"]["sha256"])


def _vec(manifest: dict, key: str) -> np.ndarray:
    value = np.asarray(manifest[key], dtype=np.float64)
    if value.shape != (NUM_JOINTS,) or not np.isfinite(value).all():
        raise ValueError(f"manifest {key} must be {NUM_JOINTS} finite values")
    return value


def load_bundle(
    path: str | Path,
    *,
    verify_hashes: bool = True,
    settle: tuple[float, float] | None = None,
    hold: float | None = None,
    prehold: float | None = None,
) -> PolicyBundle:
    """``settle=(blend_s, hold_s)`` appends ``ReferenceMotion.with_settle`` to the clip;
    ``hold=s`` appends the last frame (zero velocity) for ``s`` seconds."""
    root = Path(path).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("task_name") not in TASK_NAMES:
        raise ValueError(f"Expected one of {TASK_NAMES}, got {manifest.get('task_name')!r}")
    if manifest["output"]["shape"] != [1, NUM_JOINTS]:
        raise ValueError("Bundle is not a 29-output G1 policy")
    layout = parse_layout(manifest)
    names = tuple(manifest["observation_joint_names"])
    if names != G1_29DOF_JOINT_NAMES or tuple(manifest["action_joint_names"]) != names:
        raise ValueError("Policy joint order differs from the Unitree SDK motor order")
    if manifest["action_equation"] != ACTION_EQUATION:
        raise ValueError("Unexpected action equation")
    if not manifest["normalization"]["embedded_in_onnx"]:
        raise ValueError("The runtime expects the observation normalizer inside the ONNX graph")
    control_dt = float(manifest["control_dt"])
    if abs(control_dt - 0.02) > 1e-12:
        raise ValueError("Expected a 50 Hz policy")
    if manifest["reference_owner"]["params"]["anchor_body_name"] != "torso_link":
        raise ValueError("Runtime torso FK assumes anchor_body_name == torso_link")

    if verify_hashes:
        for name, digest in manifest["files"].items():
            actual = sha256_file(root / name)
            if actual != digest:
                raise ValueError(f"{name} sha256 {actual} != manifest {digest}")

    default = _vec(manifest, "default_joint_angles")
    offset = _vec(manifest, "action_offset")
    if not np.array_equal(default, offset):
        raise ValueError("Expected action_offset == default_joint_angles (use_default_offset)")
    limits = np.asarray(manifest["joint_position_limits"], dtype=np.float64)
    if limits.shape != (NUM_JOINTS, 2) or not (limits[:, 0] < limits[:, 1]).all():
        raise ValueError("Invalid joint_position_limits")
    reference = ReferenceMotion.load(root / "reference_motion.npz")
    if settle is not None and hold is not None:
        raise ValueError("Use either settle or hold")
    if settle is not None:
        reference = reference.with_settle(*settle)
    if hold is not None:
        reference = reference.with_hold(hold)
    if prehold is not None:
        reference = reference.with_prehold(prehold)
    if abs(reference.fps * control_dt - 1.0) > 1e-9:
        raise ValueError("Reference frame rate must equal the policy rate")
    return PolicyBundle(
        root=root,
        manifest=manifest,
        joint_names=names,
        default_joint_pos=default,
        action_scale=_vec(manifest, "action_scale"),
        action_offset=offset,
        kp=_vec(manifest, "nominal_kp"),
        kd=_vec(manifest, "nominal_kd"),
        joint_limits=limits,
        control_dt=control_dt,
        reference=reference,
        onnx_path=root / "policy.onnx",
        input_name=manifest["input"]["name"],
        output_name=manifest["output"]["name"],
        layout=layout,
        imu_frame=infer_imu_frame(manifest),
    )


class OnnxPolicy:
    """Single-threaded CPU inference on the raw (un-normalized) observation."""

    def __init__(self, bundle: PolicyBundle):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(bundle.onnx_path), options, providers=["CPUExecutionProvider"]
        )
        self._input = bundle.input_name
        self._output = bundle.output_name
        self._dim = bundle.obs_dim

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        batch = np.asarray(obs, dtype=np.float32).reshape(1, self._dim)
        (action,) = self._session.run([self._output], {self._input: batch})
        return np.asarray(action, dtype=np.float32).reshape(NUM_JOINTS)
