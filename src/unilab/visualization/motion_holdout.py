"""One uninterrupted native dance and five seconds of policy control."""

from __future__ import annotations

import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from unilab.base.config_adapter import BackendAdapter
from unilab.base.env_factory import registry_env_factory
from unilab.visualization.failure_tail import FailureTailTerminations
from unilab.visualization.motion_native import NativeMotionReader, source_override
from unilab.visualization.motion_preflight import preflight
from unilab.visualization.playback_session import SnapshotPlaybackSession
from unilab.visualization.single_reference import (
    _reference_states,
    _render_models,
    _render_recording,
)
from unilab.visualization.trajectory_metrics import _ids, _kinematics, _quaternion_error
from unilab.visualization.unidr_holdout import HoldoutPlan, validate_video

MOTION_STEPS, HOLD_STEPS, FPS = 869, 250, 50


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def nominal_override(plan: HoldoutPlan, root: Path, backend: str = "mujoco") -> dict:
    """Apply explicit playback overrides after training provenance validation."""
    cfg = OmegaConf.create(OmegaConf.to_container(plan.config, resolve=True))
    OmegaConf.update(cfg, "env.events", {}, merge=False)
    command = cfg.env.commands.motion
    command._target_ = "unilab.visualization.failure_tail.HoldLastMotionCfg"
    command.params.sampling_mode = "start"
    command.params.pose_range = {}
    command.params.velocity_range = {}
    command.params.joint_position_range = [0.0, 0.0]
    command.params.joint_default_position_range = [0.0, 0.0]
    if backend == "mujoco":
        override = BackendAdapter(cfg, root_dir=root, algo_name="ppo").build_task_env_cfg_override()
    else:
        override = source_override(plan, backend)
        override["events"] = {}
        override["commands"]["motion"]["_target_"] = command._target_
        params = override["commands"]["motion"]["params"]
        for name in (
            "sampling_mode",
            "pose_range",
            "velocity_range",
            "joint_position_range",
            "joint_default_position_range",
        ):
            value = command.params[name]
            params[name] = (
                OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
            )
    override["scene"]["model_file"] = str(root / str(cfg.env.scene.model_file))
    override["commands"]["motion"]["params"]["motion_file"] = str(
        root / "src/unilab/assets" / str(cfg.env.commands.motion.params.motion_file)
    )
    override["seed"] = 1
    return override


def summarize(rows: list[dict]) -> dict:
    """Separate actual motion from held-reference continuation; do not hide failures."""
    if len(rows) != MOTION_STEPS + HOLD_STEPS:
        raise ValueError("The complete motion and five-second tail are required")
    for index, row in enumerate(rows):
        if (
            row["step"] != index
            or row["reference_frame"] != min(index, MOTION_STEPS)
            or row["next_reference_frame"] != min(index + 1, MOTION_STEPS)
            or not np.isfinite(
                [row[k] for k in ("joint_mse", "body_mpjpe_m", "root_error_m", "reward")]
            ).all()
            or row["joint_mse"] < 0
        ):
            raise ValueError("Non-finite data, missing steps or reference reset")

    def section(data: list[dict]) -> dict:
        failure = next((r for r in data if r["native_terminated"]), None)
        return dict(
            steps=len(data),
            joint_rms_rad=float(np.sqrt(np.mean([r["joint_mse"] for r in data]))),
            body_mpjpe_m=float(np.mean([r["body_mpjpe_m"] for r in data])),
            root_error_m=float(np.mean([r["root_error_m"] for r in data])),
            first_native_failure_seconds=None if failure is None else failure["time_seconds"],
            first_native_failure_terms=[] if failure is None else failure["termination_terms"],
            minimum_pelvis_height_m=min(r["pelvis_height_m"] for r in data),
            minimum_pelvis_upright_cosine=min(r["pelvis_upright_cosine"] for r in data),
            any_native_failure=failure is not None,
        )

    motion, tail = section(rows[:MOTION_STEPS]), section(rows[MOTION_STEPS:])
    return dict(
        motion=motion,
        post_motion_5s=tail,
        motion_completed_without_native_failure=not motion["any_native_failure"],
        motion_plus_5s_without_native_failure=not (
            motion["any_native_failure"] or tail["any_native_failure"]
        ),
        physical_resets=0,
        native_timeout_first_seconds=next(
            (r["time_seconds"] for r in rows if r["native_truncated"]), None
        ),
        trial_count=1,
        success_rate_estimate=False,
    )


def collect(
    plan: HoldoutPlan, root: Path, backend: str = "mujoco", *, output: Path | None = None
) -> tuple[list[dict], np.ndarray, dict]:
    override = nominal_override(plan, root, backend)
    with closing(
        registry_env_factory(str(plan.config.training.task_name), backend)(1, override)
    ) as env:
        rows, states = collect_trial(plan, env, backend, output=output)
    return rows, states, override


def collect_trial(
    plan: HoldoutPlan,
    env: Any,
    backend: str,
    *,
    output: Path | None = None,
    sample: dict | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Reset normally and record one complete trial in an already constructed owner."""
    from unilab.visualization.motion_perturbation import validate_initial

    total = MOTION_STEPS + HOLD_STEPS
    rows = []
    snapshots = []
    # Reset observations and policy inference do not need autograd.
    with torch.inference_mode():
        if env.cfg.max_episode_steps != 500 or not np.isclose(env.step_dt, 0.02, atol=1e-12):
            raise ValueError("This diagnostic requires 50 Hz control and the native 10s timeout")
        continuation = FailureTailTerminations(env, total + 1)
        env.termination_manager = continuation
        env.set_autoreset(False)
        if sample is not None:
            env.command_manager.get_term("motion").cfg.sample = sample
        obs, _ = env.reset(seed=1)
        actor_dim = plan.metadata["actor_dim"]
        if {k: v.shape for k, v in obs.items()} != {"obs": (1, actor_dim), "critic": (1, 286)}:
            raise ValueError("Unexpected observations for this saved motion owner")
        motion = env.command_manager.get_term("motion")
        if int(motion.sampler.current_clip_end_frames[0]) != MOTION_STEPS:
            raise ValueError("Expected the original 870-frame dance")
        if int(motion.time_steps[0]) != 0 or env.action_space.shape != (29,):
            raise ValueError("Expected frame-zero reset and 29 actions")
        session = (
            SnapshotPlaybackSession(env, width=1280, height=720, num_processes=2)
            if backend == "mujoco"
            else None
        )
        reader = (
            NativeMotionReader(
                env.scene["robot"], list(plan.config.env.scene.entities.robot.joint_names)
            )
            if backend != "mujoco" or sample is not None
            else None
        )
        initial = reader.read(0.0) if reader is not None else None
        if sample is not None:
            validation = validate_initial(
                env,
                motion,
                initial,
                sample,
                list(plan.config.env.scene.entities.robot.joint_names),
            )
            if output is not None:
                _write(output / "initial_validation.json", validation)
        with torch.inference_mode():
            for step in range(total):
                frame = int(motion.time_steps[0])
                action = (
                    plan.actor(TensorDict({"actor": torch.as_tensor(obs["obs"])}, batch_size=[1]))
                    .cpu()
                    .numpy()
                )
                if action.shape != (1, 29) or not np.isfinite(action).all():
                    raise ValueError("Invalid policy action")
                state = env.step(action)
                if state.terminated[0] or state.truncated[0]:
                    raise RuntimeError("Unexpected done in uninterrupted diagnostic")
                if not np.isfinite(state.reward).all() or not all(
                    np.isfinite(v).all() for v in state.obs.values()
                ):
                    raise ValueError(f"Non-finite {backend} transition")
                if session is not None:
                    session.snapshot()
                if reader is not None:
                    snapshots.append(reader.read((step + 1) / FPS))
                rows.append(
                    dict(
                        step=step,
                        time_seconds=(step + 1) / FPS,
                        reference_frame=frame,
                        next_reference_frame=int(motion.time_steps[0]),
                        native_terminated=continuation.native_terminated,
                        native_truncated=continuation.native_truncated,
                        termination_terms=[
                            name
                            for name in continuation.active_terms
                            if continuation.get_term(name)[0]
                        ],
                        reward=float(state.reward[0]),
                        action=action[0].tolist(),
                    )
                )
                obs = state.obs
        states = np.stack(session.snapshots if session is not None else snapshots)
        if reader is not None and output is not None:
            np.savez_compressed(
                output / "native_states.npz",
                initial_canonical=initial,
                joint_names=np.array(reader.joint_names),
                body_names=np.array(reader.body_names),
                **{
                    key: np.stack([sample[key] for sample in reader.samples])
                    for key in reader.samples[0]
                },
            )
    if states.shape != (total, 1, 72) or not np.isfinite(states).all():
        raise ValueError("Incomplete or invalid physics recording")
    np.testing.assert_allclose(states[:, 0, 0], np.arange(1, total + 1) / FPS, atol=1e-7)
    return rows, states


def evaluate(checkpoint: Path, output: Path, *, root: Path, backend: str = "mujoco") -> dict:
    plan, audit = preflight(checkpoint, root)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        mode=f"one deterministic nominal {backend} full-clip diagnostic, seed=1",
        physics_backend=backend,
        rendering="detached MuJoCo FK and rendering of recorded native root/joint states; no MuJoCo physics for native sources",
        motion_seconds=MOTION_STEPS / FPS,
        post_motion_seconds=HOLD_STEPS / FPS,
        disabled="env.events; initial pose/velocity/joint noise; joint-default bias",
        initial_phase="frame zero",
        termination="record original true termination and timeout; continue policy without reset",
        reference_end="hold original final frame including its nonzero velocities; not a trained standing pose",
        comparison="29-joint RMS, 14-body MPJPE and pelvis error in original world coordinates; post-step state against next reference frame",
        success="no native true termination during full motion, then separately over the following five seconds; timeout alone is not failure",
        limitation="single nominal trial, no robustness success-rate or hardware claim; playback exceeds native 10-second episode",
    )
    _write(output / "protocol.json", protocol)
    before = {k: v.clone() for k, v in plan.actor.state_dict().items()}
    rows, states, override = collect(plan, root, backend, output=output)
    _write(
        output
        / ("mujoco_env_override.json" if backend == "mujoco" else "native_env_override.json"),
        override,
    )
    recording = save_recording(plan, root, output, rows, states, render=True)
    if any(not torch.equal(v, plan.actor.state_dict()[k]) for k, v in before.items()):
        raise RuntimeError("Actor or normalizer changed during evaluation")
    if sha256(checkpoint.read_bytes()).hexdigest() != plan.checkpoint_sha256:
        raise RuntimeError("Checkpoint changed during evaluation")
    result = dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=plan.checkpoint_sha256,
        physics_backend=backend,
        strict_preflight=True,
        training_audit=audit,
        protocol=protocol,
        actor_normalizer_unchanged=True,
        **recording,
    )
    _write(output / "verification.json", result)
    return result


def save_recording(
    plan: HoldoutPlan,
    root: Path,
    output: Path,
    rows: list[dict],
    states: np.ndarray,
    *,
    render: bool,
) -> dict:
    """Score all captured transitions; optionally render the same recorded states."""
    model, paths = _render_models(root / str(plan.config.env.scene.model_file), output)
    motion_file = (
        root / "src/unilab/assets" / str(plan.config.env.commands.motion.params.motion_file)
    )
    phases = np.array([r["next_reference_frame"] for r in rows])
    refs = _reference_states(
        model, motion_file, phases, list(plan.config.env.scene.entities.robot.joint_names)
    )
    actual, reference = _kinematics(model, states[:, 0]), _kinematics(model, refs[:, 0])
    ids = _ids(model, list(plan.config.env.commands.motion.params.body_names))
    joint_mse = np.square(states[:, 0, 8:37] - refs[:, 0, 8:37]).mean(axis=1)
    body_error = np.linalg.norm(actual[0][:, ids] - reference[0][:, ids], axis=-1).mean(axis=1)
    root_error = np.linalg.norm(actual[0][:, 1] - reference[0][:, 1], axis=-1)
    root_angle = _quaternion_error(actual[1][:, 1], reference[1][:, 1])
    for i, row in enumerate(rows):
        w, x, y, z = actual[1][i, 1]
        row.update(
            joint_mse=float(joint_mse[i]),
            body_mpjpe_m=float(body_error[i]),
            root_error_m=float(root_error[i]),
            root_angle_rad=float(root_angle[i]),
            pelvis_height_m=float(actual[0][i, 1, 2]),
            pelvis_upright_cosine=float(1 - 2 * (x * x + y * y)),
        )
    summary = summarize(rows)
    np.savez_compressed(
        output / "physics_snapshots.npz", states=states, reference=refs, phase=phases
    )
    with (output / "telemetry.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    _write(output / "summary.json", summary)
    if not render:
        return dict(summary=summary, video=None)
    w, x, y, z = refs[0, 0, 4:8]
    azimuth = 180 + float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    video = _render_recording(
        states,
        refs,
        paths,
        output,
        cam_azimuth=azimuth,
        preview_indices=(0, 199, 399, 599, 799, 868, 999, 1118),
    )
    result = dict(
        summary=summary,
        camera_azimuth_degrees=azimuth,
        video=str(video),
        video_sha256=sha256(video.read_bytes()).hexdigest(),
        format=validate_video(video, expected_steps=len(states)),
    )
    return result
