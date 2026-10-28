"""Paired initial-state trials of audited dance checkpoints, with nominal physics."""

from __future__ import annotations

import json
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from unilab.base.env_factory import registry_env_factory
from unilab.visualization.motion_holdout import (
    FPS,
    HOLD_STEPS,
    MOTION_STEPS,
    _write,
    collect_trial,
    nominal_override,
    save_recording,
)
from unilab.visualization.motion_perturbation import load_samples
from unilab.visualization.motion_preflight import preflight


def aggregate(trials: list[dict]) -> dict:
    """Report all ten scheduled samples; execution errors cannot become failures."""
    if len(trials) != 10 or [trial["sample_id"] for trial in trials] != list(range(10)):
        raise ValueError("Exactly ten ordered and completed paired trials are required")
    rms = np.array([trial["summary"]["motion"]["joint_rms_rad"] for trial in trials])
    if not np.isfinite(rms).all():
        raise ValueError("All RMS values must be finite")
    return dict(
        trials=10,
        complete_motion_successes=sum(
            trial["summary"]["motion_completed_without_native_failure"] for trial in trials
        ),
        motion_plus_5s_successes=sum(
            trial["summary"]["motion_plus_5s_without_native_failure"] for trial in trials
        ),
        motion_rms_mean_rad=float(rms.mean()),
        motion_rms_std_rad=float(rms.std(ddof=1)),
        motion_rms_min_rad=float(rms.min()),
        motion_rms_max_rad=float(rms.max()),
        distinct_action_trajectories=len({trial["action_sha256"] for trial in trials}),
        distinct_state_trajectories=len({trial["state_sha256"] for trial in trials}),
        interpretation="Empirical success on ten paired initial states; one training seed per model",
    )


def evaluate_trials(
    checkpoint: Path, output: Path, samples_path: Path, *, root: Path, backend: str
) -> dict:
    """Construct a backend once, then run normal resets with ten frozen offsets."""
    samples_hash = sha256(samples_path.read_bytes()).hexdigest()
    samples = load_samples(samples_path)
    plan, audit = preflight(checkpoint, root)
    override = nominal_override(plan, root, backend)
    override["commands"]["motion"]["_target_"] = (
        "unilab.visualization.motion_perturbation.PairedResetMotionCfg"
    )
    override["commands"]["motion"]["sample"] = samples[0]
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        mode="ten paired initial-state perturbations, fixed final checkpoint, nominal physics",
        physics_backend=backend,
        samples_path=str(samples_path.resolve()),
        samples_sha256=samples_hash,
        motion_seconds=MOTION_STEPS / FPS,
        post_motion_seconds=HOLD_STEPS / FPS,
        env_seed_per_reset=1,
        parameter_dr=False,
        initial_phase=0,
        render_sample_id=0,
        policy_and_normalizer_frozen=True,
        termination="Original true terminations count as failure; timeout alone does not. Continue without reset through the full five-second tail.",
        reference_end="Original moving final frame, including velocities; this is not a trained standing pose.",
        reset="Normal reset transaction before each trial; explicit sample readback before the first action; no settling steps.",
        metrics="Existing 29-joint RMS and 14-body MPJPE, post-step state versus next reference frame, no fitted alignment.",
        limitations=[
            "Four training-domain backends and MuJoCo transfer; not five unseen domains.",
            "Two policies differ in observations, action scales and physics rates as well as training DR.",
            "Motrix public body poses have a known one-substep timing difference; body/root metric rankings require caution.",
            "Full-motion RMS includes continuation after first failure; report success and failure time alongside RMS.",
            "Ten initial states are not ten independent training seeds or hardware tests.",
        ],
    )
    _write(output / "protocol.json", protocol)
    _write(output / "env_override.json", override)
    _write(output / "preflight.json", audit)
    before = {k: v.clone() for k, v in plan.actor.state_dict().items()}
    trials: list[dict] = []
    started = time.monotonic()
    try:
        with closing(
            registry_env_factory(str(plan.config.training.task_name), backend)(1, override)
        ) as env:
            for sample in samples:
                trial_start = time.monotonic()
                folder = output / f"trial-{sample['id']:02d}"
                folder.mkdir(exist_ok=False)
                _write(folder / "sample.json", sample)
                rows, states = collect_trial(plan, env, backend, output=folder, sample=sample)
                result = save_recording(plan, root, folder, rows, states, render=sample["id"] == 0)
                result.update(
                    sample_id=sample["id"],
                    elapsed_seconds=time.monotonic() - trial_start,
                    action_sha256=sha256(
                        np.asarray([row["action"] for row in rows]).tobytes()
                    ).hexdigest(),
                    state_sha256=sha256(states.tobytes()).hexdigest(),
                )
                if any(not torch.equal(v, plan.actor.state_dict()[k]) for k, v in before.items()):
                    raise RuntimeError("Actor or normalizer changed during evaluation")
                _write(folder / "verification.json", result)
                trials.append(result)
                _write(output / "progress.json", dict(completed=len(trials), scheduled=10))
                print(
                    f"Completed {backend} sample {sample['id']}: {json.dumps(result['summary'])}",
                    flush=True,
                )
        if sha256(checkpoint.read_bytes()).hexdigest() != plan.checkpoint_sha256:
            raise RuntimeError("Checkpoint changed during evaluation")
        if sha256(samples_path.read_bytes()).hexdigest() != samples_hash:
            raise RuntimeError("Perturbation file changed during evaluation")
        result = dict(
            checkpoint=str(checkpoint.resolve()),
            checkpoint_sha256=plan.checkpoint_sha256,
            strict_preflight=True,
            actor_normalizer_unchanged=True,
            protocol=protocol,
            aggregate=aggregate(trials),
            trials=trials,
            elapsed_seconds=time.monotonic() - started,
        )
        _write(output / "complete.json", result)
        return result
    except Exception as error:
        _write(
            output / "ERROR.json",
            dict(completed=len(trials), error=repr(error), counted_as_policy_failure=False),
        )
        raise
