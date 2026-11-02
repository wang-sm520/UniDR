"""Metrics of one deploy run (hardware or simulation), comparable with the UniLab evaluations.

Controller log (``run-*.npz``) only -- valid on hardware:
  * joint RMS: encoder state reached after policy step k-1 vs reference frame k, k >= 1
    (UniLab: state after step k vs frame k+1; same pairs, the final one is not logged);
  * completion, operator/safety events, max IMU tilt, state age and inference time.
Bridge log (simulation only) adds ground truth: pelvis height and falls.

    deploy/.venv/bin/python deploy/tools/analyze_run.py RUN.npz [--bridge BRIDGE.npz] --output M.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from unidr_g1_deploy.bundle import load_bundle
from unidr_g1_deploy.math3d import tilt_angle

GROUPS = {"legs": slice(0, 12), "waist": slice(12, 15), "arms": slice(15, 29)}


def analyze(run_path: Path, bridge_path: Path | None = None) -> dict:
    with np.load(run_path) as r:
        meta = json.loads(str(r["meta"]))
        log = {k: r[k] for k in r.files if k != "meta"}
    bundle = load_bundle(meta["bundle"])
    out: dict = dict(
        run=str(run_path),
        checkpoint_sha256=meta["checkpoint_sha256"],
        completed=meta["completed"],
        final_mode=meta["final_mode"],
        events=meta["events"],
        tick_overruns=meta["tick_overruns"],
        policy_steps=int(len(log.get("frame", []))),
    )
    if out["policy_steps"] == 0:
        return out
    frame = log["frame"].astype(int)
    # Frames past the clip are a --hold of its last frame; joint RMS covers the clip only.
    n_clip = bundle.reference.num_frames
    in_clip = (frame >= 1) & (frame < n_clip)
    err = log["joint_pos"][in_clip] - bundle.reference.joint_pos[frame[in_clip]]
    tilt = np.array([tilt_angle(q) for q in log["pelvis_quat"]])
    out.update(
        frames=[int(frame[0]), int(frame[-1])],
        joint_rms_rad=float(np.sqrt(np.mean(err**2))),
        joint_rms_by_group_rad={
            g: float(np.sqrt(np.mean(err[:, s] ** 2))) for g, s in GROUPS.items()
        },
        max_joint_abs_err_rad=float(np.abs(err).max()),
        max_pelvis_tilt_rad=float(tilt.max()),
        state_age_ms=dict(
            zip(("p50", "p99", "max"), np.percentile(log["state_age"], [50, 99, 100]) * 1e3)
        ),
        inference_ms=dict(
            zip(("p50", "p99", "max"), np.percentile(log["inference_ms"], [50, 99, 100]))
        ),
        action_abs_max=float(np.abs(log["action"]).max()),
    )
    if bridge_path is not None:
        with np.load(bridge_path) as b:
            kp = b["cmd_kp"]
            z = b["qpos"][:, 2]
            quat = b["qpos"][:, 3:7]
        mimic = np.all(np.isclose(kp, bundle.kp, atol=1e-6), axis=1)
        idx = np.flatnonzero(mimic)
        after = slice(idx[-1] + 1, None) if len(idx) else slice(0, 0)
        tilts = np.array([tilt_angle(q) for q in quat])
        out["sim_ground_truth"] = dict(
            mimic_seconds=float(
                len(idx) * float(json.loads(str(np.load(bridge_path)["meta"]))["dt"])
            ),
            min_pelvis_z_mimic_m=float(z[idx].min()) if len(idx) else None,
            max_tilt_mimic_rad=float(tilts[idx].max()) if len(idx) else None,
            min_pelvis_z_after_m=float(z[after].min()) if z[after].size else None,
            final_pelvis_z_m=float(z[-1]),
            fell_during_mimic=bool(len(idx) and z[idx].min() < 0.4),
            fell_after=bool(z[after].size and z[after].min() < 0.4),
        )
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--bridge", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    result = analyze(args.run, args.bridge)
    text = json.dumps(result, indent=2, default=float)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
