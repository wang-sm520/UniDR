"""Collect numerical evidence after the section-8.4 deployment acceptance pipeline."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def main():
    output = Path(sys.argv[1]).resolve()
    root = Path(__file__).resolve().parents[4]
    bundle = output / "mimic-839-bundle"
    manifest = json.loads((bundle / "manifest.json").read_text())
    original_reference = root / "src/unilab/assets/motions/g1/flip_360_001__A304.npz"
    exported_reference = bundle / "reference_motion.npz"
    assert original_reference.read_bytes() == exported_reference.read_bytes()
    assert manifest["input"]["shape"] == [1, 839]
    assert manifest["reference"]["frames"] == 225
    summary = {
        "observed_head": (output / "observed-head.txt").read_text().strip(),
        "checkpoint": (output / "checkpoint.txt").read_text().strip(),
        "obs_dim": 839,
        "original_reference_byte_identical": True,
        "reference_sha256": hashlib.sha256(exported_reference.read_bytes()).hexdigest(),
        "reference_frames": 225,
        "goldens": {},
    }
    checkpoint = Path(summary["checkpoint"])
    saved = json.loads((checkpoint.parent / "run_config.json").read_text())["config"]
    params = saved["env"]["commands"]["motion"]["params"]
    assert params["joint_position_range"] == [-0.1, 0.1]
    assert params["sampling_mode"] == "start"
    assert all(bounds == [0.0, 0.0] for bounds in params["pose_range"].values())
    assert all(bounds == [0.0, 0.0] for bounds in params["velocity_range"].values())
    assert set(saved["env"]["events"]) == {"push_robot"}
    assert saved["env"]["events"]["push_robot"]["interval_range_s"] == [1.0, 3.0]
    summary["saved_training_scope"] = "section 8.4: initial joint angles and linear push"
    for label, steps in (("nominal", 224), ("autoreset", 100)):
        with np.load(output / f"golden-{label}.npz") as golden:
            assert golden["obs"].shape == (steps, 839)
            assert golden["action"].shape == (steps, 29)
            assert np.isfinite(golden["obs"]).all() and np.isfinite(golden["action"]).all()
            resets = np.flatnonzero(golden["reset"])
            ends = np.append(resets[1:], steps)
            covered = [int(start) for start, end in zip(resets[1:], ends[1:]) if end - start >= 4]
            if label == "autoreset":
                assert covered, "No reset segment includes three subsequent observations"
            else:
                assert resets.tolist() == [0]
            summary["goldens"][label] = {
                "steps": steps,
                "recorded_autoresets": int(len(resets) - 1),
                "reset_indices": resets.tolist(),
                "reset_segments_with_three_following_steps": covered,
            }

    junit = ET.parse(output / "deploy-tests.xml").getroot()
    testcases = list(junit.iter("testcase"))
    case_checks = [
        case
        for case in testcases
        if case.attrib["name"].startswith("test_golden_is_the_bundle_policy[")
    ]
    assert len(case_checks) == 5, f"Expected 5 parity cases, got {len(case_checks)}"
    assert all(case.find("skipped") is None for case in case_checks)
    errors = list(junit.iter("error"))
    failures = list(junit.iter("failure"))
    skips = list(junit.iter("skipped"))
    assert not errors and not failures
    assert all(
        "does not observe torso orientation" in skip.attrib.get("message", "") for skip in skips
    )
    summary["deploy_tests"] = {
        "tests": len(testcases),
        "passed": len(testcases) - len(skips),
        "skipped": len(skips),
        "failed": 0,
        "parity_cases": len(case_checks),
        "skip_reasons": [skip.attrib.get("message", "") for skip in skips],
    }
    parity = (output / "deploy-tests.log").read_text()
    summary["observation_errors"] = [
        {"term": term, "max_abs_error": float(error)}
        for term, error in re.findall(r"observation ([^\n]+): max_abs_error=([0-9.eE+-]+)", parity)
    ]
    summary["actor_errors"] = [
        {"bundle": name, "max_abs_error": float(error)}
        for name, error in re.findall(r"actor ([^\n]+): max_abs_error=([0-9.eE+-]+)", parity)
    ]
    assert summary["observation_errors"] and len(summary["actor_errors"]) == 5
    assert max(row["max_abs_error"] for row in summary["observation_errors"]) < 1e-4
    assert max(row["max_abs_error"] for row in summary["actor_errors"]) < 1e-4
    summary["sim2sim"] = json.loads((output / "sim2sim/metrics.json").read_text())
    assert summary["sim2sim"]["obs_dim"] == 839
    assert summary["sim2sim"]["clip_frames"] == 225
    assert not summary["sim2sim"]["self_collision"]
    assert not summary["sim2sim"]["clip_targets"]
    assert summary["sim2sim"]["hold_s"] == 0
    assert summary["sim2sim"]["completed"]
    # The existing controller ends before inferring at the final reference frame;
    # simulation/video includes the initial pose, hence 224 actions and 225 frames.
    assert summary["sim2sim"]["policy_steps"] == summary["sim2sim"]["clip_frames"] - 1
    assert summary["sim2sim"]["video_frames"] >= 225
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (output / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
