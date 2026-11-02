"""8.4 acceptance: real reset/joint and interval-push readback, no training."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import traceback
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unilab.base.config_adapter import BackendAdapter
from unilab.base.env_factory import registry_env_factory
from unilab.utils.rotation import np_quat_conjugate, np_quat_mul

ROOT = Path("/home/wsm/wang-sm/UniDR-flip-mimic")


def stats(values):
    values = np.asarray(values)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "max_abs": float(np.max(np.abs(values))),
        "nonzero_count": int(np.count_nonzero(np.abs(values) > 1e-6)),
    }


def euler_xyz(quat):
    q = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = q.T
    return np.stack(
        (
            np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ),
        axis=-1,
    )


def read_state(env):
    data = env.scene["robot"].data
    return {
        "pos": data.root_link_pos_w.copy(),
        "quat": data.root_link_quat_w.copy(),
        "lin_vel": data.root_link_lin_vel_w.copy(),
        "ang_vel": data.root_link_ang_vel_w.copy(),
        "joint_pos": data.joint_pos.copy(),
        "joint_vel": data.joint_vel.copy(),
    }


def run(backend, output):
    result = {
        "backend": backend,
        "num_envs": 4,
        "reset_count": 8,
        "scope": "TASK v2 8.4 joint-only initial DR plus linear push",
        "code_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    result["shared_owner_sha256"] = hashlib.sha256(
        (ROOT / "src/unilab/conf/ppo/task/g1_flip_tracking/unidr_mimic.yaml").read_bytes()
    ).hexdigest()
    env = None
    try:
        with initialize_config_dir(
            config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"
        ):
            owner = compose(
                "config", [f"task=g1_flip_tracking/unidr_{backend}_mimic", "algo.num_envs=4"]
            )
        result["motion_params"] = OmegaConf.to_container(
            owner.env.commands.motion.params, resolve=True
        )
        result["events"] = OmegaConf.to_container(owner.env.events, resolve=True)
        override = BackendAdapter(
            owner, root_dir=ROOT, algo_name="ppo"
        ).build_task_env_cfg_override()
        if backend != "motrix":
            override[f"{backend}_device_id"] = 0
        override["seed"] = 20261103
        env = registry_env_factory("G1FlipTracking", backend)(4, override)
        result["construction"] = "success"
        print(f"{backend}: constructed", flush=True)
        motion = env.command_manager.get_term("motion")
        reference = motion.motion.get_motion_at_frame(np.zeros(4, dtype=np.int32))
        limit = env.scene["robot"].data.soft_joint_pos_limits.copy()
        deltas = {
            key: []
            for key in (
                "position",
                "orientation_euler_xyz",
                "linear_velocity",
                "angular_velocity",
                "joint_position",
                "joint_velocity",
            )
        }
        raw_states = []
        initial_intervals = []
        interval_index = env.event_manager.active_terms["interval"].index("push_robot")

        # Timer inspection is read-only; real EventManager reset/apply advances it.
        def timer():
            return env.event_manager._interval_term_time_left[interval_index].copy()

        for reset_index in range(8):
            obs, _ = env.reset(seed=20261103 + reset_index)
            state = read_state(env)
            raw_states.append({key: val.tolist() for key, val in state.items()})
            deltas["position"].append(
                state["pos"] - env.scene.env_origins - reference.body_pos_w[:, 0]
            )
            rotation_delta = np_quat_mul(
                state["quat"], np_quat_conjugate(reference.body_quat_w[:, 0])
            )
            deltas["orientation_euler_xyz"].append(euler_xyz(rotation_delta))
            deltas["linear_velocity"].append(state["lin_vel"] - reference.body_lin_vel_w[:, 0])
            deltas["angular_velocity"].append(state["ang_vel"] - reference.body_ang_vel_w[:, 0])
            deltas["joint_position"].append(state["joint_pos"] - reference.joint_pos)
            deltas["joint_velocity"].append(state["joint_vel"] - reference.joint_vel)
            initial_intervals.append(timer().tolist())
            assert obs["obs"].shape == (4, 839) and obs["critic"].shape == (4, 286)
        result["observation_dimensions"] = {"actor": 839, "critic": 286}
        delta_arrays = {key: np.concatenate(val) for key, val in deltas.items()}
        result["reset_readback"] = {key: stats(val) for key, val in delta_arrays.items()}
        result["reset_raw_states"] = raw_states
        result["reference_frame_zero"] = {
            name: getattr(reference, name).tolist()
            for name in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            )
        }
        result["joint_limits"] = limit.tolist()
        joint_expected_low = (
            np.clip(reference.joint_pos[0] - 0.1, limit[:, 0], limit[:, 1]) - reference.joint_pos[0]
        )
        joint_expected_high = (
            np.clip(reference.joint_pos[0] + 0.1, limit[:, 0], limit[:, 1]) - reference.joint_pos[0]
        )
        joints = delta_arrays["joint_position"]
        root_tolerance = 1e-4
        result["root_readback_tolerance"] = root_tolerance
        result["reset_checks"] = {
            "root_matches_reference": all(
                result["reset_readback"][key]["max_abs"] <= root_tolerance
                for key in (
                    "position",
                    "orientation_euler_xyz",
                    "linear_velocity",
                    "angular_velocity",
                )
            ),
            "joint_nonzero": bool(np.any(np.abs(joints) > 1e-6)),
            "joint_velocity_matches_reference": result["reset_readback"]["joint_velocity"][
                "max_abs"
            ]
            <= root_tolerance,
            "joint_within_requested_range": bool(np.all(np.abs(joints) <= 0.1 + 1e-5)),
            "joint_within_clipped_command_range": bool(
                np.all(joints >= joint_expected_low - 1e-5)
                and np.all(joints <= joint_expected_high + 1e-5)
            ),
        }
        print(f"{backend}: reset checks {result['reset_checks']}", flush=True)
        before_reset = timer()
        env.reset(env_ids=np.asarray([0, 2], dtype=np.int32))
        after_reset = timer()
        result["timer_partial_reset"] = {
            "before": before_reset.tolist(),
            "after": after_reset.tolist(),
            "selected_resampled": bool(np.all(before_reset[[0, 2]] != after_reset[[0, 2]])),
            "unselected_unchanged": bool(np.array_equal(before_reset[[1, 3]], after_reset[[1, 3]])),
        }
        result["timer_initial_samples"] = initial_intervals
        samples = [np.asarray(initial_intervals).reshape(-1), after_reset]
        last_event_time = np.zeros(4)
        push_records = []
        all_deltas = []
        angular_error = 0.0
        unaffected_error = 0.0
        counter_before = env.common_step_counter
        dt = float(env.step_dt)
        for step in range(round(12.0 / dt)):
            before_timer = timer()
            before = read_state(env)
            env.event_manager.apply("interval", dt=dt)
            after = read_state(env)
            after_timer = timer()
            triggered = np.flatnonzero(before_timer - dt < 1e-6)
            delta = after["lin_vel"] - before["lin_vel"]
            angular_error = max(
                angular_error, float(np.max(np.abs(after["ang_vel"] - before["ang_vel"])))
            )
            others = np.setdiff1d(np.arange(4), triggered)
            if len(others):
                unaffected_error = max(unaffected_error, float(np.max(np.abs(delta[others]))))
            for row in triggered:
                timestamp = (step + 1) * dt
                push_records.append(
                    {
                        "env": int(row),
                        "time": timestamp,
                        "elapsed_since_previous_push_or_reset": float(
                            timestamp - last_event_time[row]
                        ),
                        "velocity_before": before["lin_vel"][row].tolist(),
                        "velocity_after": after["lin_vel"][row].tolist(),
                        "actual_linear_delta": delta[row].tolist(),
                        "next_sampled_interval": float(after_timer[row]),
                    }
                )
                last_event_time[row] = timestamp
                samples.append(after_timer[row : row + 1])
                all_deltas.append(delta[row])
        pushes = np.asarray(all_deltas)
        sampled = np.concatenate(samples)
        result["push"] = {
            "records": push_records,
            "count": len(push_records),
            "actual_linear_delta": stats(pushes),
            "angular_velocity_max_abs_change": angular_error,
            "nontriggered_velocity_max_abs_change": unaffected_error,
            "sampled_interval_min": float(sampled.min()),
            "sampled_interval_max": float(sampled.max()),
            "event_manager_dt": dt,
            "physics_steps_during_isolated_probe": env.common_step_counter - counter_before,
            "checks": {
                "linear_bounds": bool(np.all(np.abs(pushes) <= np.asarray([0.2, 0.2, 0.1]) + 1e-5)),
                "linear_nonzero": bool(np.any(np.abs(pushes) > 1e-6)),
                "angular_unchanged": angular_error <= 1e-5,
                "unselected_unchanged": unaffected_error <= 1e-5,
                "sampled_intervals_in_range": bool(sampled.min() >= 1 and sampled.max() <= 3),
                "independent_env_timers": all(len(set(row)) > 1 for row in initial_intervals),
                "each_env_triggered": all(
                    any(record["env"] == row for record in push_records) for row in range(4)
                ),
            },
        }
        if backend == "isaacgym":
            result["isaacgym_semantics"] = (
                "Immediate public readback is IPC-staged state; native setters commit on next STEP. Post-step delta includes physics and is not used as sampled-push range evidence."
            )
            step_result = env.step(np.zeros((4, 29), dtype=np.float32))
            result["isaacgym_next_step"] = {
                "completed": True,
                "actor_shape": list(step_result.obs["obs"].shape),
                "finite_public_linear_velocity": bool(
                    np.isfinite(read_state(env)["lin_vel"]).all()
                ),
                "common_step_counter": int(env.common_step_counter),
            }
            env.set_autoreset(False)
            pairs = []
            for name in ("baseline_a", "baseline_b", "with_push"):
                env.reset(seed=814)
                initial = read_state(env)
                if name == "with_push":
                    env.event_manager.apply("interval", dt=3.0)
                before_step = read_state(env)
                transition = env.step(np.zeros((4, 29), dtype=np.float32))
                after_step = read_state(env)
                pairs.append(
                    {
                        "name": name,
                        "initial": initial,
                        "before_step": before_step,
                        "after_step": after_step,
                        "autoreset": (transition.terminated | transition.truncated).tolist(),
                    }
                )
            initial_error = max(
                float(np.max(np.abs(pairs[0]["initial"][key] - pair["initial"][key])))
                for pair in pairs[1:]
                for key in pairs[0]["initial"]
            )
            repeat_error = float(
                np.max(
                    np.abs(pairs[0]["after_step"]["lin_vel"] - pairs[1]["after_step"]["lin_vel"])
                )
            )
            native_difference = (
                pairs[2]["after_step"]["lin_vel"] - pairs[1]["after_step"]["lin_vel"]
            )
            result["isaacgym_paired_native_step"] = {
                "initial_state_max_abs_difference": initial_error,
                "baseline_repeat_linear_velocity_max_abs_difference": repeat_error,
                "post_step_push_vs_baseline_linear_velocity_difference": native_difference.tolist(),
                "post_step_difference_max_abs": float(np.max(np.abs(native_difference))),
                "immediate_push_delta": (
                    pairs[2]["before_step"]["lin_vel"] - pairs[2]["initial"]["lin_vel"]
                ).tolist(),
                "autoreset_disabled": True,
                "termination_flags": {pair["name"]: pair["autoreset"] for pair in pairs},
                "checks": {
                    "same_initial_state": initial_error <= 1e-5,
                    "finite": bool(np.isfinite(native_difference).all()),
                    "push_effect_exceeds_repeat_error": float(np.max(np.abs(native_difference)))
                    > max(1e-4, repeat_error * 10),
                },
                "limitation": "Post-STEP differences include native physics. They establish an effect beyond baseline repeat error, not equality with sampled velocity deltas.",
            }
        checks = [
            *result["reset_checks"].values(),
            *result["push"]["checks"].values(),
            result["timer_partial_reset"]["selected_resampled"],
            result["timer_partial_reset"]["unselected_unchanged"],
        ]
        if backend == "isaacgym":
            checks.extend(result["isaacgym_paired_native_step"]["checks"].values())
            checks.append(result["isaacgym_next_step"]["finite_public_linear_velocity"])
        result["status"] = "passed" if all(checks) else "readback_check_failed"
        print(
            f"{backend}: {result['status']}, pushes={len(push_records)}, actual delta={result['push']['actual_linear_delta']}",
            flush=True,
        )
    except Exception:
        result["status"] = "construction_error" if env is None else "probe_error"
        result["traceback"] = traceback.format_exc()
        print(result["traceback"], flush=True)
    finally:
        output.write_text(json.dumps(result, indent=2) + "\n")
        if env is not None:
            env.close()
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("genesis", "motrix", "isaacsim", "isaacgym"))
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    raise SystemExit(run(arguments.backend, arguments.output))
