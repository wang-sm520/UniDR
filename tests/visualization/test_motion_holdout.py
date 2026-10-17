"""Full dance diagnostics keep failed trajectories and the complete five-second tail."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unilab.visualization.motion_holdout import (
    HOLD_STEPS,
    MOTION_STEPS,
    nominal_override,
    summarize,
)
from unilab.visualization.single_reference import _reference_states
from unilab.visualization.unidr_holdout import HoldoutPlan

ROOT = Path(__file__).parents[2]


def records():
    return [
        dict(
            step=i,
            reference_frame=min(i, MOTION_STEPS),
            next_reference_frame=min(i + 1, MOTION_STEPS),
            time_seconds=(i + 1) / 50,
            joint_mse=0.04,
            body_mpjpe_m=0.1,
            root_error_m=0.2,
            reward=1.0,
            native_terminated=False,
            native_truncated=i >= 499,
            termination_terms=["time_out"] if i >= 499 else [],
            pelvis_height_m=0.8,
            pelvis_upright_cosine=1.0,
        )
        for i in range(MOTION_STEPS + HOLD_STEPS)
    ]


def test_native_timeout_does_not_count_as_failure_and_tail_is_five_seconds():
    result = summarize(records())
    assert result["motion_plus_5s_without_native_failure"]
    assert result["motion"]["steps"] == 869
    assert result["post_motion_5s"]["steps"] == 250
    assert result["motion"]["joint_rms_rad"] == pytest.approx(0.2)
    assert result["native_timeout_first_seconds"] == 10.0


@pytest.mark.parametrize("step", [0, 868, 869, 1118])
def test_failure_is_recorded_even_with_timeout_and_later_recovery(step):
    rows = records()
    rows[step].update(native_terminated=True, termination_terms=["anchor_ori", "time_out"])
    result = summarize(rows)
    assert not result["motion_plus_5s_without_native_failure"]
    assert result["motion_completed_without_native_failure"] == (step >= MOTION_STEPS)
    section = "motion" if step < MOTION_STEPS else "post_motion_5s"
    assert result[section]["first_native_failure_seconds"] == (step + 1) / 50


@pytest.mark.parametrize("damage", ["short", "wrap", "nan", "negative_mse"])
def test_incomplete_or_invalid_recording_is_rejected(damage):
    rows = records()
    if damage == "short":
        rows.pop()
    elif damage == "wrap":
        rows[870]["next_reference_frame"] = 0
    elif damage == "nan":
        rows[0]["joint_mse"] = float("nan")
    else:
        rows[0]["joint_mse"] = -1
    with pytest.raises(ValueError):
        summarize(rows)


def test_nominal_overrides_are_explicit_and_do_not_mutate_training_owner():
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", ["task=g1_motion_tracking_deploy/unidr_single_gpu"])
    before = OmegaConf.to_container(cfg, resolve=True)
    plan = HoldoutPlan(Path("unused.pt"), "unused", cfg, None, {})
    override = nominal_override(plan, ROOT)
    assert OmegaConf.to_container(cfg, resolve=True) == before
    assert override["events"] == {}
    params = override["commands"]["motion"]["params"]
    assert params["sampling_mode"] == "start"
    assert params["joint_default_position_range"] == [0, 0]
    assert params["joint_position_range"] == [0, 0]
    assert params["pose_range"] == params["velocity_range"] == {}
    assert override["terminations"] == before["env"]["terminations"]


def test_reference_keeps_original_motion_and_nonzero_terminal_velocity():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "src/unilab/assets/robots/g1/scene_flat.xml"))
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, 30)]
    motion = ROOT / "src/unilab/assets/motions/g1/dance1_subject2_part.npz"
    phases = np.minimum(np.arange(1, 1120), 869)
    states = _reference_states(model, motion, phases, joints)
    assert states.shape == (1119, 1, 72)
    np.testing.assert_array_equal(states[-1], states[-250])
    assert np.max(np.abs(states[-1, 0, 43:])) > 1
