"""Step 2: the standalone runtime rebuilds UniLab's observation and action from raw sensors."""

from __future__ import annotations

import json
import shutil

import mujoco
import numpy as np
import pytest
from unidr_g1_deploy.bundle import OnnxPolicy, load_bundle
from unidr_g1_deploy.g1 import G1_29DOF_JOINT_NAMES, WAIST_PITCH, WAIST_YAW
from unidr_g1_deploy.math3d import (
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_rotate_inverse,
    quat_to_rot6d,
    torso_quat,
)
from unidr_g1_deploy.observation import ObservationBuilder, RobotState

OBS_ATOL = 2e-5
ACTION_ATOL = 1e-4


def _state(g, k, *, unilab_torso: bool = False, lagged_torso: bool = False) -> RobotState:
    """Raw robot state at policy step k, as the robot provides it.

    Pelvis quaternion and body-frame angular velocity (IMU), joint encoders; the torso
    comes from waist FK. ``unilab_torso=True`` instead feeds the torso orientation UniLab
    observed: its MuJoCo backend tracks body poses one 5 ms substep behind qpos/qvel.
    """
    quat = g["pelvis_quat"][k]
    state = RobotState(
        pelvis_quat=quat,
        gyro=(
            g["pelvis_gyro"][k]
            if "pelvis_gyro" in g
            else quat_rotate_inverse(quat, g["pelvis_ang_vel_w"][k])
        ),
        joint_pos=g["joint_pos"][k],
        joint_vel=g["joint_vel"][k],
    )
    if unilab_torso:
        state.torso_quat_override = g["torso_quat"][k]
    if lagged_torso:
        waist = slice(WAIST_YAW, WAIST_PITCH + 1)
        state.torso_quat_override = torso_quat(
            quat, g["joint_pos"][k][waist] - 0.005 * g["joint_vel"][k][waist]
        )
    return state


def _reset_flags(g) -> np.ndarray:
    if "reset" in g:
        return np.asarray(g["reset"], dtype=bool)
    # Legacy goldens are one uninterrupted episode starting at frame zero.
    return np.arange(len(g["frame"])) == 0


def _rebuild(g, bundle, **kw) -> np.ndarray:
    builder = ObservationBuilder(bundle)  # heading alignment = identity, as in UniLab
    resets = _reset_flags(g)
    out = []
    for k in range(len(g["frame"])):
        if resets[k]:
            builder.reset()
        last = (
            g["previous_action"][k]
            if "previous_action" in g
            else np.zeros(29, dtype=np.float32)
            if resets[k]
            else g["action"][k - 1]
        )
        out.append(builder.build(_state(g, k, **kw), int(g["frame"][k]), last))
    return np.stack(out)


def _angle(a, b):
    return 2 * np.arccos(np.clip(np.abs(quat_mul(quat_conj(a), quat_normalize(b))[:, 0]), 0, 1))


def test_golden_is_the_bundle_policy(case):
    bundle, golden = case
    meta = json.loads(str(golden["meta"]))
    assert meta["task"] == bundle.task_name
    assert golden["obs"].shape[1] == bundle.obs_dim
    assert tuple(meta["joint_names"]) == G1_29DOF_JOINT_NAMES
    assert np.isclose(meta["step_dt"], bundle.control_dt)
    resets = _reset_flags(golden)
    assert resets.shape == golden["frame"].shape
    assert resets[0]
    starts = np.maximum.accumulate(np.where(resets, np.arange(len(resets)), 0))
    np.testing.assert_array_equal(golden["frame"], np.arange(len(resets)) - starts)
    if "previous_action" in golden:
        np.testing.assert_array_equal(golden["previous_action"][resets], 0)
        continuing = np.flatnonzero(~resets)
        np.testing.assert_array_equal(
            golden["previous_action"][continuing], golden["action"][continuing - 1]
        )
    if "recorded_autoresets" in meta:
        assert meta["recorded_autoresets"] == np.count_nonzero(resets[1:])


def test_observation_formula_exact_given_unilab_torso(case):
    bundle, golden = case
    worst = np.abs(_rebuild(golden, bundle, unilab_torso=True) - golden["obs"]).max(axis=0)
    for term in bundle.layout:
        err = worst[term.offset : term.offset + term.width].max()
        print(f"observation {bundle.root.name}/{term.name}: max_abs_error={err:.9g}")
        assert err < OBS_ATOL, f"{term.name}: {err:.3g}"


def test_observation_and_action_parity_after_native_autoresets(case):
    bundle, golden = case
    meta = json.loads(str(golden["meta"]))
    if not meta.get("autoreset", False):
        return
    resets = np.flatnonzero(_reset_flags(golden))
    assert len(resets) > 1, "--autoreset golden must contain a recorded native reset"
    ends = np.append(resets[1:], len(golden["frame"]))
    # Require a reset observation plus three subsequent policy observations. A final
    # short segment may be cut off by --steps, but cannot be the only reset coverage.
    segments = [(start, end) for start, end in zip(resets[1:], ends[1:]) if end - start >= 4]
    assert segments, "record at least three control steps after a native autoreset"
    rebuilt = _rebuild(golden, bundle, unilab_torso=True)
    policy = OnnxPolicy(bundle)
    for start, _end in segments:
        for term in bundle.layout:
            columns = slice(term.offset, term.offset + term.width)
            err = np.max(
                np.abs(
                    rebuilt[start : start + 4, columns] - golden["obs"][start : start + 4, columns]
                )
            )
            assert err < OBS_ATOL, f"reset {start}, {term.name}: {err:.3g}"
        for k in range(start, start + 4):
            assert np.max(np.abs(policy(rebuilt[k]) - golden["action"][k])) < ACTION_ATOL
    print(f"autoreset parity {bundle.root.name}: {len(segments)} reset segments, 4 samples each")


def test_robot_sensor_observation_differs_only_in_torso_lag(case):
    """With current sensors every term but the anchor is exact; the anchor gap is the lag.

    Feeding the waist FK one 5 ms substep back (UniLab's post-step body poses) must remove
    most of the anchor gap; its size scales with waist speed (larger for the flip).
    """
    bundle, golden = case
    worst = np.abs(_rebuild(golden, bundle) - golden["obs"]).max(axis=0)
    anchor = next((t for t in bundle.layout if t.name == "motion_anchor_ori_b"), None)
    for term in bundle.layout:
        if term is not anchor:
            err = worst[term.offset : term.offset + term.width].max()
            assert err < OBS_ATOL, f"{term.name}: {err:.3g}"
    if anchor is None:
        return  # Every pelvis-based mimic term has already been checked against raw sensors.
    fresh = worst[anchor.offset : anchor.offset + anchor.width].max()
    lagged = np.abs(_rebuild(golden, bundle, lagged_torso=True) - golden["obs"]).max(axis=0)
    explained = lagged[anchor.offset : anchor.offset + anchor.width].max()
    assert fresh < 0.15 and (explained < 0.25 * fresh or fresh < 1e-4), (fresh, explained)


def test_unilab_torso_lags_waist_fk_by_one_substep(case):
    bundle, golden = case
    if not any(term.name == "motion_anchor_ori_b" for term in bundle.layout):
        pytest.skip("The pelvis-based mimic actor does not observe torso orientation")
    waist = golden["joint_pos"][:, WAIST_YAW : WAIST_PITCH + 1]
    rate = golden["joint_vel"][:, WAIST_YAW : WAIST_PITCH + 1]
    fresh = _angle(torso_quat(golden["pelvis_quat"], waist), golden["torso_quat"])
    lagged = _angle(torso_quat(golden["pelvis_quat"], waist - 0.005 * rate), golden["torso_quat"])
    assert fresh[0] < 1e-3  # equal right after reset, where the backend runs mj_forward
    assert lagged.max() < 0.2 * fresh.max() or fresh.max() < 1e-4


def test_onnx_reproduces_training_actor(case):
    bundle, golden = case
    policy = OnnxPolicy(bundle)
    diff = max(
        float(np.abs(policy(golden["obs"][k]) - golden["action"][k]).max())
        for k in range(len(golden["frame"]))
    )
    print(f"actor {bundle.root.name}: max_abs_error={diff:.9g}")
    assert diff < ACTION_ATOL


def test_torso_fk_matches_mujoco_model(g1_xml):
    model = mujoco.MjModel.from_xml_path(str(g1_xml))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    adr = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in G1_29DOF_JOINT_NAMES[WAIST_YAW : WAIST_PITCH + 1]
    ]
    for _ in range(50):
        pelvis = quat_normalize(rng.normal(size=4))
        waist = rng.uniform(-0.5, 0.5, size=3)
        data.qpos[3:7] = pelvis
        data.qpos[adr] = waist
        mujoco.mj_kinematics(model, data)
        rel = quat_mul(quat_conj(torso_quat(pelvis, waist)), data.xquat[torso])
        assert 1.0 - abs(rel[0]) < 1e-12


def test_rot6d_is_first_two_matrix_columns():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = quat_normalize(rng.normal(size=4))
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, q)
        assert np.allclose(quat_to_rot6d(q), mat.reshape(3, 3)[:, :2].reshape(-1), atol=1e-12)


def test_heading_alignment_cancels_arbitrary_imu_yaw(case):
    """On hardware the IMU heading is arbitrary; aligned observations must not depend on it."""
    bundle, golden = case
    k = 0
    base = ObservationBuilder(bundle)
    base.align_heading(_state(golden, k), k)
    reference = base.build(_state(golden, k), k, np.zeros(29))
    for yaw in (0.7, -2.5, 3.1):
        turned = _state(golden, k)
        q_yaw = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        turned.pelvis_quat = quat_mul(q_yaw, turned.pelvis_quat)
        builder = ObservationBuilder(bundle)
        builder.align_heading(turned, k)
        assert np.abs(builder.build(turned, k, np.zeros(29)) - reference).max() < 1e-6


def test_bundle_rejects_tampered_files(bundle_dir, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    load_bundle(copy)
    with open(copy / "policy.onnx", "ab") as handle:
        handle.write(b"\0")
    with pytest.raises(ValueError, match="sha256"):
        load_bundle(copy)


def test_reference_anchor_is_torso_fk(bundle):
    ref = bundle.reference
    fk = torso_quat(ref.pelvis_quat, ref.joint_pos[:, WAIST_YAW : WAIST_PITCH + 1])
    rel = quat_mul(quat_conj(fk), ref.anchor_quat)
    assert np.max(1.0 - np.abs(rel[:, 0])) < 1e-6


def test_layout_accepts_gravity_and_rejects_unmeasurable_terms(bundle):
    from unidr_g1_deploy.bundle import parse_layout

    manifest = json.loads(json.dumps(bundle.manifest))
    layout = manifest["input"]["layout"]
    layout.append(
        dict(
            name="projected_gravity",
            offset=154,
            width=3,
            history_length=1,
            owner={"func": "unilab.envs.mdp.projected_gravity"},
        )
    )
    manifest["input"]["shape"] = [1, 157]
    assert [t.name for t in parse_layout(manifest)][-1] == "projected_gravity"
    layout[-1] = dict(layout[-1], name="base_lin_vel")
    with pytest.raises(ValueError, match="not measurable"):
        parse_layout(manifest)
    manifest["input"]["layout"] = layout[:-1]
    manifest["input"]["shape"] = [1, 154]
    manifest["input"]["layout"][2]["owner"]["params"] = {"sensor_name": "torso_gyro"}
    with pytest.raises(ValueError, match="Unexpected owner"):
        parse_layout(manifest)


def test_projected_gravity_term_is_world_down_in_pelvis_frame(bundle):
    from unidr_g1_deploy.bundle import ObsTerm

    builder = ObservationBuilder(bundle)
    pitch = 0.4
    state = RobotState(
        pelvis_quat=np.array([np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]),
        gyro=np.zeros(3),
        joint_pos=bundle.reference.joint_pos[0],
        joint_vel=np.zeros(29),
    )
    builder.layout = (*bundle.layout, ObsTerm("projected_gravity", 154, 3))
    builder.dim = 157
    gravity = builder.build(state, 0, np.zeros(29))[154:]
    assert np.allclose(gravity, [np.sin(pitch), 0.0, -np.cos(pitch)], atol=1e-6)
