"""Standalone 839-D layout, reference windows, history, and controller reset contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from unidr_g1_deploy.bundle import (
    FUTURE_STEPS,
    HISTORY_LAGS,
    KNOWN_TERMS,
    MIMIC_TERMS,
    PolicyBundle,
    ReferenceMotion,
    parse_layout,
)
from unidr_g1_deploy.controller import ControllerConfig, Mode, MotionController
from unidr_g1_deploy.g1 import G1_29DOF_JOINT_NAMES
from unidr_g1_deploy.math3d import quat_from_axis_angle, torso_quat
from unidr_g1_deploy.observation import ObservationBuilder, RobotState


def _manifest() -> dict:
    layout, offset = [], 0
    for name, (width, func) in MIMIC_TERMS.items():
        future = name.startswith("ref_")
        lags = (0, 1, 2) if name == "prev_actions" else HISTORY_LAGS
        owner = {"func": func, "noise": None}
        if future:
            owner["params"] = {"command_name": "motion", "future_steps": list(FUTURE_STEPS)}
        elif name == "root_ang_vel_history":
            owner["params"] = {"sensor_name": "pelvis_gyro"}
        elif name == "joint_pos_history":
            owner["params"] = {"command_name": "motion"}
        term = dict(
            name=name,
            offset=offset,
            width=width,
            size=width,
            history_length=1 if future else max(lags) + 1,
            history_order="oldest_first_within_term" if future else "listed_lags_newest_first",
            owner=owner,
            flatten_order="steps_then_components" if future else "lags_then_components",
            reset_fill="not_applicable"
            if future
            else "zeros"
            if name == "prev_actions"
            else "current_frame",
        )
        if future:
            term.update(future_steps=list(FUTURE_STEPS), window_clamp="clip_boundaries")
            if name == "ref_root_pos_future_local":
                term.update(
                    yaw_method="projected_yaw_quat",
                    x_axis_xy_threshold=0.1,
                    z_convention="absolute_height",
                )
        else:
            owner["history_lags"] = list(lags)
            term.update(history_lags=list(lags), history_storage="after_noise_clip_scale")
        layout.append(term)
        offset += width
    return {"input": {"shape": [1, offset], "layout": layout}, "task_name": "G1FlipTracking"}


@pytest.fixture
def mimic_bundle() -> PolicyBundle:
    frame = np.arange(225, dtype=np.float64)
    q = 0.001 * frame[:, None] + 0.01 * np.arange(29)[None]
    pelvis_quat = quat_from_axis_angle((0.0, 0.0, 1.0), 0.3 + frame * 0.003)
    reference = ReferenceMotion(
        50,
        q,
        np.ones_like(q) * 0.05,
        pelvis_quat,
        torso_quat(pelvis_quat, q[:, 12:15]),
        16,
        np.stack((0.01 * frame, 0.02 * frame, 0.7 + 0.0001 * frame**2), axis=-1),
    )
    manifest = _manifest()
    return PolicyBundle(
        root=Path("."),
        manifest=manifest,
        joint_names=G1_29DOF_JOINT_NAMES,
        default_joint_pos=np.linspace(-0.1, 0.1, 29),
        action_scale=np.full(29, 0.25),
        action_offset=np.zeros(29),
        kp=np.full(29, 30.0),
        kd=np.full(29, 2.0),
        joint_limits=np.tile([-2.0, 2.0], (29, 1)),
        control_dt=0.02,
        reference=reference,
        onnx_path=Path("unused.onnx"),
        input_name="obs",
        output_name="actions",
        layout=parse_layout(manifest),
    )


def _state(bundle, step=0, *, stamp=0.0):
    pitch = 0.005 * step
    return RobotState(
        pelvis_quat=np.array([np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]),
        gyro=np.array([step, step + 0.25, -step]),
        joint_pos=bundle.default_joint_pos + np.arange(29) * 0.01 + step,
        joint_vel=np.arange(29) * 0.1 + step * 2,
        stamp=stamp,
    )


def _term(bundle, observation, name):
    term = next(term for term in bundle.layout if term.name == name)
    return observation[term.offset : term.offset + term.width]


def test_layout_has_exact_dimensions_and_metadata(mimic_bundle):
    assert mimic_bundle.obs_dim == 839
    assert [term.width for term in mimic_bundle.layout] == [232, 48, 24, 21, 21, 203, 203, 87]
    assert [term.offset for term in mimic_bundle.layout] == [0, 232, 280, 304, 325, 346, 549, 752]
    assert mimic_bundle.layout[0].future_steps == FUTURE_STEPS
    assert mimic_bundle.layout[3].history_lags == HISTORY_LAGS
    assert mimic_bundle.layout[-1].history_lags == (0, 1, 2)


@pytest.mark.parametrize(
    "damage",
    [
        "order",
        "missing",
        "duplicate",
        "width",
        "size",
        "owner",
        "steps",
        "lags",
        "owner_lags",
        "history_order",
        "reset_fill",
        "flatten_order",
        "window_clamp",
        "noise",
        "scale",
        "clip",
        "delay",
        "input_width",
        "yaw_method",
        "x_axis_xy_threshold",
        "z_convention",
    ],
)
def test_layout_rejects_contract_drift(damage):
    manifest = _manifest()
    layout = manifest["input"]["layout"]
    if damage == "order":
        layout[0], layout[1] = layout[1], layout[0]
    elif damage == "missing":
        layout.pop()
    elif damage == "duplicate":
        layout[-1] = layout[-2]
    elif damage in {"width", "size"}:
        layout[0][damage] += 1
    elif damage == "owner":
        layout[0]["owner"]["func"] = "unexpected"
    elif damage == "steps":
        layout[0]["future_steps"][-1] = 5
    elif damage == "lags":
        layout[3]["history_lags"][-1] = 15
    elif damage == "owner_lags":
        layout[3]["owner"]["history_lags"][-1] = 15
    elif damage in {"history_order", "reset_fill", "flatten_order"}:
        layout[3][damage] = "unexpected"
    elif damage == "window_clamp":
        layout[0][damage] = "wrap"
    elif damage in {"yaw_method", "x_axis_xy_threshold", "z_convention"}:
        layout[2][damage] = "unexpected"
    elif damage in {"noise", "scale", "clip"}:
        layout[3]["owner"][damage] = 0.1
    elif damage == "delay":
        layout[3]["owner"]["delay_max_lag"] = 1
    else:
        manifest["input"]["shape"] = [1, 838]
    with pytest.raises(ValueError):
        parse_layout(manifest)


@pytest.mark.parametrize("gravity", [False, True])
def test_legacy_layout_needs_no_mimic_metadata(gravity):
    layout, offset = [], 0
    for name, (width, func, params) in KNOWN_TERMS.items():
        if name == "projected_gravity" and not gravity:
            continue
        owner = {"func": func}
        if params is not None:
            owner["params"] = params
        layout.append(dict(name=name, offset=offset, width=width, history_length=1, owner=owner))
        offset += width
    parsed = parse_layout({"input": {"shape": [1, offset], "layout": layout}})
    assert offset == (157 if gravity else 154)
    assert all(not term.future_steps and not term.history_lags for term in parsed)


@pytest.mark.parametrize("frame", [0, 1, 8, 220, 224])
def test_future_windows_clamp_and_flatten_steps_then_components(mimic_bundle, frame):
    bundle = mimic_bundle
    state = _state(bundle, 40)  # Nonzero pelvis pitch; torso also has nonzero waist angles.
    obs = ObservationBuilder(bundle).build(state, frame, np.zeros(29))
    indices = np.clip(frame + np.asarray(FUTURE_STEPS), 0, 224)
    np.testing.assert_array_equal(
        _term(bundle, obs, "ref_joint_pos_future"),
        bundle.reference.joint_pos[indices].astype(np.float32).reshape(-1),
    )
    pitch = 0.2
    cp, sp = np.cos(pitch), np.sin(pitch)
    robot_inverse = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    expected_orientation = []
    for index in indices:
        yaw = 0.3 + index * 0.003
        c, s = np.cos(yaw), np.sin(yaw)
        reference = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        expected_orientation.extend((robot_inverse @ reference)[:, :2].reshape(-1))
    np.testing.assert_allclose(
        _term(bundle, obs, "ref_root_ori_future_b"),
        expected_orientation,
        atol=1e-7,
    )
    displacement = bundle.reference.pelvis_pos[indices] - bundle.reference.pelvis_pos[frame]
    displacement[:, 2] = bundle.reference.pelvis_pos[indices, 2]
    yaw = 0.3 + frame * 0.003
    c, s = np.cos(yaw), np.sin(yaw)
    local = displacement @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    np.testing.assert_allclose(
        _term(bundle, obs, "ref_root_pos_future_local"), local.reshape(-1), atol=1e-7
    )


def test_future_local_position_uses_projected_yaw_fallback_and_absolute_height(mimic_bundle):
    # Ry(pi/2) Rx(pi/2): x points straight down, z points along world -y.
    # The projected z fallback therefore gives yaw=-pi/2, unlike atan2(0, 0).
    reference = replace(
        mimic_bundle.reference,
        pelvis_quat=np.tile([0.5, 0.5, 0.5, -0.5], (225, 1)),
    )
    bundle = replace(mimic_bundle, reference=reference)
    original_position = reference.pelvis_pos.copy()
    obs = ObservationBuilder(bundle).build(_state(bundle), 100, np.zeros(29))
    indices = 100 + np.asarray(FUTURE_STEPS)
    delta = original_position[indices] - original_position[100]
    expected = np.stack((-delta[:, 1], delta[:, 0], original_position[indices, 2]), axis=-1)
    np.testing.assert_allclose(
        _term(bundle, obs, "ref_root_pos_future_local").reshape(8, 3),
        expected,
        atol=1e-7,
    )
    np.testing.assert_array_equal(reference.pelvis_pos, original_position)


def _assert_history(bundle, obs, step, initial):
    for row, lag in enumerate(HISTORY_LAGS):
        sample = max(initial, step - lag)
        np.testing.assert_allclose(
            _term(bundle, obs, "root_ang_vel_history").reshape(7, 3)[row],
            [sample, sample + 0.25, -sample],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _term(bundle, obs, "projected_gravity_history").reshape(7, 3)[row],
            [np.sin(0.005 * sample), 0.0, -np.cos(0.005 * sample)],
            atol=1e-7,
        )
        np.testing.assert_allclose(
            _term(bundle, obs, "joint_pos_history").reshape(7, 29)[row],
            np.arange(29) * 0.01 + sample,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            _term(bundle, obs, "joint_vel_history").reshape(7, 29)[row],
            np.arange(29) * 0.1 + sample * 2,
            atol=1e-5,
        )
    actions = _term(bundle, obs, "prev_actions").reshape(3, 29)
    for lag in range(3):
        previous = step - lag
        np.testing.assert_array_equal(actions[lag], 0.0 if previous <= initial else previous)


def test_noncontiguous_history_values_and_reset_after_ring_wrap(mimic_bundle):
    builder = ObservationBuilder(mimic_bundle)
    for initial in (0, 100):
        builder.reset()
        for step in range(initial, initial + 36):
            obs = builder.build(_state(mimic_bundle, step), step, np.full(29, step))
            assert obs.dtype == np.float32
            _assert_history(mimic_bundle, obs, step, initial)
    assert {name: value.shape[0] for name, value in builder._history.items()} == {
        "root_ang_vel_history": 17,
        "projected_gravity_history": 17,
        "joint_pos_history": 17,
        "joint_vel_history": 17,
        "prev_actions": 3,
    }


def test_reset_retains_heading_and_future_local_position_is_heading_invariant(mimic_bundle):
    builder = ObservationBuilder(mimic_bundle)
    state = _state(mimic_bundle, 3)
    plain = builder.build(state, 3, np.zeros(29))
    builder.align_heading(state, 3)
    alignment = builder.align.copy()
    builder.reset()
    np.testing.assert_array_equal(builder.align, alignment)
    aligned = builder.build(state, 3, np.zeros(29))
    np.testing.assert_array_equal(
        _term(mimic_bundle, aligned, "ref_root_pos_future_local"),
        _term(mimic_bundle, plain, "ref_root_pos_future_local"),
    )


def test_reference_extensions_preserve_pelvis_position_and_legacy_constructor(mimic_bundle):
    reference = mimic_bundle.reference
    prehold = reference.with_prehold(0.04)
    hold = reference.with_hold(0.04)
    settle = reference.with_settle(0.04, 0.04)
    np.testing.assert_array_equal(prehold.pelvis_pos[:2], np.repeat(reference.pelvis_pos[:1], 2, 0))
    np.testing.assert_array_equal(prehold.pelvis_pos[2:], reference.pelvis_pos)
    np.testing.assert_array_equal(hold.pelvis_pos[:-2], reference.pelvis_pos)
    np.testing.assert_array_equal(hold.pelvis_pos[-2:], np.repeat(reference.pelvis_pos[-1:], 2, 0))
    np.testing.assert_array_equal(
        settle.pelvis_pos[-4:], np.repeat(reference.pelvis_pos[-1:], 4, 0)
    )
    old = replace(reference, pelvis_pos=None)
    assert old.with_hold(0.04).pelvis_pos is None
    assert old.with_prehold(0.04).pelvis_pos is None
    assert old.with_settle(0.04, 0.04).pelvis_pos is None
    with pytest.raises(ValueError, match="reference pelvis positions"):
        ObservationBuilder(replace(mimic_bundle, reference=old))


@pytest.mark.parametrize("source", [Mode.FIXSTAND, Mode.LOCO])
def test_controller_reentry_resets_history_from_each_start_mode(mimic_bundle, source):
    observations = []

    def policy(obs):
        observations.append(obs.copy())
        return np.ones(29, dtype=np.float32)

    controller = MotionController(
        mimic_bundle,
        policy,
        ControllerConfig(fixstand_duration=0.0, align_heading=False, max_tilt=None),
    )
    # Seed a previous episode, then exercise the actual start request path twice.
    for step in range(20):
        controller.builder.build(_state(mimic_bundle, step), step, np.full(29, 7.0))
    for restart in range(2):
        controller.mode = source
        state = _state(mimic_bundle, restart + 1, stamp=float(restart))
        state.joint_pos = mimic_bundle.reference.joint_pos[0].copy()
        controller.request("start")
        controller.tick(state, float(restart))
        assert controller.mode is Mode.MIMIC, controller.reason
        obs = observations[-1]
        np.testing.assert_array_equal(_term(mimic_bundle, obs, "prev_actions"), 0.0)
        np.testing.assert_array_equal(
            _term(mimic_bundle, obs, "root_ang_vel_history").reshape(7, 3),
            np.repeat(state.gyro[None], 7, axis=0),
        )
        for step in range(20):
            controller.builder.build(_state(mimic_bundle, step + 30), step, np.full(29, 9.0))
