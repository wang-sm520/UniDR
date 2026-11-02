"""Prepend a grounded velocity-policy stand and smooth transition to the G1 flip.

The original clip, including its stored velocities, is copied exactly. New
samples use the motion loader's finite differences; the terminal hold has zero
velocity. The original FK must pass the strict gate before any output is saved.

Run from the repository root with ``uv run --no-sync python
scripts/make_flip_leadin.py --render-dir logs/flip-mimic-20261102/leadin``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from unilab.tasks.motion_tracking.common.motion_loader import (
    compute_motion_velocities,
    quat_slerp,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "src/unilab/assets/motions/g1/flip_360_001__A304.npz"
DEFAULT_OUTPUT = DEFAULT_SOURCE.with_name("flip_360_001__A304_leadin.npz")
DEFAULT_MODEL = ROOT / "src/unilab/assets/robots/g1/scene_flat.xml"
# unitree_rl_lab velocity/v0 default_joint_pos mapped through joint_ids_map.
# Kept here so regeneration does not require a separate reference checkout.
VELOCITY_STAND_SDK = np.array(
    [
        -0.1,
        0.0,
        0.0,
        0.3,
        -0.2,
        0.0,
        -0.1,
        0.0,
        0.0,
        0.3,
        -0.2,
        0.0,
        0.0,
        0.0,
        0.0,
        0.3,
        0.25,
        0.0,
        0.97,
        0.15,
        0.0,
        0.0,
        0.3,
        -0.25,
        0.0,
        0.97,
        -0.15,
        0.0,
        0.0,
    ],
    dtype=np.float64,
)
POSE_FIELDS = ("joint_pos", "body_pos_w", "body_quat_w")
VELOCITY_FIELDS = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")


def forward_kinematics(
    model: mujoco.MjModel, root_pos: np.ndarray, root_quat: np.ndarray, joints: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return body-origin poses in the original MuJoCo body-id order."""
    if model.nq != 36 or model.njnt != 30 or model.body(1).name != "pelvis":
        raise ValueError("Expected the G1 29-DoF model with world=0, pelvis=1")
    data = mujoco.MjData(model)
    positions = np.empty((len(joints), model.nbody, 3))
    quaternions = np.empty((len(joints), model.nbody, 4))
    for frame in range(len(joints)):
        data.qpos[:3] = root_pos[frame]
        data.qpos[3:7] = root_quat[frame]
        data.qpos[model.jnt_qposadr[1:]] = joints[frame]
        mujoco.mj_kinematics(model, data)
        positions[frame], quaternions[frame] = data.xpos, data.xquat
    return positions, quaternions


def verify_source_fk(model: mujoco.MjModel, source: dict[str, np.ndarray]) -> dict[str, float]:
    positions, quaternions = forward_kinematics(
        model, source["body_pos_w"][:, 1], source["body_quat_w"][:, 1], source["joint_pos"]
    )
    if positions.shape != source["body_pos_w"].shape:
        raise ValueError("Source and model body counts differ")
    expected = source["body_quat_w"].astype(np.float64)
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    dots = np.sum(expected * quaternions, axis=-1)
    position_error = float(np.max(np.abs(positions - source["body_pos_w"])))
    angle_error = float(np.max(2 * np.arccos(np.clip(np.abs(dots), 0, 1))))
    if not position_error < 1e-4 or not angle_error < 1e-3:
        raise ValueError(f"Source FK mismatch: position={position_error}, angle={angle_error}")
    return {"body_position_max_error_m": position_error, "body_angle_max_error_rad": angle_error}


def lowest_foot(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Exact lower support plane for the model's foot spheres and capsules."""
    bottoms = []
    for geom in range(model.ngeom):
        if not model.geom_contype[geom] or "foot" not in model.geom(geom).name:
            continue
        kind, size = model.geom_type[geom], model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = size[0]
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + size[1] * abs(data.geom_xmat[geom].reshape(3, 3)[2, 2])
        else:
            raise ValueError(f"Unsupported foot collision geometry: {model.geom(geom).name}")
        bottoms.append(data.geom_xpos[geom, 2] - extent)
    if not bottoms:
        raise ValueError("No foot collision geometries found")
    return float(min(bottoms))


def make_leadin(
    model: mujoco.MjModel, source: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict]:
    """25 stand + 50 transition + original + 50 hold samples, at 50 Hz."""
    if int(source["fps"].reshape(-1)[0]) != 50:
        raise ValueError("The flip lead-in requires a 50 Hz source")
    report = {"source_fk": verify_source_fk(model, source)}
    root0 = source["body_pos_w"][0, 1].astype(np.float64)
    quat0 = source["body_quat_w"][0, 1].astype(np.float64)
    quat0 /= np.linalg.norm(quat0)
    w, x, y, z = quat0
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    stand_quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    stand_pos = root0.copy()
    data = mujoco.MjData(model)
    data.qpos[:3], data.qpos[3:7], data.qpos[7:] = stand_pos, stand_quat, VELOCITY_STAND_SDK
    mujoco.mj_kinematics(model, data)
    stand_pos[2] -= lowest_foot(model, data)
    data.qpos[:3] = stand_pos
    mujoco.mj_kinematics(model, data)
    report["stand_lowest_foot_m"] = lowest_foot(model, data)
    report["stand_pelvis_height_m"] = float(stand_pos[2])

    # Frame 25 is tau=0; frame 75 (the first original frame) is tau=1.
    tau = np.arange(50, dtype=np.float64) / 50
    weight = 3 * tau**2 - 2 * tau**3
    prefix_joints = np.concatenate(
        [
            np.tile(VELOCITY_STAND_SDK, (25, 1)),
            VELOCITY_STAND_SDK + weight[:, None] * (source["joint_pos"][0] - VELOCITY_STAND_SDK),
        ]
    )
    prefix_pos = np.concatenate(
        [np.tile(stand_pos, (25, 1)), stand_pos + weight[:, None] * (root0 - stand_pos)]
    )
    prefix_quat = np.concatenate(
        [np.tile(stand_quat, (25, 1)), np.stack([quat_slerp(stand_quat, quat0, t) for t in weight])]
    )
    body_pos, body_quat = forward_kinematics(model, prefix_pos, prefix_quat, prefix_joints)
    result = {"fps": source["fps"].copy()}
    for key, prefix in zip(POSE_FIELDS, (prefix_joints, body_pos, body_quat), strict=True):
        result[key] = np.concatenate(
            [prefix.astype(source[key].dtype), source[key], np.repeat(source[key][-1:], 50, axis=0)]
        )
    n = len(source["joint_pos"])
    original = slice(75, 75 + n)
    joint_vel = np.empty_like(result["joint_pos"])
    body_lin_vel = np.empty_like(result["body_pos_w"])
    body_ang_vel = np.empty(result["body_pos_w"].shape, dtype=source["body_ang_vel_w"].dtype)
    for body in range(model.nbody):
        lin, ang, joint_vel = compute_motion_velocities(
            result["body_pos_w"][:, body],
            result["body_quat_w"][:, body],
            result["joint_pos"],
            1 / 50,
        )
        body_lin_vel[:, body], body_ang_vel[:, body] = lin, ang
    for key, values in zip(VELOCITY_FIELDS, (joint_vel, body_lin_vel, body_ang_vel), strict=True):
        values[original] = source[key]
        values[75 + n :] = 0
        result[key] = values.astype(source[key].dtype)
    for key in (*POSE_FIELDS, *VELOCITY_FIELDS):
        if not np.array_equal(result[key][original], source[key]):
            raise AssertionError(f"Original {key} changed")

    report.update(
        frames=len(result["joint_pos"]),
        fps=50,
        duration_frames_over_fps_s=len(result["joint_pos"]) / 50,
        original_start_frame=75,
        original_frames=n,
        original_fields_exact=list((*POSE_FIELDS, *VELOCITY_FIELDS)),
        original_velocity_max_difference={key: 0.0 for key in VELOCITY_FIELDS},
        velocity_method=(
            "New frames use compute_motion_velocities on each body trajectory (world-frame "
            "finite differences); source velocities are copied exactly, terminal hold is zero. "
            "The smoothstep reaches the moving source at rest, so velocity continuity at the "
            "splice is not imposed. Original source poses and velocities are never smoothed."
        ),
        seams={
            str(frame): {
                "joint_jump_rad": float(
                    np.max(np.abs(np.diff(result["joint_pos"][frame - 1 : frame + 1], axis=0)))
                ),
                "pelvis_position_jump_m": float(
                    np.linalg.norm(np.diff(result["body_pos_w"][frame - 1 : frame + 1, 1], axis=0))
                ),
                "joint_velocity_jump_rad_s": float(
                    np.max(np.abs(np.diff(result["joint_vel"][frame - 1 : frame + 1], axis=0)))
                ),
            }
            for frame in (25, 75, 75 + n)
        },
    )
    return result, report


def render_frames(model: mujoco.MjModel, motion: dict[str, np.ndarray], directory: Path) -> None:
    """Render the requested four phases, front and side, without modifying the model file."""
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth = model.vis.global_.offheight = 640
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, height=640, width=640) as renderer:
        for frame in (0, 25, 50, 75):
            data.qpos[:3] = motion["body_pos_w"][frame, 1]
            data.qpos[3:7] = motion["body_quat_w"][frame, 1]
            data.qpos[7:] = motion["joint_pos"][frame]
            mujoco.mj_forward(model, data)
            views = []
            for azimuth in (180, 90):
                camera = mujoco.MjvCamera()
                camera.lookat[:] = (*data.qpos[:2], 0.65)
                camera.distance, camera.elevation, camera.azimuth = 2.3, -8, azimuth
                renderer.update_scene(data, camera)
                views.append(renderer.render().copy())
            Image.fromarray(np.concatenate(views, axis=1)).save(
                directory / f"frame_{frame:03d}.png"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--render-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--stand-file", type=Path, help="Optional independent SDK-order .npy check")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        raise ValueError("The original motion must not be overwritten")
    if args.stand_file is not None:
        np.testing.assert_array_equal(np.load(args.stand_file), VELOCITY_STAND_SDK)
    with np.load(args.source) as archive:
        source = {key: archive[key] for key in archive.files}
    model = mujoco.MjModel.from_xml_path(str(args.model))
    motion, report = make_leadin(model, source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **{key: motion[key] for key in source})
    report.update(
        model=str(args.model.resolve()),
        source=str(args.source.resolve()),
        output=str(args.output.resolve()),
        source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        body_order=[model.body(i).name for i in range(model.nbody)],
    )
    if args.render_dir is not None:
        render_frames(model, motion, args.render_dir)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
