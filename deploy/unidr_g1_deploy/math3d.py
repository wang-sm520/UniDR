"""Quaternion helpers. All quaternions are (w, x, y, z), as in UniLab and the Unitree IMU."""

from __future__ import annotations

import numpy as np


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_from_axis_angle(axis: tuple[float, float, float], angle: np.ndarray) -> np.ndarray:
    half = 0.5 * np.asarray(angle, dtype=np.float64)
    s = np.sin(half)
    return np.stack((np.cos(half), axis[0] * s, axis[1] * s, axis[2] * s), axis=-1)


def quat_slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Shortest-path slerp from ``a`` to ``b`` at fractions ``t`` (array) -> (len(t), 4)."""
    a, b = quat_normalize(a), quat_normalize(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    t = np.asarray(t, dtype=np.float64)[:, None]
    if dot > 0.9995:
        return quat_normalize((1 - t) * a + t * b)
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * a + np.sin(t * theta) * b) / np.sin(theta)


def yaw_quat(q: np.ndarray) -> np.ndarray:
    """Pure-yaw quaternion with the heading of ``q`` (same formula as UniLab/unitree_rl_lab)."""
    w, x, y, z = np.moveaxis(np.asarray(q, dtype=np.float64), -1, 0)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return quat_from_axis_angle((0.0, 0.0, 1.0), yaw)


def projected_yaw_quat(quat: np.ndarray, x_axis_xy_threshold: float = 0.1) -> np.ndarray:
    """MimicLite heading from projected x, or signed z when x is nearly vertical.

    Input is a unit quaternion in wxyz order. The strict threshold and fallback
    sign match mimic_lite.tasks.transforms.projected_yaw_quat. Keep the standalone
    deployment implementation numerically identical; parity tests cover both.
    """
    w, x, y, z = np.moveaxis(np.asarray(quat, dtype=np.float64), -1, 0)
    x_axis_xy = np.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)), axis=-1)
    x_axis_z = 2.0 * (x * z - w * y)
    z_axis_xy = np.stack((2.0 * (x * z + w * y), 2.0 * (y * z - w * x)), axis=-1)
    fallback = np.where((x_axis_z < 0.0)[..., None], z_axis_xy, -z_axis_xy)
    heading = np.where(
        (np.linalg.norm(x_axis_xy, axis=-1) > x_axis_xy_threshold)[..., None],
        x_axis_xy,
        fallback,
    )
    half_yaw = 0.5 * np.arctan2(heading[..., 1], heading[..., 0])
    zeros = np.zeros_like(half_yaw)
    return np.stack((np.cos(half_yaw), zeros, zeros, np.sin(half_yaw)), axis=-1)


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Express world vector ``v`` in the frame of ``q``."""
    qv = np.concatenate((np.zeros(np.shape(v)[:-1] + (1,)), v), axis=-1)
    return quat_mul(quat_mul(quat_conj(q), qv), q)[..., 1:]


def quat_to_rot6d(q: np.ndarray) -> np.ndarray:
    """First two rotation-matrix columns flattened row-major: R00, R01, R10, R11, R20, R21.

    Matches ``unilab.tasks.motion_tracking.common.kernels._quat_to_rot6d_components`` and
    unitree_rl_lab ``motion_anchor_ori_b``.
    """
    w, x, y, z = np.moveaxis(np.asarray(q, dtype=np.float64), -1, 0)
    return np.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
        ),
        axis=-1,
    )


def torso_quat(pelvis_quat: np.ndarray, waist: np.ndarray) -> np.ndarray:
    """Torso orientation from the pelvis orientation and waist (yaw, roll, pitch) angles.

    In the G1 MJCF ``waist_yaw_link``/``waist_roll_link``/``torso_link`` have identity
    body rotations and joint axes z, x, y, so torso = pelvis * Rz(yaw) * Rx(roll) * Ry(pitch).
    """
    waist = np.asarray(waist, dtype=np.float64)
    q = quat_mul(pelvis_quat, quat_from_axis_angle((0.0, 0.0, 1.0), waist[..., 0]))
    q = quat_mul(q, quat_from_axis_angle((1.0, 0.0, 0.0), waist[..., 1]))
    return quat_mul(q, quat_from_axis_angle((0.0, 1.0, 0.0), waist[..., 2]))


def tilt_angle(q: np.ndarray) -> float:
    """Angle between the body z axis and world up (rad); unitree_rl_lab ``bad_orientation``."""
    g = quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0]))
    return float(np.arccos(np.clip(-g[..., 2], -1.0, 1.0)))
