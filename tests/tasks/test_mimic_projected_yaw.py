"""Independent projected-heading cases and exact training/deployment agreement."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from unilab.tasks.motion_tracking.common.mimic_observations import projected_yaw_quat
from unilab.utils.rotation import np_yaw_quat

ROOT = Path(__file__).parents[2]


def deploy_projected_yaw():
    # Load the standalone math module, without importing deployment dependencies.
    spec = importlib.util.spec_from_file_location(
        "deploy_math3d", ROOT / "deploy/unidr_g1_deploy/math3d.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.projected_yaw_quat


def reference_quaternions():
    with np.load(ROOT / "src/unilab/assets/motions/g1/flip_360_001__A304.npz") as motion:
        quat = motion["body_quat_w"][:, 1].copy()
    assert quat.shape == (225, 4)
    return quat


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_projected_yaw_matches_deployment_bit_for_bit(dtype):
    random = Rotation.random(4096, random_state=7).as_quat()[:, [3, 0, 1, 2]]
    near_vertical = Rotation.from_euler(
        "xyz",
        [
            [roll, pitch, yaw]
            for roll in (-0.9, 0, 0.7)
            for pitch in (-np.pi / 2 - 1e-7, -np.pi / 2, np.pi / 2, np.pi / 2 + 1e-7)
            for yaw in (-2.0, 0, 1.2)
        ],
    ).as_quat()[:, [3, 0, 1, 2]]
    quat = np.concatenate((reference_quaternions(), random, near_vertical)).astype(dtype)
    result = projected_yaw_quat(quat)
    np.testing.assert_array_equal(result, deploy_projected_yaw()(quat))
    np.testing.assert_array_equal(projected_yaw_quat(quat[0]), result[0])
    np.testing.assert_array_equal(
        projected_yaw_quat(quat[:12].reshape(3, 4, 4)), result[:12].reshape(3, 4, 4)
    )
    # SciPy supplies an independent rotation matrix for all three classes of input.
    matrix = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    heading = matrix[:, :2, 0].copy()
    use_z = np.linalg.norm(heading, axis=-1) <= 0.1
    heading[use_z] = matrix[use_z, :2, 2] * np.where(matrix[use_z, 2, 0] < 0, 1, -1)[:, None]
    angle = 0.5 * np.arctan2(heading[:, 1], heading[:, 0])
    expected = np.stack(
        (np.cos(angle), np.zeros_like(angle), np.zeros_like(angle), np.sin(angle)), axis=-1
    )
    # Near +/-pi the same rotation can have opposite quaternion signs.
    error = np.minimum(
        np.max(np.abs(result - expected), axis=-1), np.max(np.abs(result + expected), axis=-1)
    )
    assert error.max() < 2e-6
    print(
        f"projected yaw {dtype.__name__}: {len(quat)} cases, training/deploy bitwise equal; matrix error={error.max():.9g}"
    )


@pytest.mark.parametrize("pitch", [-np.pi / 2, np.pi / 2])
@pytest.mark.parametrize("yaw", [-2.0, 0.0, 1.2])
def test_vertical_x_uses_signed_z_heading(pitch, yaw):
    quat = Rotation.from_euler("xyz", [0, pitch, yaw]).as_quat()[[3, 0, 1, 2]]
    expected = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    np.testing.assert_allclose(projected_yaw_quat(quat), expected, atol=1e-14, rtol=0)


def test_original_reference_anchor_heading_jumps(capsys):
    quat = reference_quaternions()

    def max_jump(q):
        yaw = 2 * np.arctan2(q[:, 3], q[:, 0])
        return np.max(np.abs(np.angle(np.exp(1j * np.diff(yaw)))))

    before = max_jump(np_yaw_quat(quat))
    after = max_jump(projected_yaw_quat(quat))
    with capsys.disabled():
        print(f"225-frame anchor yaw max jump: atan2={before:.9g} rad; projected={after:.9g} rad")
    assert before > 1.0
    # The requested upstream rule can introduce a larger jump when it switches
    # axes. Report it honestly; continuity is not the acceptance criterion.
    assert np.isfinite(after) and 0 <= after <= np.pi
