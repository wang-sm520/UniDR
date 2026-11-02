"""Guard original FK, source preservation, grounded stand, and lead-in timing."""

import numpy as np
import pytest
from scripts.make_flip_leadin import (
    DEFAULT_MODEL,
    DEFAULT_SOURCE,
    VELOCITY_STAND_SDK,
    make_leadin,
    verify_source_fk,
)

mujoco = pytest.importorskip("mujoco")


@pytest.fixture
def source_and_model():
    if not DEFAULT_SOURCE.exists() or not (DEFAULT_MODEL.parent / "assets").exists():
        pytest.skip("G1 motion and mesh assets are required")
    with np.load(DEFAULT_SOURCE) as archive:
        source = {key: archive[key] for key in archive.files}
    return source, mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL))


def test_leadin_preserves_source_and_has_grounded_continuous_stand(source_and_model):
    source, model = source_and_model
    motion, report = make_leadin(model, source)
    n = len(source["joint_pos"])
    assert len(motion["joint_pos"]) == n + 125
    assert abs(report["stand_lowest_foot_m"]) < 1e-12
    assert report["source_fk"]["body_position_max_error_m"] < 1e-4
    assert report["source_fk"]["body_angle_max_error_rad"] < 1e-3
    for key in source:
        assert motion[key].dtype == source[key].dtype
        if key != "fps":
            np.testing.assert_array_equal(motion[key][75 : 75 + n], source[key])
    np.testing.assert_array_equal(
        motion["joint_pos"][:26], np.tile(VELOCITY_STAND_SDK.astype(np.float32), (26, 1))
    )
    np.testing.assert_allclose(
        motion["joint_pos"][50], (VELOCITY_STAND_SDK + source["joint_pos"][0]) / 2, atol=1e-7
    )
    np.testing.assert_array_equal(motion["body_quat_w"][:26, 1, 1:3], 0)
    assert report["seams"]["25"]["joint_jump_rad"] == 0
    assert report["seams"]["75"]["joint_jump_rad"] < 0.002
    assert report["seams"][str(75 + n)]["joint_jump_rad"] == 0
    for key in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
        np.testing.assert_array_equal(motion[key][75 + n :], 0)


def test_fk_gate_rejects_wrong_body_positions_before_generation(source_and_model):
    source, model = source_and_model
    source["body_pos_w"][10, 16, 0] += 0.001
    with pytest.raises(ValueError, match="Source FK mismatch"):
        make_leadin(model, source)


def test_fk_gate_rejects_wrong_body_rotation(source_and_model):
    source, model = source_and_model
    source["body_quat_w"][10, 16] = [1, 0, 0, 0]
    with pytest.raises(ValueError, match="Source FK mismatch"):
        verify_source_fk(model, source)
