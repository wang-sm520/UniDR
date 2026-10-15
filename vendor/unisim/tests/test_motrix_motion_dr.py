"""Native CPU regressions for interval velocity kicks without reset."""

from __future__ import annotations

import numpy as np
import pytest

from unisim.dr.types import IntervalRandomizationPlan, ResetRandomizationPayload
from unisim.scene import SceneCfg


@pytest.fixture
def backend(tmp_path):
    pytest.importorskip("motrixsim")
    from unisim.backend.motrix.backend import MotrixBackend

    model = tmp_path / "motion_dr.xml"
    model.write_text(
        """<mujoco><worldbody><body name="base" pos="0 0 2"><freejoint/>
      <geom name="base_geom" type="sphere" size="0.1" mass="1" friction="0.6"/>
      <site name="imu"/><body name="arm" pos="0.2 0 0"><joint name="hinge"/>
        <geom name="arm_geom" type="sphere" size="0.04" mass="0.2"/></body>
      </body></worldbody><actuator><position name="hinge" joint="hinge" kp="10" kv="1"/>
      </actuator><sensor><velocimeter name="vel" site="imu"/><gyro name="gyro" site="imu"/>
      </sensor></mujoco>""",
        encoding="utf-8",
    )
    result = MotrixBackend(SceneCfg(model_file=str(model)), 3, 0.005, base_name="base")
    yield result


def test_motrix_linear_kick_preserves_native_state_and_refreshes_sensors(backend):
    rows = np.arange(3, dtype=np.int32)
    qpos = np.tile(backend.get_default_qpos(), (3, 1))
    qpos[:, 3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    qvel = np.tile(np.array([0.1, 0.2, -0.1, 0.3, -0.4, 0.2, 0.5], np.float32), (3, 1))
    friction = np.tile(backend.get_geom_friction(), (3, 1, 1))
    friction[:, backend.get_geom_id("base_geom"), 0] = [0.3, 0.8, 1.2]
    backend.set_state(
        rows,
        qpos,
        qvel,
        ResetRandomizationPayload(
            base_mass_delta=np.array([0.1, 0.2, 0.3], np.float32),
            base_com_offset=np.tile([0.01, -0.02, 0.03], (3, 1)),
            geom_friction=friction,
        ),
    )
    backend.data.actuator_ctrls = np.array([[0.15], [0.25], [0.35]], np.float32)
    bodies = backend.get_body_ids(["base", "arm"])
    before = {
        "qpos": np.asarray(backend.data.dof_pos).copy(),
        "qvel": np.asarray(backend.data.dof_vel).copy(),
        "ctrl": np.asarray(backend.data.actuator_ctrls).copy(),
        "links": backend.get_body_lin_vel_w(bodies).copy(),
        "ang": backend.get_body_ang_vel_w(bodies).copy(),
        "sensor": backend.get_sensor_data("vel").copy(),
        "gyro": backend.get_sensor_data("gyro").copy(),
        "mass": np.asarray(backend._body_link.get_mass_override(backend.data)).copy(),
        "com": np.asarray(backend._body_link.get_center_of_mass_override(backend.data)).copy(),
        "friction": np.asarray(
            backend._model.get_geom("base_geom").get_friction_override(backend.data)
        ).copy(),
    }
    # The native SDK exposes no clock. Trap every model operation other than FK
    # so a hidden step/reset cannot pass through this regression.
    native_model = backend._model

    class KickOnlyModel:
        def forward_kinematic(self, data):
            return native_model.forward_kinematic(data)

        def __getattr__(self, name):
            pytest.fail(f"velocity kick must not call model.{name}")

    delta = np.zeros((3, 1, 3), np.float32)
    delta[[0, 2], 0] = [[0.5, -0.25, 0.1], [-0.2, 0.1, 0.3]]
    backend._model = KickOnlyModel()
    try:
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                body_ids=bodies[:1],
                body_linear_velocity_delta=delta,
            )
        )
    finally:
        backend._model = native_model
    np.testing.assert_array_equal(backend.data.dof_pos, before["qpos"])
    np.testing.assert_array_equal(backend.data.actuator_ctrls, before["ctrl"])
    np.testing.assert_array_equal(backend.data.dof_vel[:, 3:], before["qvel"][:, 3:])
    np.testing.assert_allclose(
        backend.data.dof_vel[:, :3], before["qvel"][:, :3] + delta[:, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        backend.get_body_lin_vel_w(bodies), before["links"] + delta, atol=1e-6
    )
    np.testing.assert_allclose(backend.get_body_ang_vel_w(bodies), before["ang"], atol=1e-6)
    from unisim.utils.rotation import np_quat_apply_inverse_batched

    expected_sensor = before["sensor"] + np_quat_apply_inverse_batched(
        backend.get_base_quat(), delta[:, 0]
    )
    np.testing.assert_allclose(backend.get_sensor_data("vel"), expected_sensor, atol=1e-6)
    np.testing.assert_allclose(backend.get_sensor_data_batch(["vel"]), expected_sensor, atol=1e-6)
    np.testing.assert_allclose(
        backend.bind_sensor_data(("vel",)).read(), expected_sensor, atol=1e-6
    )
    np.testing.assert_array_equal(backend.get_sensor_data("gyro"), before["gyro"])
    np.testing.assert_array_equal(
        backend._body_link.get_mass_override(backend.data), before["mass"]
    )
    np.testing.assert_array_equal(
        backend._body_link.get_center_of_mass_override(backend.data), before["com"]
    )
    np.testing.assert_array_equal(
        native_model.get_geom("base_geom").get_friction_override(backend.data), before["friction"]
    )


def test_motrix_velocity_kick_rejects_unsupported_or_invalid_inputs(backend):
    ids = backend.get_body_ids(["base"])
    qvel = np.asarray(backend.data.dof_vel).copy()
    with pytest.raises(NotImplementedError, match="free base"):
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                body_ids=backend.get_body_ids(["arm"]),
                body_linear_velocity_delta=np.ones((3, 1, 3)),
            )
        )
    with pytest.raises(NotImplementedError, match="body_angular_velocity_delta"):
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                body_ids=ids,
                body_angular_velocity_delta=np.ones((3, 1, 3)),
            )
        )
    with pytest.raises(ValueError, match="finite"):
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                body_ids=ids,
                body_linear_velocity_delta=np.full((3, 1, 3), np.nan),
            )
        )
    np.testing.assert_array_equal(backend.data.dof_vel, qvel)
