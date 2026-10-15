"""Isolated SDK-fake checks for motion-task COM, friction and velocity DR."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from unisim.backend.genesis.backend import GenesisBackend
from unisim.dr.types import IntervalRandomizationPlan, ResetRandomizationPayload


class _Entity:
    def __init__(self):
        self.velocity = np.arange(21, dtype=np.float32).reshape(3, 7) / 10
        self.qpos = np.arange(24, dtype=np.float32).reshape(3, 8)
        self.ctrl = np.array([[0.1], [0.2], [0.3]], np.float32)
        self.com = np.zeros((3, 2, 3), np.float32)
        self.mass = np.tile([0, 2], (3, 1)).astype(np.float32)
        self.ratio = np.ones((3, 8), np.float32)
        self.velocity_writes = []
        self.ratio_writes = []
        self.forward_com = None
        # Native ids deliberately differ from adapter ids; capsule and sphere
        # share a link. The source MJCF order is also deliberately different.
        self.geoms = [
            SimpleNamespace(
                idx=i,
                metadata={"name": name},
                link=SimpleNamespace(idx_local=body, name="" if body == 0 else "base"),
                type=SimpleNamespace(
                    name={"floor": "PLANE", "sphere": "SPHERE", "capsule": "CAPSULE"}[name]
                ),
                data={
                    "floor": np.array([0, 0, 1]),
                    "sphere": np.array([1]),
                    "capsule": np.array([1, 2]),
                }[name],
                init_pos=np.zeros(3),
                init_quat=np.array([1, 0, 0, 0]),
                friction=slide,
                friction_torsional=0,
                friction_rolling=0,
            )
            for i, name, body, slide in [
                (3, "floor", 0, 1),
                (5, "sphere", 1, 0.6),
                (7, "capsule", 1, 0.6),
            ]
        ]
        for geom in self.geoms:
            geom.data = np.pad(geom.data, (0, 7 - len(geom.data)))

    def set_links_inertial_mass(self, value, *, envs_idx):
        self.mass[envs_idx] = value

    def set_COM_shift(self, value, *, envs_idx):  # noqa: N802 - native SDK spelling
        self.com[envs_idx] = value

    def set_geoms_friction_ratio(self, value, *, geoms_idx, envs_idx):
        self.ratio[np.ix_(envs_idx, geoms_idx)] = value
        self.ratio_writes.append((list(envs_idx), list(geoms_idx)))

    def set_dofs_kp(self, *args, **kwargs):
        pytest.fail("COM/friction reset must not rewrite gains")

    set_dofs_kv = set_dofs_kp

    def get_dofs_velocity(self, *, dofs_idx_local, envs_idx):
        return self.velocity[np.ix_(envs_idx, dofs_idx_local)].copy()

    def set_qpos(self, value, *, envs_idx, zero_velocity):
        assert not zero_velocity
        self.qpos[envs_idx] = value
        self.forward_com = self.com.copy()

    def set_dofs_velocity(self, value, *, dofs_idx_local=None, envs_idx):
        if dofs_idx_local is None:
            dofs_idx_local = list(range(7))
        self.velocity[np.ix_(envs_idx, dofs_idx_local)] = value
        self.velocity_writes.append((list(envs_idx), list(dofs_idx_local)))


@pytest.fixture
def backend():
    result = GenesisBackend.__new__(GenesisBackend)
    result._entity = _Entity()
    result._scene = SimpleNamespace(sim=SimpleNamespace(rigid_solver=result._entity))
    result._metadata = SimpleNamespace(
        nbody=2,
        body_names=("", "base"),
        nq=8,
        nv=7,
        body_mass=np.array([0, 2], np.float32),
        body_ipos=np.array([[0, 0, 0], [0.02, 0.03, 0.04]], np.float32),
        geom_names=("floor", "capsule", "sphere"),
        geom_body_ids=np.array([0, 1, 1]),
        geom_collision=np.array([True, True, True]),
        geom_condim=np.array([3, 3, 3]),
        geom_size=np.ones((3, 3), np.float32),
        geom_types=("PLANE", "CAPSULE", "SPHERE"),
        geom_pos=np.zeros((3, 3)),
        geom_quat=np.tile([1, 0, 0, 0], (3, 1)),
        geom_friction=np.array(
            [[1, 0.005, 0.0001], [0.6, 0.005, 0.0001], [0.6, 0.005, 0.0001]], np.float32
        ),
    )
    result._base_link_idx = 1
    result._root_qpos_dim = 7
    result._root_qvel_dim = 6
    result._num_envs = 3
    result._closed = False
    result._materialized = True
    result._time_cache = np.array([0.1, 0.4, 0.8], np.float32)
    result._to_device = lambda value: value
    result._qvel_cache = (None, result._entity.velocity.copy())
    result._refresh_host_cache = lambda: np.copyto(result._qvel_cache[1], result._entity.velocity)
    return result


def test_geometry_identity_preserves_shared_link_shape_selection(backend):
    # The installed SDK's shared mesh cache can reuse another collider's name.
    backend._entity.geoms[1].metadata["name"] = "capsule"
    assert backend.get_geom_names() == ("floor", "sphere", "capsule")
    assert backend.get_geom_id("capsule") == 2
    np.testing.assert_array_equal(backend.get_geom_body_ids(), [0, 1, 1])
    with pytest.raises(ValueError, match="not found"):
        backend.get_geom_id("missing")
    rows = np.array([2, 0], np.int32)
    friction = np.tile(backend.get_reset_term_default("geom_friction"), (2, 1, 1))
    friction[:, backend.get_geom_id("capsule"), 0] = [0.3, 1.2]
    body_ipos = np.tile(backend.get_reset_term_default("body_ipos"), (2, 1, 1))
    body_ipos[:, 1] += [[0.01, -0.02, 0.03], [-0.01, 0.02, -0.03]]
    payload = ResetRandomizationPayload(body_ipos=body_ipos, geom_friction=friction)
    for _ in range(2):
        backend._apply_reset_randomization(payload, rows)
        np.testing.assert_allclose(backend._entity.ratio[:, 7], [2, 1, 0.5])
        np.testing.assert_array_equal(backend._entity.ratio[:, [3, 5]], 1)
        np.testing.assert_allclose(
            backend._entity.com[rows], body_ipos - backend.get_body_ipos(), atol=1e-8
        )
        np.testing.assert_array_equal(backend._entity.com[1], 0)
    # Absolute writes restore defaults, rather than multiplying last episode's draw.
    backend._apply_reset_randomization(
        ResetRandomizationPayload(
            geom_friction=np.tile(backend.get_geom_friction(), (1, 1, 1)),
            base_com_offset=np.zeros((1, 3)),
        ),
        np.array([2], np.int32),
    )
    np.testing.assert_array_equal(backend._entity.ratio[2], 1)
    np.testing.assert_array_equal(backend._entity.com[2], 0)
    assert backend._entity.ratio[0, 7] == 2
    # Selecting both foot shapes explicitly applies one shared coefficient,
    # without widening the operation to any other shape on that link.
    friction[:, backend.get_geom_id("sphere"), 0] = friction[:, 2, 0]
    backend._apply_reset_randomization(ResetRandomizationPayload(geom_friction=friction), rows)
    np.testing.assert_allclose(backend._entity.ratio[:, 5], [2, 1, 0.5])
    np.testing.assert_allclose(backend._entity.ratio[:, 7], [2, 1, 0.5])
    np.testing.assert_array_equal(backend._entity.ratio[:, 3], 1)


@pytest.mark.parametrize("field", ["torsional", "rolling"])
def test_friction_rejects_scaling_active_other_components(backend, field):
    geom = backend._entity.geoms[2]
    index = 1 if field == "torsional" else 2
    backend._metadata.geom_condim[1] = 4 if index == 1 else 6
    geom.friction_torsional = float(backend._metadata.geom_friction[1, 1])
    if index == 2:
        geom.friction_rolling = float(backend._metadata.geom_friction[1, 2])
    friction = np.tile(backend.get_geom_friction(), (1, 1, 1))
    friction[:, 2, 0] = 0.9
    with pytest.raises(NotImplementedError, match="cannot preserve"):
        backend._apply_reset_randomization(
            ResetRandomizationPayload(geom_friction=friction), np.array([0], np.int32)
        )
    assert not backend._entity.ratio_writes


def test_friction_rejects_other_columns_nonfinite_and_mapping_mismatch(backend):
    friction = np.tile(backend.get_geom_friction(), (1, 1, 1))
    friction[0, 2, 1] *= 2
    with pytest.raises(NotImplementedError, match="sliding friction only"):
        backend._sliding_friction_ratio(friction, 1)
    friction[0, 2, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        backend._sliding_friction_ratio(friction, 1)
    del backend._geom_native_ids
    backend._entity.geoms[2].link.name = ""
    with pytest.raises(RuntimeError, match="identity mismatch"):
        backend.get_geom_names()


def test_linear_kick_only_writes_selected_free_translation_dofs(backend):
    before_velocity = backend._entity.velocity.copy()
    before_qpos = backend._entity.qpos.copy()
    before_ctrl = backend._entity.ctrl.copy()
    before_time = backend._time_cache.copy()
    backend._entity.com[:] = 0.03
    backend._entity.ratio[:] = 0.75
    delta = np.zeros((3, 1, 3), np.float32)
    delta[2, 0] = [0.5, -0.25, 0.1]
    plan = IntervalRandomizationPlan(body_ids=np.array([1]), body_linear_velocity_delta=delta)
    backend.apply_interval_randomization(plan)
    expected = before_velocity.copy()
    expected[2, :3] += delta[2, 0]
    np.testing.assert_allclose(backend._entity.velocity, expected)
    np.testing.assert_allclose(backend.get_base_lin_vel(), expected[:, :3])
    np.testing.assert_array_equal(backend._entity.qpos, before_qpos)
    np.testing.assert_array_equal(backend._entity.ctrl, before_ctrl)
    np.testing.assert_array_equal(backend._time_cache, before_time)
    np.testing.assert_array_equal(backend._entity.com, np.float32(0.03))
    np.testing.assert_array_equal(backend._entity.ratio, 0.75)
    assert backend._entity.velocity_writes == [([2], [0, 1, 2])]
    with pytest.raises(NotImplementedError, match="free base"):
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(body_ids=np.array([0]), body_linear_velocity_delta=delta)
        )
    delta[:] = np.nan
    with pytest.raises(ValueError, match="finite"):
        backend.apply_interval_randomization(plan)


def test_com_is_written_before_reset_forward_kinematics(backend):
    rows = np.array([2, 0], np.int32)
    offset = np.array([[0.01, 0.02, -0.03], [-0.01, -0.02, 0.03]], np.float32)
    backend.set_state(
        rows,
        backend._entity.qpos[rows].copy(),
        backend._entity.velocity[rows].copy(),
        ResetRandomizationPayload(base_com_offset=offset),
    )
    np.testing.assert_allclose(backend._entity.forward_com[rows, 1], offset, atol=1e-8)
    np.testing.assert_array_equal(backend._entity.forward_com[1], 0)


@pytest.mark.skipif(
    os.environ.get("UNISIM_RUN_GENESIS_DR_NATIVE") != "1",
    reason="native Genesis DR requires an explicitly coordinated GPU run",
)
def test_genesis_native_motion_dr_roundtrip(tmp_path):
    """Run explicitly in a dedicated Genesis process after GPU coordination."""
    pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("native Genesis DR requires CUDA")
    from unisim.scene import SceneCfg

    model = tmp_path / "motion_dr.xml"
    model.write_text(
        """<mujoco><worldbody><geom name="floor" type="plane" size="0 0 0.1"/>
      <body name="base" pos="0 0 2"><freejoint/>
        <geom name="capsule" type="capsule" size="0.08 0.1" friction="0.6" mass="1"/>
        <geom name="sphere" type="sphere" size="0.04" pos="0.1 0 0" friction="0.6" mass="0.1"/>
        <site name="imu"/><body name="arm" pos="0.2 0 0"><joint name="hinge"/>
          <geom name="armgeom" type="sphere" size="0.04" mass="0.2"/></body>
      </body></worldbody><actuator><position name="hinge" joint="hinge" kp="10" kv="1"/>
      </actuator><sensor><velocimeter name="vel" site="imu"/><gyro name="gyro" site="imu"/>
      </sensor></mujoco>""",
        encoding="utf-8",
    )
    backend = GenesisBackend(SceneCfg(model_file=str(model)), 3, 0.005, base_name="base")
    try:
        backend.materialize()
        rows = np.array([2, 0], np.int32)
        qpos = np.tile(backend.get_default_qpos(), (2, 1))
        qpos[0, 3:7] = [np.cos(0.3), np.sin(0.3), 0, 0]
        qpos[1, 3:7] = [np.cos(0.4), 0, np.sin(0.4), 0]
        qvel = np.zeros((2, 7), np.float32)
        friction = np.tile(backend.get_geom_friction(), (2, 1, 1))
        capsule = backend.get_geom_id("capsule")
        sphere = backend.get_geom_id("sphere")
        friction[:, capsule, 0] = [0.3, 1.2]
        offset = np.array([[0.01, 0.02, -0.03], [-0.01, -0.02, 0.03]], np.float32)
        solver = backend._scene.sim.rigid_solver

        def assert_world_com_is_current():
            from unisim.utils.rotation import np_quat_apply_batched

            base_id = backend._base_link_idx
            shift = solver.get_links_COM_shift().cpu().numpy()[:, base_id]
            expected = backend.get_base_pos() + np_quat_apply_batched(
                backend.get_base_quat(), backend.get_body_ipos()[base_id] + shift
            )
            actual = (
                solver.get_links_pos(links_idx=[backend._link_start + base_id], ref="link_com")
                .cpu()
                .numpy()[:, 0]
            )
            np.testing.assert_allclose(actual, expected, atol=1e-6)

        payload = ResetRandomizationPayload(geom_friction=friction, base_com_offset=offset)
        for _ in range(2):
            backend.set_state(rows, qpos, qvel, payload)
            ratio = (
                solver.get_geoms_friction_ratio(geoms_idx=backend._geom_native_ids).cpu().numpy()
            )
            np.testing.assert_allclose(ratio[:, capsule] * 0.6, [1.2, 0.6, 0.3], atol=1e-6)
            np.testing.assert_array_equal(ratio[:, sphere], 1)
            com = solver.get_links_COM_shift().cpu().numpy()
            np.testing.assert_allclose(com[rows, backend._base_link_idx], offset, atol=1e-6)
            np.testing.assert_array_equal(com[1], 0)
            assert_world_com_is_current()
        friction[:, sphere, 0] = friction[:, capsule, 0]
        backend.set_state(rows, qpos, qvel, payload)
        ratio = solver.get_geoms_friction_ratio(geoms_idx=backend._geom_native_ids).cpu().numpy()
        np.testing.assert_allclose(ratio[:, sphere] * 0.6, [1.2, 0.6, 0.3], atol=1e-6)
        assert_world_com_is_current()
        backend.step(np.full((3, 1), 0.2, np.float32))
        assert_world_com_is_current()
        old_qpos = backend._entity.get_qpos().cpu().numpy().copy()
        old_qvel = backend._entity.get_dofs_velocity().cpu().numpy().copy()
        old_time = backend._time_cache.copy()
        old_sensor = backend.get_sensor_data("vel").copy()
        old_control_force = (
            backend._entity.get_dofs_control_force(dofs_idx_local=backend._actuated_dofs)
            .cpu()
            .numpy()
            .copy()
        )
        delta = np.zeros((3, 1, 3), np.float32)
        delta[2, 0] = [0.5, -0.25, 0.1]
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                body_ids=backend.get_body_ids(["base"]),
                body_linear_velocity_delta=delta,
            )
        )
        np.testing.assert_array_equal(backend._entity.get_qpos().cpu().numpy(), old_qpos)
        new_qvel = backend._entity.get_dofs_velocity().cpu().numpy()
        np.testing.assert_array_equal(new_qvel[:, 3:], old_qvel[:, 3:])
        np.testing.assert_allclose(new_qvel[:, :3], old_qvel[:, :3] + delta[:, 0], atol=1e-6)
        np.testing.assert_array_equal(backend._time_cache, old_time)
        from unisim.utils.rotation import np_quat_apply_inverse_batched

        np.testing.assert_allclose(
            backend.get_sensor_data("vel"),
            old_sensor + np_quat_apply_inverse_batched(backend.get_base_quat(), delta[:, 0]),
            atol=1e-6,
        )
        # The SDK has no target getter. With identical controlled qpos/qvel,
        # unchanged nonzero-gain PD force verifies the same control target.
        np.testing.assert_array_equal(
            backend._entity.get_dofs_control_force(dofs_idx_local=backend._actuated_dofs)
            .cpu()
            .numpy(),
            old_control_force,
        )
        np.testing.assert_array_equal(solver.get_links_COM_shift().cpu().numpy(), com)
        np.testing.assert_array_equal(
            solver.get_geoms_friction_ratio(geoms_idx=backend._geom_native_ids).cpu().numpy(), ratio
        )
    finally:
        backend.close()
