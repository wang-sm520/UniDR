"""Native parameter and velocity boundaries without importing Kit or using a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from unisim.backend.isaacsim.dr import NativeDR
from unisim.backend.isaacsim.worker import _WorkerContext
from unisim.backend.subprocess_ipc import protocol

torch = pytest.importorskip("torch")


class NativeView:
    """Independent native storage; getters deliberately return detached copies."""

    def __init__(self):
        self.max_shapes = 3
        self.mass = np.array([[2, 3], [4, 5], [6, 7]], dtype=np.float32)
        self.com = np.zeros((3, 2, 7), dtype=np.float32)
        self.com[..., -1] = 1
        self.inertia = np.arange(54, dtype=np.float32).reshape(3, 2, 9)
        self.material = np.full((3, 3, 3), 0.6, dtype=np.float32)
        self.material[..., 2] = 0.2
        self.velocity = np.arange(18, dtype=np.float32).reshape(3, 6)
        self.stiffness = np.array([[40, 20], [40, 20], [40, 20]], dtype=np.float32)
        self.damping = np.array([[4, 2], [4, 2], [4, 2]], dtype=np.float32)

    def get_masses(self):
        return torch.from_numpy(self.mass.copy())

    def get_coms(self):
        return torch.from_numpy(self.com.copy())

    def get_inertias(self):
        return torch.from_numpy(self.inertia.copy())

    def get_material_properties(self):
        return torch.from_numpy(self.material.copy())

    def get_dof_stiffnesses(self):
        return torch.from_numpy(self.stiffness.copy())

    def get_dof_dampings(self):
        return torch.from_numpy(self.damping.copy())

    def get_root_velocities(self):
        return torch.from_numpy(self.velocity.copy())

    def set_masses(self, values, rows):
        self.mass[rows.numpy()] = values.numpy()[rows.numpy()]

    def set_coms(self, values, rows):
        self.com[rows.numpy()] = values.numpy()[rows.numpy()]

    def set_material_properties(self, values, rows):
        self.material[rows.numpy()] = values.numpy()[rows.numpy()]


class NativeBodyView:
    """Rigid body view with an order different from the articulation table."""

    def __init__(self, view):
        self.view = view
        self.order = np.array([3, 0, 5, 1, 4, 2])
        self.written = []

    def get_coms(self):
        return torch.from_numpy(self.view.com.reshape(-1, 7)[self.order].copy())

    def set_coms(self, values, rows):
        indices = rows.numpy()
        self.written.extend(indices.tolist())
        self.view.com.reshape(-1, 7)[self.order[indices]] = values.numpy()[indices]


def context():
    view = NativeView()
    body_view = NativeBodyView(view)

    def write_kp(values, env_ids):
        view.stiffness[env_ids.cpu().numpy()] = values.cpu().numpy()

    def write_kd(values, env_ids):
        view.damping[env_ids.cpu().numpy()] = values.cpu().numpy()

    ctx = SimpleNamespace(
        robot=SimpleNamespace(
            root_physx_view=view,
            write_joint_stiffness_to_sim=write_kp,
            write_joint_damping_to_sim=write_kd,
        ),
        num_envs=3,
        torch=torch,
        device="cpu",
        native_body_for_contract=np.array([1, 0]),
        native_joint_for_contract=np.array([1, 0]),
        contract_body_names=["root", "foot"],
        native_body_names=["foot", "root"],
        dr_body_view=body_view,
        dr_body_indices=np.argsort(body_view.order).reshape(3, 2),
    )
    return ctx, view


def geoms():
    return [
        dict(name=f"g{i}", body=body, contype=1, conaffinity=1)
        for i, body in enumerate(["root", "foot", "foot"])
    ]


def test_native_parameters_use_body_groups_without_accumulation():
    ctx, view = context()
    original_material = view.material.copy()
    dr = NativeDR(ctx, geoms(), [2, 1])
    np.testing.assert_array_equal(view.material, original_material)
    before = dr.read()
    payload = {term: values[[2, 0]].copy() for term, values in before.items()}
    payload["body_mass"][:, 0] += [1, 2]
    payload["body_ipos"][:, 0] += [[0.02, 0.03, 0.04], [-0.01, -0.02, -0.03]]
    payload["geom_friction"][:, :, 0] = [[0.6, 0.9, 0.9], [0.6, 0.4, 0.4]]
    dr.apply(np.array([2, 0]), payload)
    once = dr.read()
    dr.apply(np.array([2, 0]), payload)
    for term in before:
        np.testing.assert_allclose(dr.read()[term], once[term])
        np.testing.assert_array_equal(once[term][1], before[term][1])
        np.testing.assert_allclose(once[term][[2, 0]], payload[term])
        np.testing.assert_array_equal(dr.defaults[term], before[term])
    for row, value in zip([2, 0], [0.9, 0.4]):
        np.testing.assert_allclose(view.material[row, :2, :2], value)
    np.testing.assert_array_equal(view.material[:, 2], original_material[:, 2])
    np.testing.assert_array_equal(view.material[..., 2], original_material[..., 2])


def test_com_writes_only_changed_native_bodies_and_skips_repeated_values():
    ctx, view = context()
    dr = NativeDR(ctx, geoms(), [2, 1])
    view.set_coms = Mock(side_effect=AssertionError("whole articulation COM write"))
    payload = dr.defaults["body_ipos"][[2, 0]].copy()
    payload[:, 0] += [[0.02, 0.03, 0.04], [-0.01, -0.02, -0.03]]
    dr.apply(np.array([2, 0]), {"body_ipos": payload})
    assert ctx.dr_body_view.written == [2, 3]
    dr.apply(np.array([2, 0]), {"body_ipos": payload})
    assert ctx.dr_body_view.written == [2, 3]


def test_bad_friction_fails_before_any_native_write():
    ctx, view = context()
    dr = NativeDR(ctx, geoms(), [2, 1])
    before = dr.read()
    payload = {term: values[[0]].copy() for term, values in before.items()}
    payload["body_mass"] += 1
    payload["geom_friction"][..., 1] = 0.2
    with pytest.raises(NotImplementedError, match="torsional/rolling"):
        dr.apply(np.array([0]), payload)
    for term, values in before.items():
        np.testing.assert_array_equal(dr.read()[term], values)


def test_ignored_sdk_write_is_not_accepted_as_readback():
    ctx, view = context()
    dr = NativeDR(ctx, geoms(), [2, 1])
    view.set_masses = Mock()
    with pytest.raises(RuntimeError, match="readback"):
        dr.apply(np.array([1]), {"body_mass": dr.defaults["body_mass"][[1]] + 1})


@pytest.mark.parametrize("field", ["inertia", "inertial orientation"])
def test_mass_write_rejects_inertia_or_orientation_side_effects(field):
    ctx, view = context()
    dr = NativeDR(ctx, geoms(), [2, 1])
    original = view.set_masses

    def write(values, rows):
        original(values, rows)
        if field == "inertia":
            view.inertia[1, 0, 0] += 0.01
        else:
            view.com[1, 0, -1] = 0.99

    view.set_masses = write
    with pytest.raises(RuntimeError, match=f"changed {field}"):
        dr.apply(np.array([1]), {"body_mass": dr.defaults["body_mass"][[1]] + 1})


def test_nonuniform_geometry_payload_is_rejected_before_mass_write():
    ctx, view = context()
    dr = NativeDR(ctx, geoms(), [2, 1])
    payload = {name: values[[0]].copy() for name, values in dr.defaults.items()}
    payload["body_mass"] += 1
    payload["geom_friction"][0, 1, 0] = 0.9
    with pytest.raises(NotImplementedError, match="all collision geoms"):
        dr.apply(np.array([0]), payload)
    np.testing.assert_array_equal(dr.read()["body_mass"], dr.defaults["body_mass"])


def test_heterogeneous_native_materials_keep_mass_support_but_reject_friction():
    ctx, view = context()
    view.material[0, 0, 0] = 0.8
    dr = NativeDR(ctx, geoms(), [2, 1])
    assert "body_mass" in dr.metadata()["supported_reset_terms"]
    assert "geom_friction" not in dr.metadata()["supported_reset_terms"]
    with pytest.raises(NotImplementedError, match="geom_friction"):
        dr.apply(np.array([0]), {"geom_friction": np.zeros((1, 3, 3))})


def test_kick_only_changes_selected_world_linear_velocities():
    ctx = _WorkerContext(protocol)
    ctx.num_envs, ctx.num_bodies, ctx.num_dof = 3, 2, 1
    ctx.torch, ctx.device = torch, "cpu"
    view = NativeView()
    ctx.robot = Mock(root_physx_view=view)

    def write(values, *, env_ids):
        view.velocity[env_ids.numpy()] = values.numpy()

    ctx.robot.write_root_com_velocity_to_sim.side_effect = write
    ctx.slots = {
        name: np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        for name, shape in protocol.slot_shapes(3, 1, 2).items()
    }
    slots = {key: value.copy() for key, value in ctx.slots.items()}
    native = view.velocity.copy()
    delta = np.array([[0.2, -0.3, 0.1], [-0.4, 0.1, 0.3]], dtype=np.float32)
    ctx.velocity_delta({"env_ids": [2, 0], "delta": delta})
    expected = native.copy()
    expected[[2, 0], :3] += delta
    np.testing.assert_array_equal(view.velocity, expected)
    slots["root_state"][[2, 0], 7:10] += delta
    slots["body_state"][[2, 0], :, 7:10] += delta[:, None]
    for key, values in slots.items():
        np.testing.assert_array_equal(ctx.slots[key], values)
    ctx.robot.reset.assert_not_called()
    ctx.robot.write_joint_state_to_sim.assert_not_called()
    ctx.robot.write_root_pose_to_sim.assert_not_called()
    ctx.robot.update.assert_called_once_with(0.0)


def test_single_term_dr_skips_untouched_native_getters():
    ctx, view = context()
    dr = NativeDR(ctx, geoms(), [2, 1])
    view.get_masses = Mock(side_effect=AssertionError("unexpected mass read"))
    view.get_coms = Mock(side_effect=AssertionError("unexpected com read"))
    view.get_inertias = Mock(side_effect=AssertionError("unexpected inertia read"))
    view.get_material_properties = Mock(side_effect=AssertionError("unexpected material read"))
    view.get_dof_dampings = Mock(side_effect=AssertionError("unexpected kd read"))
    new_kp = dr.defaults["kp"][[1]] + 5.0
    dr.apply(np.array([1]), {"kp": new_kp})
    np.testing.assert_allclose(view.stiffness[1, ctx.native_joint_for_contract], new_kp[0])
    np.testing.assert_array_equal(
        view.stiffness[[0, 2]][:, ctx.native_joint_for_contract], dr.defaults["kp"][[0, 2]]
    )


def test_kp_readback_failure_raises_without_poisoning_shadow():
    ctx, view = context()
    dr = NativeDR(ctx, geoms(), [2, 1])
    ctx.robot.write_joint_stiffness_to_sim = Mock()  # ignored write
    with pytest.raises(RuntimeError, match="kp write/readback"):
        dr.apply(np.array([0]), {"kp": dr.defaults["kp"][[0]] + 3.0})
    np.testing.assert_array_equal(dr._shadow_kp_t.numpy(), view.stiffness)


def test_row_scoped_refresh_state_slots_preserves_untouched_rows():
    ctx = _WorkerContext(protocol)
    ctx.num_envs, ctx.num_bodies, ctx.num_dof = 3, 2, 2
    ctx.torch, ctx.device = torch, "cpu"
    ctx.env_origins = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float32
    )
    ctx.native_joint_for_contract = np.array([1, 0], dtype=np.int64)
    ctx.native_body_for_contract = np.array([1, 0], dtype=np.int64)
    root = np.arange(39, dtype=np.float32).reshape(3, 13)
    body = np.arange(78, dtype=np.float32).reshape(3, 2, 13)
    jpos = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    jvel = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype=np.float32)
    ctx.robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_state_w=torch.from_numpy(root.copy()),
            joint_pos=torch.from_numpy(jpos.copy()),
            joint_vel=torch.from_numpy(jvel.copy()),
            body_link_state_w=torch.from_numpy(body.copy()),
        )
    )
    ctx.slots = {
        name: np.full(shape, -99.0, dtype=np.float32)
        for name, shape in protocol.slot_shapes(3, 2, 2).items()
    }
    ctx.refresh_state_slots(rows=np.array([1], dtype=np.int64))
    np.testing.assert_array_equal(ctx.slots["root_state"][[0, 2]], -99.0)
    np.testing.assert_array_equal(ctx.slots["dof_state"][[0, 2]], -99.0)
    np.testing.assert_array_equal(ctx.slots["body_state"][[0, 2]], -99.0)
    expected_root_1 = root[1].copy()
    expected_root_1[:3] -= ctx.env_origins[1]
    np.testing.assert_array_equal(ctx.slots["root_state"][1], expected_root_1)
    np.testing.assert_array_equal(ctx.slots["dof_state"][1, :, 0], [4.0, 3.0])
    np.testing.assert_array_equal(ctx.slots["dof_state"][1, :, 1], [40.0, 30.0])
