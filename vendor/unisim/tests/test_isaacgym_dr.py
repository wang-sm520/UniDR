"""Native property boundaries and deferred kicks with SDK doubles, no engines."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from unisim.backend.isaacgym import dr, worker
from unisim.backend.isaacgym.backend import IsaacGymBackend
from unisim.backend.subprocess_ipc import protocol
from unisim.backend.subprocess_ipc.backend import MjcfSubprocessBackend
from unisim.factory import create_backend


class _Gym:
    def __init__(self):
        self.properties = [
            [
                SimpleNamespace(
                    mass=2.0 + env + body,
                    com=SimpleNamespace(x=0.1 * env, y=0.2 * body, z=-0.1),
                    inertia=np.eye(3) * (body + 1),
                )
                for body in range(2)
            ]
            for env in range(3)
        ]
        self.writes = []
        self.ignore = False

    def get_actor_rigid_body_properties(self, env, actor):
        assert actor == 10 + env
        return copy.deepcopy(self.properties[env])

    def set_actor_rigid_body_properties(self, env, actor, values, recompute):
        assert actor == 10 + env
        self.writes.append((env, recompute))
        if not self.ignore:
            self.properties[env] = copy.deepcopy(values)
        return True


def _randomization(*, gpu=True, physx=None):
    gym = _Gym()
    owner = dr.ActorRandomization(
        gym,
        [0, 1, 2],
        [10, 11, 12],
        ["root", "foot"],
        [{"name": "pad", "body": "foot", "contype": 1, "conaffinity": 1}],
        gpu,
        gpu if physx is None else physx,
    )
    return gym, owner


def test_selected_mass_is_absolute_native_readback_without_inertia_change():
    gym, owner = _randomization(gpu=False, physx=True)
    before = owner.read()
    inertia = [[body.inertia.copy() for body in row] for row in gym.properties]
    values = np.array([[9.0, 10.0], [11.0, 12.0]])
    for _ in range(2):
        owner.apply(np.array([2, 0]), {"body_mass": values})
        actual = owner.read()
        np.testing.assert_array_equal(actual["body_mass"][[2, 0]], values)
        np.testing.assert_array_equal(actual["body_mass"][1], before["body_mass"][1])
        np.testing.assert_array_equal(actual["body_ipos"], before["body_ipos"])
    np.testing.assert_array_equal(owner.defaults["body_mass"], before["body_mass"])
    for env, row in enumerate(gym.properties):
        for body, value in enumerate(row):
            np.testing.assert_array_equal(value.inertia, inertia[env][body])
    assert gym.writes == [(2, False), (0, False)] * 2
    gym.properties[1][0].mass = 77.0
    assert owner.read()["body_mass"][1, 0] == 77.0


def test_gpu_pipeline_rejects_body_mass_com_and_unmapped_friction_before_any_write():
    gym, owner = _randomization(gpu=True, physx=True)
    for name, shape, message in (
        ("body_mass", (1, 2), "GPU tensor pipeline"),
        ("body_ipos", (1, 2, 3), "GPU pipeline"),
        ("geom_friction", (1, 1, 3), "verified importer mapping"),
    ):
        with pytest.raises(NotImplementedError, match=message):
            owner.apply(np.array([0]), {name: np.ones(shape)})
    assert gym.writes == []
    metadata = owner.metadata()
    assert metadata["supported_reset_terms"] == []
    assert "geom_friction" not in metadata["defaults"]
    assert "body_mass" in metadata["unsupported_reasons"]
    assert metadata["geom_body_ids"] == [1]


def test_cpu_com_updates_only_selected_actor_and_uses_real_getter():
    gym, owner = _randomization(gpu=False)
    before = owner.read()
    desired = np.array([[[0.3, -0.2, 0.1], [-0.4, 0.2, 0.3]]])
    owner.apply(np.array([1]), {"body_ipos": desired})
    actual = owner.read()
    np.testing.assert_array_equal(actual["body_ipos"][1:2], desired)
    np.testing.assert_array_equal(actual["body_ipos"][[0, 2]], before["body_ipos"][[0, 2]])
    np.testing.assert_array_equal(actual["body_mass"], before["body_mass"])
    assert owner.metadata()["supported_reset_terms"] == ["body_ipos", "body_mass"]
    gym.ignore = True
    with pytest.raises(RuntimeError, match="native body_ipos readback"):
        owner.apply(np.array([1]), {"body_ipos": desired + 1})


def test_cpu_tensors_with_gpu_physx_support_mass_and_reject_com_before_any_native_write():
    gym, owner = _randomization(gpu=False, physx=True)
    assert owner.supported == {"body_mass"}
    assert "body_ipos" not in owner.supported
    with pytest.raises(NotImplementedError, match="require CPU PhysX"):
        owner.apply(
            np.array([0]),
            {"body_mass": [[9, 10]], "body_ipos": np.zeros((1, 2, 3))},
        )
    assert gym.writes == []


@pytest.mark.parametrize(
    "ids, values",
    [([0, 0], [[1, 2], [3, 4]]), ([3], [[1, 2]]), ([0], [[-1, 2]]), ([0], [[np.nan, 2]])],
)
def test_invalid_properties_do_not_reach_native_setter(ids, values):
    gym, owner = _randomization(gpu=False, physx=True)
    with pytest.raises(ValueError):
        owner.apply(np.asarray(ids), {"body_mass": values})
    assert gym.writes == []


class _ShapeGym(_Gym):
    def __init__(self):
        super().__init__()
        self.shapes = [
            [
                SimpleNamespace(
                    friction=0.6 if shape < 3 else 0.8,
                    torsion_friction=0.03,
                    rolling_friction=0.04,
                    restitution=0.2,
                )
                for shape in range(4)
            ]
            for _ in range(3)
        ]
        self.shape_writes = []

    def get_actor_rigid_body_shape_indices(self, env, actor):
        # Reverse body/shape ordering, and more shapes than logical geoms.
        return [SimpleNamespace(start=3, count=1), SimpleNamespace(start=0, count=3)]

    def get_actor_rigid_shape_properties(self, env, actor):
        return copy.deepcopy(self.shapes[env])

    def set_actor_rigid_shape_properties(self, env, actor, shapes):
        self.shape_writes.append(env)
        if not self.ignore:
            self.shapes[env] = copy.deepcopy(shapes)
        return True


def _shape_randomization(gym=None):
    gym = _ShapeGym() if gym is None else gym
    owner = dr.ActorRandomization(
        gym,
        [0, 1, 2],
        [10, 11, 12],
        ["root", "foot"],
        [
            {"name": name, "body": body, "contype": 1, "conaffinity": 1}
            for name, body in (("base_geom", "root"), ("capsule", "foot"), ("sphere", "foot"))
        ],
        False,
        False,
    )
    return gym, owner


def test_all_body_shapes_receive_absolute_friction_with_true_native_readback():
    gym, owner = _shape_randomization()
    before = owner.read()
    target = before["geom_friction"][[2]].copy()
    target[0, 1:, 0] = 1.1
    for _ in range(2):
        owner.apply(np.array([2]), {"geom_friction": target})
        actual = owner.read()
        np.testing.assert_allclose(actual["geom_friction"][[2]], target)
        np.testing.assert_array_equal(actual["geom_friction"][:2], before["geom_friction"][:2])
        np.testing.assert_array_equal(actual["body_mass"], before["body_mass"])
        np.testing.assert_array_equal(actual["body_ipos"], before["body_ipos"])
    assert [shape.friction for shape in gym.shapes[2]] == [1.1, 1.1, 1.1, 0.8]
    assert all(shape.restitution == 0.2 for shape in gym.shapes[2])
    np.testing.assert_array_equal(target[0, :, 1:], [[0.03, 0.04]] * 3)
    assert gym.writes == []
    assert gym.shape_writes == [2, 2]
    assert owner.metadata()["friction_mapping"] == "uniform-per-body-all-native-shapes"
    gym.shapes[1][0].friction = 0.9
    with pytest.raises(NotImplementedError, match="nonuniform within body 'foot'"):
        owner.read()


@pytest.mark.parametrize("change_tail", [False, True])
def test_partial_body_friction_or_torsion_change_is_rejected_before_mass_write(change_tail):
    gym, owner = _shape_randomization()
    target = owner.defaults["geom_friction"][[0]].copy()
    target[0, 1, 1 if change_tail else 0] += 0.1
    with pytest.raises(NotImplementedError, match="preserves native|all contact geoms"):
        owner.apply(np.array([0]), {"geom_friction": target, "body_mass": [[9, 10]]})
    assert gym.writes == gym.shape_writes == []


def test_native_nonuniform_shapes_disable_capability_and_ignored_write_is_detected():
    gym = _ShapeGym()
    gym.shapes[0][1].friction = 0.7
    _, owner = _shape_randomization(gym)
    assert "geom_friction" not in owner.supported
    assert "nonuniform" in owner.metadata()["unsupported_reasons"]["geom_friction"]
    gym, owner = _shape_randomization()
    gym.ignore = True
    target = owner.defaults["geom_friction"][[0]].copy()
    target[0, 1:, 0] = 0.9
    with pytest.raises(RuntimeError, match="native shape friction readback"):
        owner.apply(np.array([0]), {"geom_friction": target})


def test_native_material_cache_collision_remains_a_readback_error():
    class CachedMaterialGym(_ShapeGym):
        def __init__(self):
            super().__init__()
            self.materials = {}

        def set_actor_rigid_shape_properties(self, env, actor, shapes):
            cached = copy.deepcopy(shapes)
            for shape in cached:
                requested = float(np.float32(shape.friction))
                shape.friction = self.materials.setdefault(f"{requested:.6f}", requested)
            return super().set_actor_rigid_shape_properties(env, actor, cached)

    _, owner = _shape_randomization(CachedMaterialGym())
    values = np.asarray([0.3000006, 0.3000014], dtype=np.float32)
    assert f"{values[0]:.6f}" == f"{values[1]:.6f}"
    target = owner.defaults["geom_friction"][[0]].copy()
    target[0, 1:, 0] = values[0]
    owner.apply(np.array([0]), {"geom_friction": target})
    target[0, 1:, 0] = values[1]
    with pytest.raises(RuntimeError, match=r"env=1, shape=0, field=0.*shape_writes=2"):
        owner.apply(np.array([1]), {"geom_friction": target})


class _Tensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def view(self, *shape):
        return _Tensor(self.array.reshape(shape))

    def to(self, _device):
        return self

    def long(self):
        return self.array.astype(np.int64)

    def cpu(self):
        return self

    def numpy(self):
        return self.array

    def __getitem__(self, key):
        return _Tensor(self.array[key])

    def __setitem__(self, key, value):
        self.array[key] = value.array


def _context():
    ctx = worker._WorkerContext(protocol)
    ctx.num_envs, ctx.num_bodies, ctx.num_dof = 3, 2, 1
    ctx.torch = SimpleNamespace(from_numpy=_Tensor)
    ctx.gymtorch = SimpleNamespace(unwrap_tensor=lambda value: value.array)
    ctx.gym = SimpleNamespace(
        set_actor_root_state_tensor_indexed=Mock(),
        set_dof_state_tensor_indexed=Mock(),
    )
    ctx._root_state = _Tensor(np.arange(39, dtype=np.float32).reshape(3, 13))
    ctx._dof_state = _Tensor(np.arange(6, dtype=np.float32).reshape(3, 1, 2))
    ctx._pending_reset_rows = np.zeros(3, dtype=bool)
    ctx._pending_root_rows = np.zeros(3, dtype=bool)
    ctx.slots = {
        "root_state": ctx._root_state.array.copy(),
        "body_state": np.arange(78, dtype=np.float32).reshape(3, 2, 13),
        "dof_state": ctx._dof_state.array.copy(),
        "contact_force": np.ones((3, 2, 3)),
        "ctrl": np.ones((3, 1)),
    }
    return ctx


def test_velocity_kicks_accumulate_without_resetting_other_state_or_dofs():
    ctx = _context()
    before = {name: value.copy() for name, value in ctx.slots.items()}
    native_before = ctx._root_state.array.copy()
    for _ in range(2):
        ctx.velocity_delta({"env_ids": [2, 0], "delta": [[0.2, 0.3, 0.4], [-1, 2, 3]]})
    expected = native_before.copy()
    expected[[2, 0], 7:10] += [[0.4, 0.6, 0.8], [-2, 4, 6]]
    np.testing.assert_allclose(ctx._root_state.array, expected, atol=1e-5)
    np.testing.assert_array_equal(ctx.slots["root_state"][1], before["root_state"][1])
    expected_body = before["body_state"].copy()
    expected_body[[2, 0], :, 7:10] += np.array([[0.4, 0.6, 0.8], [-2, 4, 6]])[:, None, :]
    np.testing.assert_allclose(ctx.slots["body_state"], expected_body, atol=1e-5)
    for name in ("dof_state", "contact_force", "ctrl"):
        np.testing.assert_array_equal(ctx.slots[name], before[name])
    ctx.refresh_state_slots()  # Pending kicks must not read stale native tensors.
    ctx._flush_reset_writes()
    ctx._flush_reset_writes()
    assert ctx.gym.set_actor_root_state_tensor_indexed.call_count == 1
    assert ctx.gym.set_dof_state_tensor_indexed.call_count == 0
    np.testing.assert_array_equal(
        ctx.gym.set_actor_root_state_tensor_indexed.call_args.args[2], [0, 2]
    )


def test_kick_and_pending_reset_share_one_root_write_but_only_reset_dofs():
    ctx = _context()
    ctx._pending_reset_rows[1] = True
    ctx.velocity_delta({"env_ids": [2], "delta": [[1, 2, 3]]})
    ctx._flush_reset_writes()
    np.testing.assert_array_equal(
        ctx.gym.set_actor_root_state_tensor_indexed.call_args.args[2], [1, 2]
    )
    np.testing.assert_array_equal(ctx.gym.set_dof_state_tensor_indexed.call_args.args[2], [1])


def test_distinct_environment_com_offsets_preserve_link_origin_velocity():
    ctx = _context()
    ctx._body_com = np.zeros((3, 2, 3))
    ctx._body_com[:, :, 0] = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    bodies = np.zeros((3, 2, 13), dtype=np.float32)
    bodies[:, :, 6] = 1  # Native xyzw identity.
    bodies[:, :, 12] = 2  # World angular velocity about z.
    bodies[:, :, 8] = 2 * ctx._body_com[:, :, 0]
    ctx._body_state = _Tensor(bodies)
    ctx._root_state = _Tensor(bodies[:, 0].copy())
    ctx._contact_force = _Tensor(np.zeros((3, 2, 3)))
    ctx._refresh_tensors = lambda: None
    ctx.refresh_state_slots()
    np.testing.assert_allclose(ctx.slots["root_state"][:, 7:10], 0, atol=1e-7)
    np.testing.assert_allclose(ctx.slots["body_state"][:, :, 7:10], 0, atol=1e-7)


def test_tensor_pipeline_override_keeps_default_and_accepts_gpu_physx_cpu_tensors(monkeypatch):
    monkeypatch.setattr(MjcfSubprocessBackend, "__init__", lambda *args, **kwargs: None)
    default = IsaacGymBackend(None, 2, 0.005)
    opt_in = IsaacGymBackend(None, 2, 0.005, isaacgym_use_gpu_pipeline=False)
    assert default._worker_init_payload() == {}
    assert opt_in._worker_init_payload() == {"use_gpu_pipeline": False}
    assert dr.resolve_gpu_pipeline(0, None)
    assert not dr.resolve_gpu_pipeline(-1, None)
    assert not dr.resolve_gpu_pipeline(0, False)
    with pytest.raises(ValueError, match="requires a GPU"):
        dr.resolve_gpu_pipeline(-1, True)
    with pytest.raises(TypeError, match="bool or None"):
        IsaacGymBackend(None, 2, 0.005, isaacgym_use_gpu_pipeline=0)


def test_cpu_physx_is_explicit_and_enforces_cpu_tensor_pipeline(monkeypatch):
    monkeypatch.setattr(MjcfSubprocessBackend, "__init__", lambda *args, **kwargs: None)
    fallback = IsaacGymBackend(None, 2, 0.005, isaacgym_use_gpu_physx=False)
    assert fallback._worker_init_payload() == {"use_gpu_physx": False}
    both = IsaacGymBackend(
        None, 2, 0.005, isaacgym_use_gpu_physx=False, isaacgym_use_gpu_pipeline=False
    )
    assert both._worker_init_payload() == {"use_gpu_physx": False, "use_gpu_pipeline": False}
    assert dr.resolve_gpu_physx(0, None)
    assert not dr.resolve_gpu_physx(-1, None)
    assert not dr.resolve_gpu_physx(0, False)
    assert not dr.resolve_gpu_pipeline(0, None, use_gpu_physx=False)
    assert not dr.resolve_gpu_pipeline(0, False, use_gpu_physx=False)
    with pytest.raises(ValueError, match="requires a GPU"):
        dr.resolve_gpu_physx(-1, True)
    with pytest.raises(ValueError, match="requires the CPU tensor pipeline"):
        dr.resolve_gpu_pipeline(0, True, use_gpu_physx=False)
    with pytest.raises(ValueError, match="requires the CPU tensor pipeline"):
        IsaacGymBackend(
            None, 2, 0.005, isaacgym_use_gpu_physx=False, isaacgym_use_gpu_pipeline=True
        )
    with pytest.raises(TypeError, match="bool or None"):
        IsaacGymBackend(None, 2, 0.005, isaacgym_use_gpu_physx=0)
    with pytest.raises(TypeError, match="bool or None"):
        dr.resolve_gpu_physx(0, 0)


def test_dr_worker_module_loads_standalone_and_keeps_python38_syntax():
    ast.parse(Path(dr.__file__).read_text(), feature_version=(3, 8))
    assert worker._load_module(dr.__file__, "standalone_gym_dr").ActorRandomization


def test_factory_forwards_pipeline_opt_in_without_constructing_engine(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr("unisim.backend.isaacgym.backend.IsaacGymBackend", constructor)
    scene = SimpleNamespace()
    create_backend("isaacgym", scene, isaacgym_use_gpu_pipeline=False, isaacgym_use_gpu_physx=False)
    assert constructor.call_args.kwargs["isaacgym_use_gpu_pipeline"] is False
    assert constructor.call_args.kwargs["isaacgym_use_gpu_physx"] is False
