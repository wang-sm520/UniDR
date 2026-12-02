"""Actor-scoped Gym property writes and native readback (Python 3.8 compatible).

Runtime COM changes require CPU PhysX: native GPU PhysX changes articulation
joint geometry even with CPU tensors. The public shape API exposes body ranges,
but no MJCF geom identity, so friction must be uniform over each body's shapes.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def resolve_gpu_physx(device_id: int, requested: Any) -> bool:
    """Retain GPU PhysX by default; permit an explicit CPU physics fallback."""
    if requested is not None and not isinstance(requested, bool):
        raise TypeError("IsaacGym use_gpu_physx must be bool or None")
    enabled = device_id >= 0 if requested is None else requested
    if enabled and device_id < 0:
        raise ValueError("IsaacGym GPU PhysX requires a GPU device")
    return enabled


def resolve_gpu_pipeline(device_id: int, requested: Any, *, use_gpu_physx: Any = None) -> bool:
    """Choose the tensor pipeline independently of the PhysX compute device."""
    if requested is not None and not isinstance(requested, bool):
        raise TypeError("IsaacGym use_gpu_pipeline must be bool or None")
    physics_gpu = device_id >= 0 if use_gpu_physx is None else use_gpu_physx
    enabled = physics_gpu if requested is None else requested
    if enabled and device_id < 0:
        raise ValueError("IsaacGym GPU pipeline requires a GPU device")
    if enabled and not physics_gpu:
        raise ValueError("IsaacGym CPU PhysX requires the CPU tensor pipeline")
    return enabled


class ActorRandomization:
    """Keep nominal tables separate from fresh actor property readbacks."""

    def __init__(
        self,
        gym: Any,
        env_handles: List[Any],
        actor_handles: List[Any],
        body_names: List[str],
        dr_geoms: List[Dict[str, Any]],
        use_gpu_pipeline: bool,
        use_gpu_physx: bool,
        *,
        pd_stiffness: Any = None,
        pd_damping: Any = None,
        torch_mod: Any = None,
    ) -> None:
        self.gym = gym
        self.env_handles = env_handles
        self.actor_handles = actor_handles
        self.body_names = body_names
        self.num_envs = len(env_handles)
        self.num_bodies = len(body_names)
        self._pd_stiffness = pd_stiffness
        self._pd_damping = pd_damping
        self._torch = torch_mod
        self.num_dof = int(pd_stiffness.shape[1]) if pd_stiffness is not None else 0
        self._shape_write_count = 0
        self.supported = set()
        if pd_stiffness is not None and pd_damping is not None and torch_mod is not None:
            self.supported.update({"kp", "kd"})
        self.rejections = {
            "geom_friction": (
                "IsaacGym exposes body-to-shape ranges without MJCF geom identities; "
                "per-geom friction requires a verified importer mapping"
            )
        }
        if use_gpu_pipeline:
            self.rejections["body_mass"] = (
                "IsaacGym Preview 4 runtime body_mass updates corrupt articulation dynamics "
                "with the GPU tensor pipeline; set isaacgym_use_gpu_pipeline=False "
                "(GPU PhysX with CPU tensors remains supported)"
            )
            self.rejections["body_ipos"] = (
                "IsaacGym Preview 4 does not support changing center-of-mass with the GPU pipeline"
            )
        elif use_gpu_physx:
            self.supported.add("body_mass")
            self.rejections["body_ipos"] = (
                "IsaacGym Preview 4 runtime COM updates require CPU PhysX; "
                "GPU PhysX changes articulation joint geometry even with CPU tensors"
            )
        else:
            self.supported.update({"body_mass", "body_ipos"})
        self.dr_geoms = dr_geoms
        body_ids = {name: index for index, name in enumerate(body_names)}
        self._geom_body_ids = np.asarray([body_ids[geom["body"]] for geom in dr_geoms])
        self._body_geom_ids = {
            int(body): np.flatnonzero(self._geom_body_ids == body)
            for body in np.unique(self._geom_body_ids)
        }
        self._shape_ranges = None
        self._shape_count = 0
        try:
            self._bind_shapes()
        except NotImplementedError as exc:
            self.rejections["geom_friction"] = str(exc)
        else:
            self.supported.add("geom_friction")
            del self.rejections["geom_friction"]
        self.defaults = self.read()

    def _properties(self, env_id: int) -> List[Any]:
        properties = self.gym.get_actor_rigid_body_properties(
            self.env_handles[env_id], self.actor_handles[env_id]
        )
        if len(properties) != self.num_bodies:
            raise RuntimeError("IsaacGym native body property count changed")
        return properties

    @staticmethod
    def _table(properties: List[Any]) -> Dict[str, np.ndarray]:
        result = {
            "body_mass": np.asarray([value.mass for value in properties], dtype=np.float64),
            "body_ipos": np.asarray(
                [[value.com.x, value.com.y, value.com.z] for value in properties],
                dtype=np.float64,
            ),
        }
        if any(not np.isfinite(value).all() for value in result.values()):
            raise RuntimeError("IsaacGym returned non-finite native body properties")
        return result

    def read(self) -> Dict[str, np.ndarray]:
        """Read every actor from Gym; never return the defaults or write cache."""
        rows = [self._table(self._properties(index)) for index in range(self.num_envs)]
        if "geom_friction" in self.supported:
            for index, row in enumerate(rows):
                row["geom_friction"] = self._friction_table(self._shapes(index))
        result = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
        if "kp" in self.supported and self._pd_stiffness is not None:
            result["kp"] = self._pd_stiffness.detach().cpu().numpy().astype(np.float64)
            result["kd"] = self._pd_damping.detach().cpu().numpy().astype(np.float64)
        return result

    def _shapes(self, env_id: int) -> List[Any]:
        return self.gym.get_actor_rigid_shape_properties(
            self.env_handles[env_id], self.actor_handles[env_id]
        )

    @staticmethod
    def _shape_table(properties: List[Any]) -> np.ndarray:
        # Gym's field order differs from the public [slide, torsion, rolling].
        table = np.asarray(
            [
                [value.friction, value.torsion_friction, value.rolling_friction]
                for value in properties
            ],
            dtype=np.float64,
        ).reshape(-1, 3)
        if not np.isfinite(table).all() or np.any(table < 0):
            raise RuntimeError("IsaacGym returned invalid native shape friction")
        return table

    def _bind_shapes(self) -> None:
        methods = (
            "get_actor_rigid_body_shape_indices",
            "get_actor_rigid_shape_properties",
            "set_actor_rigid_shape_properties",
        )
        if not self.dr_geoms or not all(
            callable(getattr(self.gym, name, None)) for name in methods
        ):
            raise NotImplementedError(self.rejections["geom_friction"])
        for env_id in range(self.num_envs):
            ranges = self.gym.get_actor_rigid_body_shape_indices(
                self.env_handles[env_id], self.actor_handles[env_id]
            )
            indices = [(int(value.start), int(value.count)) for value in ranges]
            shapes = self._shapes(env_id)
            if len(indices) != self.num_bodies:
                raise NotImplementedError("IsaacGym native body-to-shape range count differs")
            covered = []
            for body, (start, count) in enumerate(indices):
                if start < 0 or count < 0 or start + count > len(shapes):
                    raise NotImplementedError("IsaacGym native shape range is invalid")
                covered.extend(range(start, start + count))
                if body in self._body_geom_ids and count == 0:
                    raise NotImplementedError("IsaacGym contact body has no native shapes")
            if sorted(covered) != list(range(len(shapes))):
                raise NotImplementedError("IsaacGym body ranges do not partition native shapes")
            if self._shape_ranges is None:
                self._shape_ranges, self._shape_count = indices, len(shapes)
            elif indices != self._shape_ranges or len(shapes) != self._shape_count:
                raise NotImplementedError("IsaacGym actor shape layouts differ across environments")
            self._friction_table(shapes)

    def _friction_table(self, properties: List[Any]) -> np.ndarray:
        if len(properties) != self._shape_count or self._shape_ranges is None:
            raise RuntimeError("IsaacGym native shape layout changed")
        native = self._shape_table(properties)
        result = np.empty((len(self.dr_geoms), 3), dtype=np.float64)
        for body, geom_ids in self._body_geom_ids.items():
            start, count = self._shape_ranges[body]
            group = native[start : start + count]
            if not np.all(group == group[0]):
                raise NotImplementedError(
                    "IsaacGym native friction is nonuniform within body %r; "
                    "individual MJCF geom-to-shape mapping is unavailable" % self.body_names[body]
                )
            result[geom_ids] = group[0]
        return result

    def _prepare_friction(self, env_id: int, desired: np.ndarray) -> tuple:
        shapes = self._shapes(env_id)
        current = self._friction_table(shapes)
        if not np.array_equal(desired[:, 1:], current[:, 1:]):
            raise NotImplementedError(
                "IsaacGym friction DR preserves native torsion/rolling values"
            )
        expected = self._shape_table(shapes)
        for body, geom_ids in self._body_geom_ids.items():
            group = desired[geom_ids]
            if not np.all(group == group[0]):
                raise NotImplementedError(
                    "IsaacGym requires one friction value for all contact geoms of body %r"
                    % self.body_names[body]
                )
            start, count = self._shape_ranges[body]
            expected[start : start + count, 0] = group[0, 0]
            for shape in shapes[start : start + count]:
                shape.friction = float(group[0, 0])
        return shapes, expected

    def metadata(self) -> Dict[str, Any]:
        body_ids = {name: index for index, name in enumerate(self.body_names)}
        return {
            "defaults": {name: value.copy() for name, value in self.defaults.items()},
            "geom_names": [geom["name"] for geom in self.dr_geoms],
            "geom_body_ids": [body_ids[geom["body"]] for geom in self.dr_geoms],
            "geom_contact_masks": [
                [int(geom["contype"]) for geom in self.dr_geoms],
                [int(geom["conaffinity"]) for geom in self.dr_geoms],
            ],
            "supported_reset_terms": sorted(self.supported),
            "supports_velocity_delta": True,
            "unsupported_reasons": dict(self.rejections),
            "friction_mapping": "uniform-per-body-all-native-shapes",
        }

    def apply(self, env_ids: np.ndarray, randomization: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Apply absolute selected-row properties without recomputing inertia."""
        unsupported = set(randomization) - self.supported
        if unsupported:
            reasons = [self.rejections.get(name, name) for name in sorted(unsupported)]
            raise NotImplementedError("; ".join(reasons))
        ids = np.asarray(env_ids)
        if (
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0)
            or np.any(ids >= self.num_envs)
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("IsaacGym randomization requires distinct valid environment IDs")
        values = {}
        for name, value in randomization.items():
            array = np.asarray(value, dtype=np.float64)
            if name == "geom_friction":
                shape = (len(ids), len(self.dr_geoms), 3)
            elif name in ("kp", "kd"):
                shape = (len(ids), self.num_dof)
            elif name == "body_mass":
                shape = (len(ids), self.num_bodies)
            else:
                shape = (len(ids), self.num_bodies, 3)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError("IsaacGym %s must be finite with shape %s" % (name, shape))
            if name != "body_ipos" and np.any(array < 0):
                raise ValueError("IsaacGym %s must be non-negative" % name)
            values[name] = array
        if not values:
            return {}
        if not len(ids):
            return {name: value[:0].copy() for name, value in self.defaults.items()}
        if "kp" in values or "kd" in values:
            ids_t = self._torch.as_tensor(
                ids, dtype=self._torch.long, device=self._pd_stiffness.device
            )
            if "kp" in values:
                self._pd_stiffness[ids_t] = self._torch.as_tensor(
                    values["kp"], dtype=self._pd_stiffness.dtype, device=self._pd_stiffness.device
                )
            if "kd" in values:
                self._pd_damping[ids_t] = self._torch.as_tensor(
                    values["kd"], dtype=self._pd_damping.dtype, device=self._pd_damping.device
                )
        shape_updates = (
            [
                self._prepare_friction(int(env_id), values["geom_friction"][row])
                for row, env_id in enumerate(ids)
            ]
            if "geom_friction" in values
            else None
        )
        kp_readback = (
            self._pd_stiffness.detach().cpu().numpy().astype(np.float64)
            if "kp" in self.supported and self._pd_stiffness is not None
            else None
        )
        kd_readback = (
            self._pd_damping.detach().cpu().numpy().astype(np.float64)
            if "kd" in self.supported and self._pd_damping is not None
            else None
        )
        readbacks = []
        for row, env_id in enumerate(ids):
            if "body_mass" in values or "body_ipos" in values:
                properties = self._properties(int(env_id))
                for body_id, body in enumerate(properties):
                    if "body_mass" in values:
                        body.mass = float(values["body_mass"][row, body_id])
                    if "body_ipos" in values:
                        offset = values["body_ipos"][row, body_id]
                        body.com.x, body.com.y, body.com.z = map(float, offset)
                accepted = self.gym.set_actor_rigid_body_properties(
                    self.env_handles[int(env_id)],
                    self.actor_handles[int(env_id)],
                    properties,
                    False,
                )
                if not accepted:
                    raise RuntimeError("IsaacGym rejected actor body property update")
            actual = self._table(self._properties(int(env_id)))
            if kp_readback is not None and kd_readback is not None:
                actual["kp"] = kp_readback[int(env_id)]
                actual["kd"] = kd_readback[int(env_id)]
            if shape_updates is not None:
                shapes, expected = shape_updates[row]
                accepted = self.gym.set_actor_rigid_shape_properties(
                    self.env_handles[int(env_id)], self.actor_handles[int(env_id)], shapes
                )
                self._shape_write_count += 1
                if not accepted:
                    raise RuntimeError("IsaacGym rejected actor shape property update")
                native_shapes = self._shapes(int(env_id))
                native_table = self._shape_table(native_shapes)
                if not np.allclose(native_table, expected, rtol=1e-6, atol=1e-7):
                    mismatch = np.argwhere(
                        ~np.isclose(native_table, expected, rtol=1e-6, atol=1e-7)
                    )
                    shape_id, field = mismatch[0]
                    raise RuntimeError(
                        "IsaacGym native shape friction readback differs from request: "
                        "env=%d, shape=%d, field=%d, expected=%r, actual=%r, "
                        "max_abs=%g, mismatched_shapes=%r, shape_writes=%d"
                        % (
                            env_id,
                            shape_id,
                            field,
                            expected[shape_id].tolist(),
                            native_table[shape_id].tolist(),
                            np.max(np.abs(native_table - expected)),
                            np.unique(mismatch[:, 0]).tolist(),
                            self._shape_write_count,
                        )
                    )
                actual["geom_friction"] = self._friction_table(native_shapes)
            for name, value in values.items():
                if not np.allclose(actual[name], value[row], rtol=1e-5, atol=1e-5):
                    raise RuntimeError("IsaacGym native %s readback differs from request" % name)
            readbacks.append(actual)
        return {name: np.stack([row[name] for row in readbacks]) for name in readbacks[0]}
