"""Native PhysX DR with strict, whole-body collision-material groups.

IsaacSim does not expose a source-geom-to-PhysX-shape map. We support only
requests assigning the same sliding coefficient to every collision geom of a
body, and verify that every native shape in that body has the same material.
Static and dynamic friction both receive that coefficient. Restitution stays
unchanged; torsional/rolling friction has no equivalent and cannot be changed.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _numpy_view(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def array(value: Any) -> np.ndarray:
    return _numpy_view(value).copy()


class NativeDR:
    def __init__(self, ctx: Any, geoms: list[dict], shape_counts: list[int]):
        self.ctx = ctx
        self.view = ctx.robot.root_physx_view
        self.order = ctx.native_body_for_contract
        self.joint_order = ctx.native_joint_for_contract
        self.geoms = geoms
        self.groups: list[tuple[np.ndarray, slice]] = []
        self.friction_reason = ""
        offset = 0
        for native_body, count in enumerate(shape_counts):
            name = ctx.native_body_names[native_body]
            logical = np.array([i for i, g in enumerate(geoms) if g["body"] == name], dtype=int)
            if (count > 0) != (len(logical) > 0):
                self.friction_reason = f"source/native collision body coverage differs: {name}"
            if count:
                self.groups.append((logical, slice(offset, offset + count)))
            offset += count
        if offset != self.view.max_shapes:
            self.friction_reason = "native collision shape counts differ from articulation layout"
        # Cache cold-path native tables once so partial-reset DR avoids full-batch
        # pre-reads and skips untouched tables while retaining fail-closed checks.
        self._shadow_mass = array(self.view.get_masses())
        self._shadow_com = array(self.view.get_coms())
        self._shadow_inertia = array(self.view.get_inertias())
        self._shadow_material = array(self.view.get_material_properties())
        self._shadow_kp_t = self.view.get_dof_stiffnesses().detach().clone()
        self._shadow_kd_t = self.view.get_dof_dampings().detach().clone()
        self._shadow_body_com: np.ndarray | None = None
        friction_defaults: np.ndarray | None = None
        if not self.friction_reason:
            try:
                friction_defaults = self._read_friction(self._shadow_material)
            except RuntimeError as exc:
                self.friction_reason = str(exc)
        self.defaults = {
            "body_mass": self._shadow_mass[:, self.order].copy(),
            "body_ipos": self._shadow_com[:, self.order, :3].copy(),
            "kp": array(self._shadow_kp_t)[:, self.joint_order],
            "kd": array(self._shadow_kd_t)[:, self.joint_order],
        }
        if friction_defaults is not None:
            self.defaults["geom_friction"] = friction_defaults

    def tensor(self, values: np.ndarray) -> Any:
        return self.ctx.torch.as_tensor(np.ascontiguousarray(values), device="cpu")

    def indices(self, rows: np.ndarray) -> Any:
        return self.ctx.torch.as_tensor(rows, dtype=self.ctx.torch.int32, device="cpu")

    def all_com_pos_b(self) -> np.ndarray:
        """Cached native link COM translations, shape ``(num_envs, num_bodies, 3)``."""
        return self._shadow_com[:, :, :3]

    def root_com_pos_b(self, rows: np.ndarray) -> np.ndarray:
        """Cached native root link COM translations for ``rows``."""
        return self._shadow_com[rows, 0, :3]

    def com_pos_b_rows(self, rows: np.ndarray) -> np.ndarray:
        """Cached native link COM translations for ``rows``."""
        return self._shadow_com[rows, :, :3]

    def _read_friction(self, materials: np.ndarray | None = None) -> np.ndarray:
        if materials is None:
            materials = _numpy_view(self.view.get_material_properties())
        friction = np.zeros((self.ctx.num_envs, len(self.geoms), 3), dtype=np.float32)
        for logical, shapes in self.groups:
            group = materials[:, shapes, :2]
            if not np.allclose(group, group[:, :1, :1], rtol=0, atol=1e-7):
                raise RuntimeError(
                    "friction DR requires identical static/dynamic friction "
                    "on every native collision shape of each body"
                )
            friction[:, logical, 0] = group[:, :1, 0]
        return friction

    def read(self) -> dict[str, np.ndarray]:
        result = {
            "body_mass": array(self.view.get_masses())[:, self.order],
            "body_ipos": array(self.view.get_coms())[:, self.order, :3],
            "kp": array(self.view.get_dof_stiffnesses())[:, self.joint_order],
            "kd": array(self.view.get_dof_dampings())[:, self.joint_order],
        }
        if not self.friction_reason:
            result["geom_friction"] = self._read_friction()
        return result

    def metadata(self) -> dict:
        return {
            "defaults": self.defaults,
            "supported_reset_terms": list(self.defaults),
            "supports_velocity_delta": True,
            "geom_names": [g["name"] for g in self.geoms],
            "geom_body_ids": [self.ctx.contract_body_names.index(g["body"]) for g in self.geoms],
            "geom_contact_masks": [
                [g[key] for g in self.geoms] for key in ("contype", "conaffinity")
            ],
            "friction_scope": "all collision geoms of each body must share one sliding coefficient",
            "unsupported_reasons": {"geom_friction": self.friction_reason},
        }

    def apply(self, rows: np.ndarray, payload: dict) -> None:
        if not payload:
            return
        parsed: dict[str, np.ndarray] = {}
        for term, raw_values in payload.items():
            if term not in self.defaults:
                raise NotImplementedError(f"IsaacSim does not support reset {term}")
            values = np.asarray(raw_values, dtype=np.float32)
            expected_shape = (len(rows), *self.defaults[term].shape[1:])
            if values.shape != expected_shape or not np.isfinite(values).all():
                raise ValueError(f"invalid {term} table")
            if term != "body_ipos" and np.any(values < 0):
                raise ValueError(f"negative {term}")
            if term == "geom_friction":
                if np.any(values[..., 1:] != 0):
                    raise NotImplementedError("PhysX torsional/rolling friction is unsupported")
                for logical, _ in self.groups:
                    if not np.all(values[:, logical, 0] == values[:, logical[:1], 0]):
                        raise NotImplementedError(
                            "IsaacSim friction requires all collision geoms of a body to share mu"
                        )
            parsed[term] = values

        ids: Any = None
        gpu_ids: Any = None
        written_mass: np.ndarray | None = None
        written_com: np.ndarray | None = None
        written_body_com: np.ndarray | None = None
        written_material: np.ndarray | None = None
        written_kp: Any = None
        written_kd: Any = None
        need_inertia_quat_check = False

        for term, values in parsed.items():
            if term == "body_mass":
                if ids is None:
                    ids = self.indices(rows)
                expected_mass = self._shadow_mass.copy()
                expected_mass[rows[:, None], self.order] = values
                self.view.set_masses(self.tensor(expected_mass), ids)
                written_mass = expected_mass
                need_inertia_quat_check = True
            elif term == "body_ipos":
                # The articulation setter rewrites every link's principal-axis
                # quaternion and PhysX normalizes even unchanged quaternions.
                # Use the public rigid-body view to avoid touching other links'
                # inertia frames when only a subset of COM translations changes.
                body_view = self.ctx.dr_body_view
                if self._shadow_body_com is None:
                    self._shadow_body_com = array(body_view.get_coms())
                body_ids = self.ctx.dr_body_indices[rows[:, None], self.order]
                changed = np.any(self._shadow_body_com[body_ids, :3] != values, axis=-1)
                if np.any(changed):
                    expected_body_com = self._shadow_body_com.copy()
                    expected_body_com[body_ids, :3] = values
                    body_view.set_coms(
                        self.tensor(expected_body_com), self.indices(body_ids[changed])
                    )
                    expected_com = self._shadow_com.copy()
                    expected_com[rows[:, None], self.order, :3] = values
                    written_com = expected_com
                    written_body_com = expected_body_com
                    need_inertia_quat_check = True
            elif term == "kp":
                native = np.empty((len(rows), len(self.joint_order)), dtype=np.float32)
                native[:, self.joint_order] = values
                if gpu_ids is None:
                    gpu_ids = self.ctx.torch.as_tensor(
                        rows, dtype=self.ctx.torch.long, device=self.ctx.device
                    )
                tensor_kp = self.ctx.torch.as_tensor(
                    native, dtype=self.ctx.torch.float32, device=self.ctx.device
                )
                self.ctx.robot.write_joint_stiffness_to_sim(tensor_kp, env_ids=gpu_ids)
                written_kp = (gpu_ids, tensor_kp)
            elif term == "kd":
                native = np.empty((len(rows), len(self.joint_order)), dtype=np.float32)
                native[:, self.joint_order] = values
                if gpu_ids is None:
                    gpu_ids = self.ctx.torch.as_tensor(
                        rows, dtype=self.ctx.torch.long, device=self.ctx.device
                    )
                tensor_kd = self.ctx.torch.as_tensor(
                    native, dtype=self.ctx.torch.float32, device=self.ctx.device
                )
                self.ctx.robot.write_joint_damping_to_sim(tensor_kd, env_ids=gpu_ids)
                written_kd = (gpu_ids, tensor_kd)
            else:
                if ids is None:
                    ids = self.indices(rows)
                expected_material = self._shadow_material.copy()
                for logical, shapes in self.groups:
                    expected_material[rows, shapes, :2] = values[:, logical[:1], :1]
                self.view.set_material_properties(self.tensor(expected_material), ids)
                written_material = expected_material

        # Fail-closed readback & isolation checks for written native tables only.
        after_mass: np.ndarray | None = None
        if written_mass is not None:
            after_mass = _numpy_view(self.view.get_masses())
            if not np.allclose(after_mass, written_mass, rtol=1e-6, atol=1e-6):
                raise RuntimeError("native PhysX body_mass write/readback or isolation failure")

        after_com: np.ndarray | None = None
        if written_com is not None or need_inertia_quat_check:
            after_com = _numpy_view(self.view.get_coms())
            if written_com is not None and not np.allclose(
                after_com[:, self.order, :3],
                written_com[:, self.order, :3],
                rtol=1e-6,
                atol=1e-6,
            ):
                raise RuntimeError("native PhysX body_ipos write/readback or isolation failure")
            if need_inertia_quat_check:
                after_inertia = _numpy_view(self.view.get_inertias())
                if not np.array_equal(after_inertia, self._shadow_inertia):
                    diff = np.abs(after_inertia - self._shadow_inertia)
                    row, body, _ = np.unravel_index(np.argmax(diff), diff.shape)
                    raise RuntimeError(
                        "native PhysX DR changed inertia unexpectedly: "
                        f"max_abs={diff.max()}, env={row}, "
                        f"body={self.ctx.native_body_names[body]}, "
                        f"before={self._shadow_inertia[row, body].tolist()}, "
                        f"after={after_inertia[row, body].tolist()}, "
                        f"quat_before={self._shadow_com[row, body, 3:].tolist()}, "
                        f"quat_after={after_com[row, body, 3:].tolist()}"
                    )
                if not np.array_equal(after_com[..., 3:], self._shadow_com[..., 3:]):
                    raise RuntimeError("native PhysX DR changed inertial orientation unexpectedly")

        after_kp_t: Any = None
        if written_kp is not None:
            w_ids, w_val = written_kp
            after_kp_t = self.view.get_dof_stiffnesses().detach()
            target_dev = after_kp_t.device
            expected_kp_t = self._shadow_kp_t.to(target_dev)
            if expected_kp_t is self._shadow_kp_t:
                expected_kp_t = expected_kp_t.clone()
            expected_kp_t[w_ids.to(target_dev)] = w_val.to(target_dev)
            if not bool(self.ctx.torch.allclose(after_kp_t, expected_kp_t, rtol=1e-6, atol=1e-6)):
                raise RuntimeError("native PhysX kp write/readback or isolation failure")

        after_kd_t: Any = None
        if written_kd is not None:
            w_ids, w_val = written_kd
            after_kd_t = self.view.get_dof_dampings().detach()
            target_dev = after_kd_t.device
            expected_kd_t = self._shadow_kd_t.to(target_dev)
            if expected_kd_t is self._shadow_kd_t:
                expected_kd_t = expected_kd_t.clone()
            expected_kd_t[w_ids.to(target_dev)] = w_val.to(target_dev)
            if not bool(self.ctx.torch.allclose(after_kd_t, expected_kd_t, rtol=1e-6, atol=1e-6)):
                raise RuntimeError("native PhysX kd write/readback or isolation failure")

        after_material: np.ndarray | None = None
        if written_material is not None:
            after_material = _numpy_view(self.view.get_material_properties())
            if not np.allclose(after_material, written_material, rtol=1e-6, atol=1e-6):
                raise RuntimeError("native PhysX material write/readback or isolation failure")

        # Commit shadow mirrors only after every fail-closed verification passes.
        if after_mass is not None:
            self._shadow_mass = after_mass.copy()
        if written_com is not None and after_com is not None:
            self._shadow_com = after_com.copy()
            self._shadow_body_com = written_body_com
        if after_kp_t is not None:
            self._shadow_kp_t = after_kp_t.clone()
        if after_kd_t is not None:
            self._shadow_kd_t = after_kd_t.clone()
        if after_material is not None:
            self._shadow_material = after_material.copy()
