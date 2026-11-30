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


def array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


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
        if not self.friction_reason:
            try:
                self._read_friction()
            except RuntimeError as exc:
                self.friction_reason = str(exc)
        self.defaults = self.read()

    def tensor(self, values: np.ndarray) -> Any:
        return self.ctx.torch.as_tensor(np.ascontiguousarray(values), device="cpu")

    def indices(self, rows: np.ndarray) -> Any:
        return self.ctx.torch.as_tensor(rows, dtype=self.ctx.torch.int32, device="cpu")

    def _read_friction(self) -> np.ndarray:
        materials = array(self.view.get_material_properties())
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
        before = self.read()
        for term, values in payload.items():
            if term not in self.defaults:
                raise NotImplementedError(f"IsaacSim does not support reset {term}")
            values = np.asarray(values, dtype=np.float32)
            if values.shape != before[term][rows].shape or not np.isfinite(values).all():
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
        ids = self.indices(rows)
        inertia = array(self.view.get_inertias())
        com_before = array(self.view.get_coms())
        material_expected = array(self.view.get_material_properties())
        for term, values in payload.items():
            values = np.asarray(values, dtype=np.float32)
            if term == "body_mass":
                native = array(self.view.get_masses())
                native[rows[:, None], self.order] = values
                self.view.set_masses(self.tensor(native), ids)
            elif term == "body_ipos":
                # The articulation setter rewrites every link's principal-axis
                # quaternion and PhysX normalizes even unchanged quaternions.
                # Use the public rigid-body view to avoid touching other links'
                # inertia frames when only a subset of COM translations changes.
                body_view = self.ctx.dr_body_view
                body_ids = self.ctx.dr_body_indices[rows[:, None], self.order]
                native = array(body_view.get_coms())
                changed = np.any(native[body_ids, :3] != values, axis=-1)
                native[body_ids, :3] = values
                if np.any(changed):
                    body_view.set_coms(self.tensor(native), self.indices(body_ids[changed]))
            elif term == "kp":
                native = np.empty((len(rows), len(self.joint_order)), dtype=np.float32)
                native[:, self.joint_order] = values
                gpu_ids = self.ctx.torch.as_tensor(
                    rows, dtype=self.ctx.torch.long, device=self.ctx.device
                )
                tensor_kp = self.ctx.torch.as_tensor(
                    native, dtype=self.ctx.torch.float32, device=self.ctx.device
                )
                self.ctx.robot.write_joint_stiffness_to_sim(tensor_kp, env_ids=gpu_ids)
            elif term == "kd":
                native = np.empty((len(rows), len(self.joint_order)), dtype=np.float32)
                native[:, self.joint_order] = values
                gpu_ids = self.ctx.torch.as_tensor(
                    rows, dtype=self.ctx.torch.long, device=self.ctx.device
                )
                tensor_kd = self.ctx.torch.as_tensor(
                    native, dtype=self.ctx.torch.float32, device=self.ctx.device
                )
                self.ctx.robot.write_joint_damping_to_sim(tensor_kd, env_ids=gpu_ids)
            else:
                for logical, shapes in self.groups:
                    material_expected[rows, shapes, :2] = values[:, logical[:1], :1]
                self.view.set_material_properties(self.tensor(material_expected), ids)
        after = self.read()
        for term, old in before.items():
            expected = old.copy()
            if term in payload:
                expected[rows] = payload[term]
            if not np.allclose(after[term], expected, rtol=1e-6, atol=1e-6):
                raise RuntimeError(f"native PhysX {term} write/readback or isolation failure")
        inertia_after = array(self.view.get_inertias())
        if not np.array_equal(inertia_after, inertia):
            diff = np.abs(inertia_after - inertia)
            row, body, _ = np.unravel_index(np.argmax(diff), diff.shape)
            com_after = array(self.view.get_coms())
            raise RuntimeError(
                "native PhysX DR changed inertia unexpectedly: "
                f"max_abs={diff.max()}, env={row}, body={self.ctx.native_body_names[body]}, "
                f"before={inertia[row, body].tolist()}, after={inertia_after[row, body].tolist()}, "
                f"quat_before={com_before[row, body, 3:].tolist()}, "
                f"quat_after={com_after[row, body, 3:].tolist()}"
            )
        if not np.array_equal(array(self.view.get_coms())[..., 3:], com_before[..., 3:]):
            raise RuntimeError("native PhysX DR changed inertial orientation unexpectedly")
        if not np.allclose(
            array(self.view.get_material_properties()), material_expected, rtol=1e-6, atol=1e-6
        ):
            raise RuntimeError("native PhysX material write/readback or isolation failure")
