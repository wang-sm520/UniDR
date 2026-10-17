"""Audited source settings and public native link-state capture for dance playback."""

from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from typing import Any

import numpy as np

from unilab.utils.rotation import np_quat_apply_inverse
from unilab.visualization.unidr_holdout import SOURCE_ORDER, HoldoutPlan


def source_override(plan: HoldoutPlan, backend: str) -> dict:
    """Preserve each source's actual training physics after the full preflight."""
    if backend not in SOURCE_ORDER:
        raise ValueError("Expected one of the four recorded training sources")
    manifest = json.loads((plan.checkpoint.parent / "sources_manifest.json").read_text())
    behavior = {key: manifest[key] for key in ("sources", "algorithm", "assets")}
    digest = sha256(json.dumps(behavior, sort_keys=True, default=str).encode()).hexdigest()
    if digest != manifest["digest"] or digest != plan.metadata["manifest_digest"]:
        raise ValueError("Source manifest changed after preflight")
    sources = [s for s in manifest["sources"] if s["source"] == backend]
    if len(sources) != 1:
        raise ValueError("Expected exactly one matching source in the manifest")
    return deepcopy(sources[0]["env"])


class NativeMotionReader:
    """Same public link-state mapping as study_native, without flip-only scoring."""

    def __init__(self, robot: Any, joint_names: list[str]):
        self.robot = robot
        self.joint_names = tuple(robot.joint_names)
        self.body_names = tuple(robot.body_names)
        if (
            len(joint_names) != 29
            or len(set(joint_names)) != 29
            or len(self.joint_names) != 29
            or set(self.joint_names) != set(joint_names)
            or not self.body_names
            or len(set(self.body_names)) != len(self.body_names)
        ):
            raise ValueError("Native G1 names must uniquely cover the declared joints and bodies")
        self.order = np.array([self.joint_names.index(name) for name in joint_names])
        self.samples: list[dict[str, np.ndarray]] = []

    def read(self, seconds: float) -> np.ndarray:
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Native sample time must be finite and nonnegative")
        data = self.robot.data

        def field(name: str, shape: tuple[int, ...]) -> np.ndarray:
            value = np.asarray(getattr(data, name), dtype=np.float64)
            if value.shape != (1, *shape) or not np.isfinite(value).all():
                raise ValueError(f"Invalid native {name}")
            return value[0].copy()

        position = field("root_link_pos_w", (3,))
        quaternion = field("root_link_quat_w", (4,))
        linear = field("root_link_lin_vel_w", (3,))
        angular = field("root_link_ang_vel_w", (3,))
        joint_pos, joint_vel = field("joint_pos", (29,)), field("joint_vel", (29,))
        count = len(self.body_names)
        sample = dict(joint_pos=joint_pos, joint_vel=joint_vel)
        for name, width in (
            ("body_link_pos_w", 3),
            ("body_link_quat_w", 4),
            ("body_link_lin_vel_w", 3),
            ("body_link_ang_vel_w", 3),
        ):
            sample[name] = field(name, (count, width))
        if not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-5) or not np.allclose(
            np.linalg.norm(sample["body_link_quat_w"], axis=1), 1, atol=1e-5
        ):
            raise ValueError("Native link quaternions must be unit wxyz")
        self.samples.append(sample)
        return np.concatenate(
            (
                [seconds],
                position,
                quaternion,
                joint_pos[self.order],
                linear,
                np_quat_apply_inverse(quaternion, angular),
                joint_vel[self.order],
            )
        )[None]
