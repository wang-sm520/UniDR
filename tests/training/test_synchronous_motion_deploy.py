"""Deployment owners preserve shared DR and reject incompatible source behavior."""

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unilab.base import registry
from unilab.base.backend_factory import env_backend_kwargs
from unilab.base.base import EnvCfg
from unilab.training.synchronous import SOURCE_ORDER, build_sources

ROOT = Path(__file__).parents[2]


@pytest.fixture
def hydra_config():
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        yield


def _config(owner="unidr_single_gpu", *overrides):
    return compose("config", [f"task=g1_motion_tracking_deploy/{owner}", *overrides])


@pytest.mark.parametrize("layout", ["single", "four"])
def test_deploy_sources_preserve_native_dr_and_policy_contract(hydra_config, layout):
    registry.ensure_registries()
    native = _config("mujoco")
    cfg = _config(f"unidr_{layout}_gpu")
    specs, snapshots = build_sources(cfg, ROOT)
    assert tuple(spec.source_id for spec in specs) == SOURCE_ORDER
    assert [spec.num_envs for spec in specs] == [1024] * 4
    assert cfg.algo.max_iterations == 10000
    assert cfg.unidr.get("adaptive") is None
    expected_events = OmegaConf.to_container(native.env.events, resolve=True)
    expected_events["foot_friction"]["params"]["num_buckets"] = 9001
    assert OmegaConf.to_container(cfg.env.events, resolve=True) == expected_events
    assert "num_buckets" not in native.env.events.foot_friction.params
    assert cfg.env.observations == native.env.observations
    assert cfg.env.actions == native.env.actions
    assert cfg.reward == native.reward
    assert cfg.env.sim_dt == 0.005
    geoms = list(cfg.env.scene.entities.robot.geom_names)
    assert geoms == list(native.env.scene.entities.robot.geom_names) + [
        f"{side}_foot_contact_{index}_geom" for side in ("left", "right") for index in range(4)
    ]
    assert set(SOURCE_ORDER) <= set(
        registry.list_registered_envs()["G1MotionTrackingDeploy"]["available_backends"]
    )
    for snapshot in snapshots:
        # Selection must survive source composition; null would silently select
        # a different set once a backend learns to expose all collision shapes.
        assert snapshot["env"]["scene"]["entities"]["robot"]["geom_names"] == geoms
    assert snapshots[1]["env"]["isaacgym_use_gpu_pipeline"] is False
    assert snapshots[1]["env"]["isaacgym_use_gpu_physx"] is False
    for source in cfg.unidr.sources:
        source_cfg = compose("config", [f"task={source.task}"])
        assert source_cfg.env.events == cfg.env.events
        assert source_cfg.env.commands == native.env.commands
        assert source_cfg.env.observations == native.env.observations


@pytest.mark.parametrize(
    "change",
    [
        {"env.events": {}},
        {"env.scene.entities.robot.geom_names": None},
        {"env.events.foot_friction.params.ranges": [0.5, 1.0]},
        {"env.events.foot_friction.params.num_buckets": 64},
    ],
)
def test_deploy_rejects_source_dr_or_geometry_drift(hydra_config, monkeypatch, change):
    cfg = _config()
    original_compose = compose

    def changed_source(*args, **kwargs):
        result = original_compose(*args, **kwargs)
        if result.training.sim_backend == "isaacsim":
            for key, value in change.items():
                OmegaConf.update(result, key, value, merge=False)
        return result

    monkeypatch.setattr("unilab.training.synchronous.compose", changed_source)
    with pytest.raises(ValueError, match="behavior"):
        build_sources(cfg, ROOT)


def test_deploy_rejects_old_160_dimension_source(hydra_config):
    cfg = _config("unidr_single_gpu", "unidr.sources.0.task=g1_motion_tracking/unidr_isaacsim")
    with pytest.raises(ValueError, match="identity"):
        build_sources(cfg, ROOT)


@pytest.mark.parametrize("name", ["isaacgym_use_gpu_pipeline", "isaacgym_use_gpu_physx"])
def test_gym_cpu_execution_is_opt_in_and_preserves_device_binding(name):
    cfg = EnvCfg()
    assert name not in env_backend_kwargs(cfg)
    cfg.isaacgym_device_id = 0
    setattr(cfg, name, False)
    cfg.validate()
    kwargs = env_backend_kwargs(cfg)
    assert kwargs["isaacgym_device_id"] == 0
    assert kwargs[name] is False
    setattr(cfg, name, "false")
    with pytest.raises(ValueError, match=name):
        cfg.validate()


def test_foot_dr_selects_all_and_only_ankle_colliders(hydra_config):
    cfg = _config()
    # No meshes or simulation are required to verify this cold-path contract.
    robot = ET.parse(ROOT / "src/unilab/assets/robots/g1/g1.xml").getroot()
    selected = set(cfg.env.scene.entities.robot.geom_names)
    expected = {
        geom.attrib["name"]
        for side in ("left", "right")
        for geom in robot.findall(f".//body[@name='{side}_ankle_roll_link']/geom")
        if geom.attrib.get("class") != "visual"
    }
    assert len(expected) == 22
    assert selected == expected
