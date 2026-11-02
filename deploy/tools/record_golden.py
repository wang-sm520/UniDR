"""Record a UniLab MuJoCo nominal rollout with raw robot state for deploy parity tests.

Runs inside the UniLab environment (not the deploy venv). Builds the checkpoint's own saved
task owner on MuJoCo with the nominal playback overrides of ``motion_holdout`` (parameter
events, initial pose/velocity/joint noise and joint-default bias disabled, start at frame 0,
no reset by default) and stores, for every policy step, the policy observation and action together with
the raw quantities a robot provides: pelvis orientation, pelvis angular velocity, joint
positions and velocities. The standalone deploy runtime must rebuild the same observation
from those raw quantities. Works for exported 154-D, 157-D and 839-D motion tasks.
``--autoreset`` keeps native termination/reset behavior; ``--autoreset-interval N`` also
shortens the episode timeout to N control steps for a repeatable reset parity case.

    uv run --no-sync python deploy/tools/record_golden.py CHECKPOINT OUTPUT.npz
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict

from unilab.base.config_adapter import BackendAdapter
from unilab.base.env_factory import registry_env_factory
from unilab.training.motion_export import _load_actor, _load_training
from unilab.visualization.failure_tail import FailureTailTerminations


def nominal_env(cfg: DictConfig, root: Path, *, autoreset_interval: int | None = None):
    nominal = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(nominal, DictConfig)
    OmegaConf.update(nominal, "env.events", {}, force_add=True, merge=False)
    params = nominal.env.commands.motion.params
    params.sampling_mode = "start"
    params.pose_range = {}
    params.velocity_range = {}
    params.joint_position_range = [0.0, 0.0]
    params.joint_default_position_range = [0.0, 0.0]
    if autoreset_interval is not None:
        nominal.env.max_episode_seconds = autoreset_interval * float(nominal.env.ctrl_dt)
    override = BackendAdapter(nominal, root_dir=root, algo_name="ppo").build_task_env_cfg_override()
    override["scene"]["model_file"] = str(root / str(cfg.env.scene.model_file))
    override["commands"]["motion"]["params"]["motion_file"] = str(
        root / "src/unilab/assets" / str(cfg.env.commands.motion.params.motion_file)
    )
    override["seed"] = 1
    return registry_env_factory(str(cfg.training.task_name), "mujoco")(1, override), override


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--steps", type=int, default=None, help="default: clip frames - 1")
    parser.add_argument("--autoreset", action="store_true", help="retain native episode resets")
    parser.add_argument(
        "--autoreset-interval",
        type=int,
        help="with --autoreset, shorten the native timeout to this many control steps",
    )
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.autoreset_interval is not None and (not args.autoreset or args.autoreset_interval < 4):
        parser.error("--autoreset-interval requires --autoreset and at least 4 control steps")

    root = args.root.resolve()
    cfg, saved, _assets = _load_training(args.checkpoint.resolve(), root)
    keys = (
        "frame",
        "obs",
        "action",
        "previous_action",
        "reset",
        "pelvis_quat",
        "pelvis_gyro",
        "pelvis_ang_vel_w",
        "root_pos",
        "root_lin_vel_w",
        "joint_pos",
        "joint_vel",
        "torso_quat",
    )
    rows: dict[str, list] = {k: [] for k in keys}
    env, override = nominal_env(cfg, root, autoreset_interval=args.autoreset_interval)
    with closing(env):
        motion = env.command_manager.get_term("motion")
        robot = env.scene["robot"]
        gyro = env.scene.bind_sensor_data(("pelvis_gyro",))
        frames = int(motion.sampler.current_clip_end_frames[0]) if args.steps is None else None
        steps = args.steps if args.steps is not None else frames
        if not args.autoreset:
            env.termination_manager = FailureTailTerminations(env, steps + 1)
        env.set_autoreset(args.autoreset)
        obs, _ = env.reset(seed=1)
        reset = True
        width = int(obs["obs"].shape[1])
        contract = {"input": {"shape": [1, width]}, "output": {"shape": [1, 29]}}
        actor = _load_actor(cfg, saved, contract)
        if int(motion.time_steps[0]) != 0:
            raise ValueError("Expected a frame-zero reset")
        if np.any(motion.joint_default_bias) or np.any(robot.data.encoder_bias):
            raise ValueError("Nominal playback must have zero joint-default and encoder bias")
        with torch.inference_mode():
            for _ in range(steps):
                data = robot.data
                rows["frame"].append(int(motion.time_steps[0]))
                rows["obs"].append(np.asarray(obs["obs"][0], dtype=np.float32).copy())
                rows["previous_action"].append(env.action_manager.action[0].copy())
                rows["reset"].append(reset)
                rows["pelvis_quat"].append(np.asarray(data.root_link_quat_w[0]).copy())
                rows["pelvis_gyro"].append(np.asarray(gyro.read()[0]).copy())
                rows["pelvis_ang_vel_w"].append(np.asarray(data.root_link_ang_vel_w[0]).copy())
                rows["root_pos"].append(np.asarray(data.root_link_pos_w[0]).copy())
                rows["root_lin_vel_w"].append(np.asarray(data.root_link_lin_vel_w[0]).copy())
                rows["joint_pos"].append(np.asarray(data.joint_pos[0]).copy())
                rows["joint_vel"].append(np.asarray(data.joint_vel[0]).copy())
                rows["torso_quat"].append(np.asarray(motion.robot_anchor_quat_w[0]).copy())
                batch = torch.as_tensor(obs["obs"], dtype=torch.float32)
                group = TensorDict({actor.obs_groups[0]: batch}, batch_size=[1])
                action = actor(group).numpy()
                rows["action"].append(action[0].astype(np.float32))
                state = env.step(action)
                obs = state.obs
                reset = args.autoreset and bool(state.terminated[0] or state.truncated[0])
    meta = dict(
        checkpoint=str(args.checkpoint.resolve()),
        task=str(cfg.training.task_name),
        trained_backend=str(cfg.training.sim_backend),
        obs_dim=width,
        joint_names=list(cfg.env.scene.entities.robot.joint_names),
        step_dt=float(cfg.env.ctrl_dt),
        autoreset=args.autoreset,
        autoreset_interval=args.autoreset_interval,
        recorded_autoresets=int(np.count_nonzero(rows["reset"][1:])),
        override=override,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        meta=json.dumps(meta, default=str),
        **{k: np.stack([np.asarray(v) for v in values]) for k, values in rows.items()},
    )
    print(
        f"golden rollout: {args.output} ({steps} steps, {width}-D, "
        f"{meta['recorded_autoresets']} recorded autoresets)"
    )


if __name__ == "__main__":
    main()
