"""G1 motion profiles on the shared NumPy Manager-Based runtime."""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

from .motion_box_loader import BoxMotionData, BoxMotionLoader

G1_MOTION_TASKS = (
    "G1MotionTracking",
    "G1MotionTrackingDeploy",
    "G1MotionTracking23Dof",
    "G1MotionTracking23DofDeploy",
    "G1MotionTrackingSAC",
    "G1MotionTrackingSAC23Dof",
    "G1BoxTracking",
    "G1BoxTracking23Dof",
    "G1ClimbTracking",
    "G1ClimbTracking23Dof",
    "G1FlipTracking",
    "G1FlipTracking23Dof",
    "G1FlipTrackingSAC",
    "G1FlipTrackingSAC23Dof",
    "G1WallFlipTracking",
    "G1WallFlipTracking23Dof",
    "G1WallFlipTrackingSAC",
    "G1WallFlipTrackingSAC23Dof",
    "G1WBTObs",
    "G1WBTObs23Dof",
)

for _task_name in G1_MOTION_TASKS:
    registry.register_env_config(_task_name, ManagerBasedRlEnvCfg)
    registry.register_env(_task_name, make_manager_based_rl_env, sim_backend="mujoco")
    registry.register_env(_task_name, make_manager_based_rl_env, sim_backend="motrix")

# Explicit uniDR motion owners share the verified UniSim body/sensor mapping.
# Other motion identities retain their original backend scope.
for _backend in ("isaacsim", "isaacgym", "genesis"):
    registry.register_env("G1FlipTracking", make_manager_based_rl_env, sim_backend=_backend)
    registry.register_env("G1MotionTracking", make_manager_based_rl_env, sim_backend=_backend)
    registry.register_env("G1MotionTrackingDeploy", make_manager_based_rl_env, sim_backend=_backend)

# mjwarp is registered only for G1MotionTrackingSAC (benchmark scope, issue #1292);
# mujoco-warp + warp-lang remain optional deps and other motion tasks keep
# mujoco/motrix until their mjwarp paths are validated.
registry.register_env("G1MotionTrackingSAC", make_manager_based_rl_env, sim_backend="mjwarp")


__all__ = ["BoxMotionData", "BoxMotionLoader", "G1_MOTION_TASKS"]
