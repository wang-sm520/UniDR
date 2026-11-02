# 第 8 节 owner 与 events 核对

按第 8.4 节收窄，5 对 owner 的结构化 diff 均只包含原允许项及新增 2 个路径；所有期望数值逐项严格验证。
新增允许路径：

- `env.commands.motion.params.joint_position_range`
- `env.events.push_robot`

两个旧 owner 与 baseline 逐字节一致；四个四源子 owner 的 push 均启用。
pose_range、velocity_range 与 g157 逐项相同且六轴范围均为零；未添加 joint_velocity_range。

## g157 原有 events 与来源

### unidr_single_gpu_g157

完整 env.events：`{}`。
Hydra owner 链未声明 env.events；ManagerBasedRlEnvCfg.events 通过 _manager_terms_field(default_factory=dict) 默认空字典。MotionCommand.reset 负责原有参考状态 reset，不是 env.events 中的 reset 事件。

任务 defaults 链：

- `src/unilab/conf/ppo/config.yaml`
- `src/unilab/conf/ppo/task/g1_motion_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/motrix.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_g157.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_four_gpu_g157.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_single_gpu_g157.yaml`

### unidr_four_gpu_g157

完整 env.events：`{}`。
Hydra owner 链未声明 env.events；ManagerBasedRlEnvCfg.events 通过 _manager_terms_field(default_factory=dict) 默认空字典。MotionCommand.reset 负责原有参考状态 reset，不是 env.events 中的 reset 事件。

任务 defaults 链：

- `src/unilab/conf/ppo/config.yaml`
- `src/unilab/conf/ppo/task/g1_motion_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/motrix.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_g157.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_four_gpu_g157.yaml`

### genesis_g157

完整 env.events：`{}`。
Hydra owner 链未声明 env.events；ManagerBasedRlEnvCfg.events 通过 _manager_terms_field(default_factory=dict) 默认空字典。MotionCommand.reset 负责原有参考状态 reset，不是 env.events 中的 reset 事件。

任务 defaults 链：

- `src/unilab/conf/ppo/config.yaml`
- `src/unilab/conf/ppo/task/g1_motion_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/motrix.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_genesis.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/genesis_g157.yaml`

### motrix_g157

完整 env.events：`{}`。
Hydra owner 链未声明 env.events；ManagerBasedRlEnvCfg.events 通过 _manager_terms_field(default_factory=dict) 默认空字典。MotionCommand.reset 负责原有参考状态 reset，不是 env.events 中的 reset 事件。

任务 defaults 链：

- `src/unilab/conf/ppo/config.yaml`
- `src/unilab/conf/ppo/task/g1_motion_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/motrix.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_g157.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_motrix_g157.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/motrix_g157.yaml`

### isaacsim_g157

完整 env.events：`{}`。
Hydra owner 链未声明 env.events；ManagerBasedRlEnvCfg.events 通过 _manager_terms_field(default_factory=dict) 默认空字典。MotionCommand.reset 负责原有参考状态 reset，不是 env.events 中的 reset 事件。

任务 defaults 链：

- `src/unilab/conf/ppo/config.yaml`
- `src/unilab/conf/ppo/task/g1_motion_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/mujoco.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/motrix.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_g157.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_isaacsim_g157.yaml`
- `src/unilab/conf/ppo/task/g1_flip_tracking/isaacsim_g157.yaml`

## mimic 新增事件

唯一新增项 push_robot 来自 `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_mimic.yaml`。
所有解析后的完整字典及声明位置见 `*.events.json` 与 `events-provenance.json`；
逐条非 actor 差异见 `summary.json`，全部差异见五份 `*.diff.json`。
