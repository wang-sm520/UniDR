# TASK v2: G1 后空翻 mimic 观测（范围收窄版，取代 TASK-flip-mimic.md 的大部分内容）

执行者：Codex（gpt-6-astra）。监督/验收：Claude Opus。所有回报用中文写。

## 0. 范围变更（用户 2026-11-02 决定）

在现有 g157 配置的基础上**只改观测**：actor 观测换成 MimicLite 形式的 839 维，**不加任何噪声、偏置、DR、扰动**。
另外唯一保留的非观测改动：`reward.motion_joint_pos.weight = 0.5`（g157 中为 0）。

明确**不做 / 撤回**：
- 过渡段参考（2.1）：不用。新配置用原参考 `motions/g1/flip_360_001__A304.npz`。
  `79884fb` 的 leadin 资产和脚本留在分支里，但新配置不引用（不 revert）。
- 起始采样与初始扰动（2.3）：撤回。采样、pose/velocity/joint 扰动与 g157 完全相同。
- 动作延迟/低通（2.4）：撤回。动作项与 g157 完全相同。
- 参数 DR（2.6）：不做。不要修改 `vendor/unisim` 下任何文件。
- 观测噪声与重力 bias：不加（全部 `noise: null`，`enable_corruption` 与 g157 一致或关闭）。

上一轮被中止时 `vendor/unisim` 下的 DR 未提交改动已由监督方备份到
`logs/flip-mimic-20261102/stopped-round1-final/` 并从工作树还原，**不要恢复它们**。

`TASK-flip-mimic.md` 仍保留作历史；其中 2.2（观测语义）与 2.8（导出/部署）的要求继续有效，
其他节以本文件为准。硬性约束（第 1 节）全部继续有效，此外：不得改动 `vendor/unisim`。

## 1. 代码清理（第一个 commit）

用 `git revert --no-edit` 依次撤回（不要 reset/rebase/force）：
`ce51a8f`（reward，下一步在新 owner 里重新加）、`9185934`（动作延迟）、`abd8bb0`（随机起始 + joint_velocity_range）。
冲突只可能在 `unidr_mimic.yaml`、`tests/envs/test_flip_mimic.py`、`VERIFY-flip-mimic.md`，按“撤回该提交的改动”解决。
保留 `79884fb`（leadin，不引用）和 `005e8a5`（839 维观测实现）。

撤回后确认：`git diff 8763f24 HEAD -- src/unilab/base src/unilab/envs src/unilab/managers/action_manager.py`
只剩 2.2 观测所需的改动（或为空），`mimic_actions.py`、`test_mimic_action_timing.py` 已不存在；
相关回归测试通过。

## 2. 新 owner（profile 名 `mimic`）

文件集合与 g157 一一对应（结构、defaults 链、设备分配、`max_iterations`、`num_envs`、`save_interval`
全部照抄对应的 g157 文件，不要沿用 TASK v1 里的 10000 轮）：
- `unidr_mimic.yaml`（共享，对应 `unidr_g157.yaml`）：只写 actor 观测 + reward 权重。
- `unidr_{isaacsim,isaacgym,genesis,motrix}_mimic.yaml`
- `unidr_four_gpu_mimic.yaml`、`unidr_single_gpu_mimic.yaml`（四源，`sources` 指向 `*_mimic`）
- 单源 `{genesis,motrix,isaacsim}_mimic.yaml`（对应 `*_g157.yaml`），使
  `uv run --no-sync train --algo ppo --task g1_flip_tracking --sim <b> --profile mimic` 可用。

actor 观测：8 项、顺序与 `005e8a5` 相同（232,48,24,21,21,203,203,87 = 839），
`future_steps=[-8,-4,-2,0,1,2,3,4]`，`history_lags=[0,1,2,3,4,8,16]`，`prev_actions` lags `[0,1,2]`。
每项 `noise: null`；`projected_gravity_history` 不带 bias。critic 与 g157 完全相同。

**核心验收（写进报告，附 diff 文件）**：对每一对 (g157, mimic) owner 用 Hydra `--cfg job --resolve` 输出，
做结构化 diff（建议写一个小脚本，按 key 路径比较，存到 `logs/flip-mimic-20261102/v2/owner-diff/`）。
允许的差异只有：`env.observations.actor`、`reward.motion_joint_pos.weight`，以及因 owner 名不同产生的
task 名/输出目录/实验名类字段（逐条列出）。出现任何其他差异就停下来查原因，不允许“解释后保留”。
需要比较的对：`unidr_single_gpu`、`unidr_four_gpu`、单源 `genesis`、`motrix`、`isaacsim`。

旧 owner 不变：`unidr_single_gpu_g157`、`genesis_g157` 的解析结果与
`logs/flip-mimic-20261102/baseline/` 逐字节相同。

## 3. 观测语义复核（不改语义，只加强测试）

由于没有噪声，训练端观测必须能被部署端逐位复现。在单元测试里固定并断言（不只测形状）：
- 每项排列：k/lag 外层、分量内层；lag 0 在前。
- reset 时历史用当前帧填满；`prev_actions` 填 0；partial reset 与 step 内 autoreset 两条路径都测。
- 片段首帧附近 `k<0` 夹到第 0 帧、片段末尾 `k>0` 夹到最后一帧（原参考 225 帧）。
- `prev_actions` lag0 等于上一控制步策略原始输出，与 g157 `actions` 项（`last_action`）同一约定。
监督方另有审查在进行，如收到追加修正以追加说明为准。

## 4. 导出与部署运行时

照 TASK v1 第 2.8 节执行（manifest 记录布局与 reset 语义、`parse_layout`、`ObservationBuilder`
未来窗口 + 非连续历史、进入 MIMIC 时重置历史、旧 154/157 维 bundle 不变、record_golden、parity
误差 < 1e-4、专门测 autoreset 后若干步）。参考文件导出原参考 npz。

## 5. Smoke（全部记录到 `logs/flip-mimic-20261102/v2/`）

1. 新增 + 相关已有单元测试；`deploy/tests` 全部测试。
2. Hydra：第 2 节的 owner diff 与旧 owner 逐字节比较。
3. 单源 smoke：genesis、motrix、isaacsim 各 `algo.num_envs=64 algo.max_iterations=20`（Isaac Sim 可更小），
   打印 actor/critic 维度。对同样参数的 g157 也跑一次，记录两者每轮耗时（只作相对参考）。
4. 四源 smoke：`scripts/train_unidr.py task=g1_flip_tracking/unidr_single_gpu_mimic algo.num_envs=2 algo.max_iterations=2`，新输出目录。
5. 导出 smoke checkpoint → golden → parity；`deploy/tools/sim2sim_video.py` 跑一次新 bundle（只验流程与维度）。

GPU 任务显式 `CUDA_VISIBLE_DEVICES=0`。只跑 smoke，不启动正式训练。

## 6. 交付

更新 `VERIFY-flip-mimic.md`：在顶部加「范围变更（v2）」一节，把 2.3/2.4 标为“已撤回（revert commit 哈希）”，
2.1 标为“资产保留、未启用”，2.6 标为“按用户决定不做”；然后按本文件 1–5 节写实际结果、命令、日志路径、
偏离与未完成项。不要夸大，没测的写“未测”。不确定的写进「待监督确认」。

## 7. 追加（监督方审查后，用户 2026-11-02 决定）——优先于第 4 节继续

### 7.1 `ref_root_pos_future_local` 完全对齐 MimicLite

参照 `ref/egalahad-mimic-lite`：`cfg/task/observation/command/joint.yaml` 中该项是
`mimic_lite.ref_body_pos_future_local`（body = pelvis），计算在 `mimic_lite/tasks/transforms.py`
`_body_pose_in_anchor_frame` / `_compute_motion_local_obs`，anchor 为**参考** pelvis 在当前步 t 的位姿
（`command.py` 中 `ref_anchor_*_future_w[:, obs_current_step_index]`，g1 的 anchor_body_name = pelvis）。

改成与之相同的两点：
1. yaw 用 `projected_yaw_quat`（`transforms.py:20`，阈值 0.1，x 轴水平投影过小时用 z 轴投影并按 x 轴 z 分量符号取反）。
   现在的 `np_yaw_quat`（atan2）在空翻中逐帧跳 1.3 rad（监督方审查实测第 189→191、206→208 帧）。
2. 位置：`R_yaw(t)^T · (p_{t+k} − [p_t.x, p_t.y, 0])`，即 xy 是相对 t 的位移、**z 是参考 pelvis 的绝对高度**
   （MimicLite 把 anchor 的 z 置 0），不再是高度差。

要求：
- 训练端（`mimic_observations.py`）和部署端（`deploy/unidr_g1_deploy`）各实现一份 numpy `projected_yaw_quat`，
  写一个测试让两者在原参考 225 帧 pelvis 四元数 + 随机四元数 + x 轴近竖直的人造用例上逐位一致；
  能在共享 venv 里只导入那一个 torch 函数时，再与 MimicLite 原函数对比（导入不了就写明并用手算用例）。
- 只改这一项；现有 `yaw_quat` 的其他用途（157 维路径、`align`、`inspect`）不改。
- 测试中打印：原参考上 anchor yaw 的最大逐帧跳变（改前 / 改后）。
- manifest 记录该项的 yaw 方法（`projected_yaw_quat`, 阈值）和 z 约定（绝对高度）。
- `ref_root_ori_future_b` 不变（继续用 UniLab/部署端的 rot6d 列约定）。

### 7.2 不改的东西（记录即可）

- 原 npz 的 `body_ang_vel_w` / 子 body `body_lin_vel_w` 坐标约定有误（存的是 R·ω_world，空翻段最大差约 12 rad/s），
  影响速度奖励目标，不影响 actor 观测。用户决定本轮**不改**参考，与 g157 保持一致；在 VERIFY「已知问题」中记录。

### 7.3 顺序

先完成 7.1（单独 commit，含更新后的第 3 节测试），重跑 owner diff（应仍只有 actor + reward 差异）与相关测试，
再在工作树里已有的第 4 节未提交改动基础上继续（部署端按新语义实现），然后第 5、6 节。
VERIFY 中新增「v2 追加」一节写明以上变更及原因。

## 8. 追加（用户 2026-11-03 决定）：初始状态 DR + 随机 push；参数 DR 严禁

原则：simulator DR 是为了弥补仿真动力学不真实，所以**不做任何与仿真器强相关的参数 DR**
（摩擦、质量、质心、重力、kp/kd、armature、编码器/零位偏置、执行器参数等，一律不加，也不改 `vendor/unisim`）。
只加两类“状态扰动”，并且**只在 mimic owner 中开启**（g157 及其他旧 owner 不变）：

### 8.1 初始状态扰动（`unidr_mimic.yaml` 的 `env.commands.motion.params`，使用已有字段，不加代码）

- `pose_range`: x/y ±0.05, z ±0.01, roll/pitch/yaw ±0.1
- `velocity_range`: x/y/z ±0.2, roll/pitch/yaw ±0.5
- `joint_position_range`: [-0.1, 0.1]
- 采样仍是 g157 的 `sampling_mode: start`、参考仍是原 225 帧 npz；不加 `joint_velocity_range`（已随 `abd8bb0` 撤回，不要恢复）。

### 8.2 随机 push（`env.events.push_robot`）

```yaml
push_robot:
  func: unilab.envs.mdp.push_by_setting_velocity
  mode: interval
  interval_range_s: [1.0, 3.0]   # 每个 env 独立计时，reset 时重采
  is_global_time: false
  params:
    velocity_range:
      x: [-0.2, 0.2]
      y: [-0.2, 0.2]
      z: [-0.1, 0.1]
      roll: [0.0, 0.0]
      pitch: [0.0, 0.0]
      yaw: [0.0, 0.0]
```

- 只做线速度 push：四个训练后端（Isaac Sim / Isaac Gym 经 IPC、Genesis、Motrix）都声明了
  `supports_interval_body_velocity_delta`；角速度 delta 只有 MuJoCo 支持，**不加角速度、不改 vendor 补能力**。
- 间隔取 1–3 s（不是 MimicLite 的 4–6 s）：后空翻片段 4.5 s，4–6 s 的间隔基本只会在落地后触发。
- 四个后端的 owner（`unidr_{isaacsim,isaacgym,genesis,motrix}_mimic.yaml`、单源 `*_mimic.yaml`）都不得把
  `push_robot` 置 null；如果某后端构造时报不支持，停下来写清楚原因，**不允许静默跳过**。

### 8.3 验收（写入 `logs/flip-mimic-20261102/v2/dr8/`）

1. owner diff：重跑第 2 节脚本，允许差异在原来基础上**只新增** `env.commands.motion.params.{pose_range,velocity_range,joint_position_range}`
   和 `env.events.push_robot`（逐条列出）。不允许出现任何其他 events（尤其摩擦/质量/COM/bias）。另外打印 mimic owner 解析后
   完整的 `env.events` 字典，确认只有 g157 原有项 + `push_robot`（若 g157 原本就有 reset 类事件，逐条列出并说明来源）。
2. 四个后端各自读回证明生效（小环境数即可，可用 smoke 跑或单独脚本）：
   - 初始扰动：reset 后根位置/姿态/速度、关节角相对参考第 0 帧的偏差分布在设定范围内且不全为 0；
   - push：push 触发前后根线速度的变化量落在 x/y ±0.2、z ±0.1 内且非零，间隔分布在 1–3 s。
   输出一张表：项目 × 后端 → 生效 / 报错（附数字）。
3. 然后继续原第 5、6 节的 smoke 与交付（smoke 即在带 8.1/8.2 的 owner 上跑；导出/parity 不受影响，但要用新 owner 重新导出一次）。

完成第 8 节后单独 commit，VERIFY 增加「v2 追加：第 8 节」。

### 8.4 更正（用户 2026-11-03，优先于 8.1）

初始状态 DR **只做关节初始角度**：`joint_position_range: [-0.1, 0.1]`（每个关节独立均匀采样，加在参考第 0 帧关节角上，按现有代码裁剪到软限位）。
**不要** `pose_range`、`velocity_range`（根位置、根姿态、根速度、关节速度都保持 g157 的零范围），不加 `joint_velocity_range`。
8.2 的随机线速度 push 保留不变。8.3 的 owner diff 允许新增项相应收窄为：`env.commands.motion.params.joint_position_range` 与 `env.events.push_robot`；
读回表中初始扰动一项改为：reset 后关节角相对参考第 0 帧的偏差在 ±0.1（软限位裁剪除外）且非零，根位姿/根速度与参考第 0 帧一致（偏差为 0）。
