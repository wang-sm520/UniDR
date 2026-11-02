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
