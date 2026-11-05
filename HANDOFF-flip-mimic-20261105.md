# 交接：G1 后空翻 mimic 四源 seed 2 重训与单源/四源对比（2026-11-05 19:40 CST；22:30 补 seed 2 最终验收）

上一份：`HANDOFF-flip-mimic-20261103.md`（mimic 方案定义、839 维观测表、各后端验收细节、seed 1 失败定位，全部保留）。
本文件只写现状、结论和下一步。

## 1. 现在的状态

| 机器 | 状态 |
|---|---|
| 3090 | 四源 mimic seed 2 训练已结束：`unidr-mimic-flip-four-seed2-20261104`，20:33 退出码 0，最终 `model_9999.pt` |
| 3090 | 最终验收已完成：`unidr-mimic-four-seed2-accept-20261105`，22:26 启动、22:28 结束，结果见 3.4 |
| 3090 | 提前检查单元 `unidr-mimic-four-seed2-earlycheck-20261104` 已完成（exited） |
| air-5090 | 空闲（GPU 144 MiB），worktree `~/wang-sm/UniDR-flip-mimic` 停在 `b89f604`，落后 3090 的提交都是文档 + 一行 seed 修复 |

- 分支 `claude/g1-flip-mimic-20261102`，3090 HEAD 见本文件所在提交，**未推送 GitHub**。
- 目录：`/home/wsm/wang-sm/UniDR-flip-mimic/logs/flip-mimic-train-20261103/four-mimic-seed2-10000/`
  （`command.sh`、`commit.txt`、`train/`、`early-check.jsonl`、`interim-7000/`）。
- 最终验收脚本 `logs/flip-mimic-train-20261103/chain_four_seed2.sh` 已跑完（用户同意后启动）。
  步骤同 seed 1：导出 → golden → `accept_mimic_3090.sh`（对拍、视频、start-noise、Unitree 力矩）→ `landing_diag.py` 10 次 ×2 档
  → `dds_walk_flip.sh mimic-four-seed2`。输出全在 `four-mimic-seed2-10000/accept/` 和 `dds-walk-to-flip/mimic-four-seed2/`，不覆盖 seed 1。
  输出看 `journalctl --user -u unidr-mimic-four-seed2-accept-20261105`。

## 2. 本轮做了什么

1. **四源与单源逐项对比**（用户要求“单源什么样，四源就什么样”，不单独收紧终止阈值）：
   `sources_manifest.json` 中每个 source 的 env/reward/终止与 5090 单源 `run_config.json` 逐键相同；PPO 逐键相同，
   只差 `num_envs` 1024×4 vs 4096（每轮样本同为 98304）；同步训练器（`vendor/unilab_rl/.../synchronous_ppo.py`、
   `multi_source_ppo._prepare_ppo_window`）与单源 PPO 数学等价。未发现配置或训练器错误。
2. **换种子重训**：代码 `5597ee5` 让四源 PPO 契约检查的期望 seed 跟随 `algo.seed`（与 `num_envs` 同样处理）；
   命令只多 `algo.seed=2`（learner 2，source isaacsim/isaacgym/genesis/motrix = 3/4/5/6），manifest 除 seed 外与 seed 1 相同。
3. **seed 1 vs seed 2 差异定位**（`seed-compare/`）。

## 3. 结果

### 3.1 seed 2 训练

- 500–700 轮突破（单源 600–900，seed 1 约 1300）；突破时 std 峰值约 0.8（seed 1 为 1.19）。
- 提前检查（Genesis 标称回放，CPU）：model_1000–3000 峰值 1.10–1.15 m，第 144 帧骨盆 0.56–0.60 m（g157 四源 1.16 / 0.60）。
- **model_7000 MuJoCo 静止起跳 → 交给行走策略：±0.05 10/10，±0.1 10/10**（`interim-7000/landing.jsonl`）；
  hold 模式 0/10（约 2.3 s 后倒，原因同前：从未训练落地后保持）。

### 3.2 种子差距

| checkpoint（Genesis 回放） | 峰值骨盆 | 第 144 帧骨盆 | 第 144 帧累计翻转 |
|---|---|---|---|
| seed 1，500 | 0.99 m | 0.50 m | 142°（半圈） |
| seed 1，1000 | 1.01 m | 0.23 m | 338° |
| seed 1，1500 | 0.97 m | 0.18 m | 373° |
| seed 2，500 | 1.25 m | 0.58 m | 356°（已满一圈） |
| seed 2，1500 | 1.10 m | 0.59 m | 320° |

- 两颗种子 200–400 轮分岔：seed 1 回合主要被末端 z 误差终止、std 单调降到 0.38，锁定低起跳（约 1.0 m，到 8000 轮未变），
  后来靠加快转速在低高度补完一圈，落地只能劈叉；seed 2 同期在“翻转后摔倒”中试错，std 保持约 0.6，500 轮前学到 1.25 m 起跳。
- seed 1 的失败在四个训练后端里也是低空翻 → **是训练优化失败，不是迁移失败**。以后先用 `cross_sim_rollout.py` 在训练后端回放，区分两者。

### 3.3 汇总（MuJoCo 留出域，静止起跳 → 交给行走策略，±0.05 / ±0.1）

| 训练源 | mimic（839 维） | g157（157 维） |
|---|---|---|
| isaacsim 单源 | 10/10、10/10 | 0/10、0/10 |
| motrix 单源 | 10/10、9/10 | 0/10、0/10 |
| genesis 单源 | 4/10、3/10 | 10/10、7/10 |
| 四源 | seed 1：0/10、0/10；seed 2（model_9999，model_7000 相同）：10/10、10/10 | 9/10、5/10 |

DDS 从行走切换（单次）：mimic isaacsim、motrix、四源 seed 2 成功；mimic genesis、mimic 四源 seed 1、g157 四源失败。

### 3.4 seed 2 最终验收（model_9999）

输出：`four-mimic-seed2-10000/accept/`、`dds-walk-to-flip/mimic-four-seed2/`。所有阶段退出码 0；部署测试 79 通过、2 跳过（`test_parity.py`：pelvis mimic actor 不观测躯干朝向）。视频尚未人工查看。

| 项目 | 四源 seed 2 | 四源 seed 1 | isaacsim 单源 |
|---|---|---|---|
| 落地交给行走策略，±0.05 / ±0.1 | 10/10、10/10 | 0/10、0/10 | 10/10、10/10 |
| 末帧保持 3 s，±0.05 / ±0.1 | 0/10、0/10（片段结束后 1.57–1.96 s 倒） | – | 0/10、0/10（2.4–2.9 s 倒） |
| `start_noise` 保持 2 s，0/0.02/0.05/0.1 | 全部 0/10 | 全部 0/10 | 全部 10/10 |
| Unitree 官方模型，力矩 PD 2 ms | 站住，0.788 m | – | 站住，0.786 m |
| DDS 从行走切换（单次） | 成功，峰值 1.174 m | 失败，峰值 1.073 m | 成功，峰值 1.192 m |
| DDS 全程关节 RMS（rad） | 0.276 | 0.509 | 0.106 |
| DDS 手臂 / 腿部 RMS（rad） | 0.379 / 0.122 | 0.593 / 0.431 | 0.107 / 0.115 |

- DDS 的 `metrics.json` 中 `fell_after: true` 不能直接作为失败判据：脚本 30 s 切 passive 后机器人必然倒下，该指标把这段也算入。应看交回行走后到 passive 前（11.5–29.9 s）：seed 2 骨盆最低 0.767 m、最大倾角 0.355 rad；isaacsim 0.766 m / 0.325 rad；motrix 0.781 m / 0.389 rad；genesis 和四源 seed 1 骨盆降到 0.064 / 0.073 m，是真摔。
- seed 2 腿部跟踪与单源接近，手臂 RMS 是 isaacsim / motrix 单源的 3–4 倍；未影响本次落地，上真机前需关注。
- seed 2 落地后不能单独站稳，且比 isaacsim 单源倒得更早，目前必须交给行走策略。

## 4. 目前的结论（待多种子确认）

1. 单个仿真器的迁移效果随观测设置大幅对调（isaacsim 0→10/10，genesis 10→4/10），每个单源至少在一种设置下明显失败，
   事先无法挑出“最好的仿真器”。
2. 四源在训练没陷入局部最优时，落地交给行走策略的成功率在两种设置下都接近最好（g157 9/5，mimic seed 2 10/10）；但 mimic seed 2 的手臂跟踪和落地后保持都差于 isaacsim 单源。
3. 每个条件只有 1–2 个种子，四源 mimic 一个种子 0/10、一个种子 10/10，DDS 每个条件也只测一次；目前是假设，不是结论。

## 5. 下一步（按优先级，需用户确认）

1. ~~启动 seed 2 最终验收~~：已完成，见 3.4；还需人工查看视频，尤其是手臂动作。
2. **多种子**：mimic 设置每条件 ≥3 种子，补 isaacgym 单源 mimic（只能 3090）。单源放 5090 并行；四源只能 3090，约 20 h/次。
   seed 2 约 3000 轮已基本收敛，是否缩到 6000 轮待定。
3. **留一法**：三源训练，测留出的第四个后端 + MuJoCo，区分“多样性”与“恰好包含对的仿真器”。
4. **参数 DR 基线**：单仿真器 + 参数 DR / 多仿真器无参数 DR / 两者都有。用户此前禁止 mimic 中加参数 DR，作为基线是否放开待定。
5. **更难的留出测试**：MuJoCo 中质量、摩擦、PD 增益、延迟、力矩限幅扰动；可复用 `UniDR-motion-deploy-eval` 的五仿真器扰动评测。
6. **可部署性**：训练落地后静止保持（`truncate_on_clip_end` 或参考末尾加保持帧）；真机 PD 目标是否裁剪（最好训练同样裁剪）；DDS 多次重复。
7. 预先定好指标与协议：主指标（落地并交给行走策略成功率）、种子数、样本预算一致、同时报平均与最坏情况。
8. 投稿前文献检索：是否已有把多个物理引擎联合作为随机化训练的工作。9–10 月 pairwise、三源消融、confirmation（160 维）结论需对照整合。

## 6. 遗留问题（未变）

- 原 npz 角速度约定错误，影响 `motion_body_{ang,lin}_vel` 奖励目标（本轮按用户决定不修）。
- 空翻中 `projected_yaw_quat` 朝向跳变（训练与部署一致，不造成 sim2real 偏差）。
- 所有 owner 片段末绕回第 0 帧，部署用 `--end-mode loco`。
- 部署 venv 用 `/home/wsm/wang-sm/UniDR-real-deploy/deploy/.venv` + `PYTHONPATH=$PWD/deploy`。

## 7. 本轮新增文件（`logs/flip-mimic-train-20261103/`）

| 文件 | 用途 |
|---|---|
| `four-mimic-seed2-10000/` | seed 2 训练、`early-check.jsonl`、`interim-7000/`（导出 bundle + landing） |
| `early_check_seed2.sh` | 1000–3000 轮 Genesis 回放检查 |
| `interim7000_seed2.sh` | 中期 checkpoint 导出 + MuJoCo landing |
| `chain_four_seed2.sh` | 最终验收（已完成） |
| `seed-compare/` | 两颗种子 500/1000/1500 轮回放 `.npy` + 分析脚本 |
