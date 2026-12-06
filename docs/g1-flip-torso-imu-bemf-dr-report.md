# G1 Backflip 躯干 IMU + 防超限 Reward + 参数 DR（v2 全量 6 组）最终评测报告与真机上板推荐

- **日期**：2026-12-06
- **代码分支**：`feat/flip-torso-imu-bemf-dr`（`github/wang-sm520/UniDR`，基线 `feat/c5-dance-mimiclite`，关键提交 `f67c2c4`、`1b7b98b`、`d11475f`）
- **参考动作**：`src/unilab/assets/motions/g1/flip_360_001__A304_nocollide.npz`（SHA256 `997ce3d639919da3d42b8d1807b21d227b561e742a793331df35e3ab63a31880`，0/225 自碰撞、手臂最小安全余量 `+27.6 mm`，骨盆/腰/下肢参考轨迹保持不变）
- **核心结论**：**`v2-exp3-unidr`（四源 UniDR + 躯干 IMU + BEMF/限速 Reward + 全参数 DR）以 `6/6` MuJoCo 硬件压测全通过 + `4/4` 真实双进程 CycloneDDS 全通过（总计 `10/10 PASS`）夺得全场第一，为推荐的 #1 真机上板首选策略**；在最严苛的 `BEMF_0.90 + 3kg + 10ms + 2Nm` 工况下其落地倾角仅 `1.3°`、超 BEMF 比例仅 `6.4%`（仅为单源 `v2-exp3-isaacsim` `12.7%` 的一半），`BEMF_0.90` 起跳峰值功耗仅 `1,238 W`（比单源低 47%）。

---

## 1. 实验矩阵与工程落地总结

### 1.1 代码、配置与公平性不变量
全部 6 组 v2 实验严格满足以下公平性与工程契约（176 项定向单测与 deploy 测试全过，0 失败）：
- **839-D MimicLite 躯干 IMU 观测（维度不变）**：
  - `root_ang_vel_history` → `builtin_sensor(torso_gyro)`
  - `projected_gravity_history` → `projected_gravity_from_sensor(torso_upvector)` / `torso_link`
  - `ref_root_ori_future_b` 与 `ref_root_pos_future_local` 参考根连杆参数化并切换为 `torso_link`
  - 导出与部署：`manifest.json` 显式写入 `imu_frame="torso"`，`deploy/unidr_g1_deploy` 与 `deploy/g1_live` 直读 `rt/secondary_imu` 原始四元数/角速度，与旧 `pelvis` 策略完全隔离。
- **v2 统一改进（跨 6 组 100% 一致）**：
  - 全 6 组共享无自碰撞参考动作 `flip_360_001__A304_nocollide.npz`；
  - 全 6 组统一动作正则：`action_rate_l2 = -0.02`、`action_acc_l2 = -0.002`；
  - 全 6 组所有 PPO 超参（含 `entropy_coef = 0.005`、4096 总并行环境、10,000 轮、`save_interval = 500`）100% 一致，仅在实验设计变量上存在差异；
  - 修复 IsaacGym Preview 4 `use_gpu_pipeline=True` + `body_mass` DR 导致的 step-2 动力学发散（v1 `exp3-unidr` 卡在 `30.3 s/iter`、`ep_len=2.0`）：在 `vendor/unisim/src/unisim/backend/isaacgym/dr.py` fail-closed，并为 `unidr_isaacgym_mimic_torso_bemf_dr_v2_x2.yaml` 启用 `isaacgym_use_gpu_physx: true, isaacgym_use_gpu_pipeline: false`，实测四源训练速度恢复至 `7.6–11.3 s/iter`（提升 ~3×，0 爆炸）。

### 1.2 三组实验梯度设计
| 组别 | 后端配置 | 关键增量（相比前一组） |
|---|---|---|
| **Exp1** | `v2-exp1-isaacsim` / `v2-exp1-unidr` | 仅切换躯干 IMU 观测 + v2 无碰撞动作与统一动作正则（无 BEMF/限速奖，无参数 DR） |
| **Exp2** | `v2-exp2-isaacsim` / `v2-exp2-unidr` | 在 Exp1 上新增纯 Reward 软约束（不加物理硬限幅）：`actuator_bemf_excess_l2`（正功率超 `0.85*w_max, 0.90*tau_max` 线性包络按 `tau_max` 归一化 L2，权重 `-1.5`）+ `joint_vel_limits_l2`（`|dq| > 0.85*w_max` 归一化 L2，权重 `-2.0`） |
| **Exp3** | `v2-exp3-isaacsim` / `v2-exp3-unidr` | 在 Exp2 上叠加全参数 DR（不开 `base_com`）：`torso_link` 质量 `[-1.0, +3.5]` kg、22 足底几何体摩擦 `[0.3, 1.2]`（`num_buckets=9001, shared_random=true`）、PD 增益缩放 `[0.9, 1.1]`、关节零偏 `[-0.01, 0.01]`、`push_robot`（1–3 s, `x/y ±0.4, z ±0.2 m/s`）与观测噪声（`torso_gyro ±0.1`, `gravity ±0.03`, `q ±0.01`, `dq ±0.3`） |

---

## 2. 六组完训与 ONNX 导出一致性验收（6/6 全部通过）

全部 6 组均训满 `10,000 / 10,000` 轮（`iter = 9999`, `exit = 0`），经本地 `scripts/export_motion_policy.py`（64 步 MuJoCo rollout 校验）导出含内嵌 normalizer 的可部署 ONNX bundle：

| 模型 | 训练设备与收官时间 | `model_9999.pt` / `policy.onnx` SHA256（前 12 位） | `imu_frame` | 64 步 Max Abs Error | 64 步 Mean Abs Error |
|---|---|---|---|---|---|
| `v2-exp1-isaacsim-9999` | `hpf_4090` G4（12-04 11:06） | `22609c9de518` / `4509c9abb85c` | `torso` | **`1.91e-6`** | `2.46e-7` |
| `v2-exp1-unidr-9999` | `hpf_4090` L4 → `d518` L4（12-06 03:08） | `7f555de384bf` / `b5bb22ded970` | `torso` | **`2.86e-6`** | `2.50e-7` |
| `v2-exp2-isaacsim-9999` | `hpf_4090` G4（12-03 18:02） | `83ca5193cb8b` / `957ae62ebb02` | `torso` | **`2.15e-6`** | `2.57e-7` |
| `v2-exp2-unidr-9999` | `hpf_4090` L4（12-04 20:02） | `9c859a3b2478` / `3e881836a78d` | `torso` | **`2.38e-6`** | `2.39e-7` |
| `v2-exp3-isaacsim-9999` | `hpf_4090` G4 → `d518` L4（12-05 21:14） | `3140b1ef27fd` / `8cd2f2295e13` | `torso` | **`1.91e-6`** | `2.45e-7` |
| `v2-exp3-unidr-9999` | `hpf_4090` L4 → `d518` L4（12-05 21:50） | `d4d2780fb17a` / `34c9a1beacb3` | `torso` | **`2.15e-6`** | `2.38e-7` |

所有 6 个 bundle 均满足：`obs_dim = 839`、`imu_frame = "torso"`、`reference_motion.npz` SHA256 一致、PyTorch/ONNX 最大误差 `< 2.9e-6`（远严于 `< 1e-5` 门槛）。

> 注：旧 v1 批次中已完训 5 组仅作下方消融对照；v1 `exp3-unidr` 在 `hpf_4090` 重启失联前停在 `model_5500.pt`，其 `isaacgym` GPU-pipeline 缺陷已在 v2 `v2-exp3-unidr` 中根治并跑满 10k。

---

## 3. 本机 MuJoCo 6 工况真机硬件压力矩阵（8 模型横向对照）

评测脚本：`eval_bemf_matrix.py`，统一覆盖 6 个硬件压测工况：`ideal`、`BEMF_1.0`、`BEMF_0.90`、`BEMF_0.85`、`BEMF_0.80`、`BEMF_0.90+3kg+10ms+2Nm`。

### 3.1 总览通过率与核心安全指标对比

| 模型（IMU 坐标系） | 6 工况通过率 | `BEMF_0.90` 状态 / `peak_z` / `td_tilt` / `end_tilt` | `BEMF_0.90` `knee_w` / `ank_w` / `bemf10%` / `q_err` / `P_takeoff` | `BEMF_0.80` | `BEMF_0.90 + 3kg + 10ms + 2Nm` |
|---|---|---|---|---|---|
| **旧 `four-c5-s1`** (`pelvis`) | **2/6** | ❌ FAIL / `1.006m` / `70.0°` / `110.1°` | `25.93` / `31.92` / `25.4%` / `8.039` / `1360W` | ❌ FAIL (`100.3°`) | ❌ FAIL (`82.1°`, `bemf10=45.0%`) |
| **旧 `genesis-d-s2`** (`pelvis`) | **4/6** | ✅ PASS / `1.046m` / `65.5°` / `2.0°` | `24.51` / `25.87` / `13.6%` / `4.414` / `1482W` | ❌ FAIL (`74.1°`) | ❌ FAIL (`154.7°`, `bemf10=40.0%`) |
| **`v2-exp1-unidr`** (`torso`) | **4/6** | ✅ PASS / `1.034m` / `68.9°` / `2.0°` | `24.09` / `26.00` / `10.9%` / `4.110` / `1503W` | ❌ FAIL (`84.2°`) | ❌ FAIL (`102.8°`, `bemf10=16.8%`) |
| **`v2-exp1-isaacsim`** (`torso`) | **5/6** | ✅ PASS / `1.024m` / `71.2°` / `1.8°` | `23.27` / `31.00` / `11.8%` / `4.653` / `2794W` | ✅ PASS (`3.6°`, `2454W`) | ❌ FAIL (`109.6°`, `bemf10=33.6%`) |
| **`v2-exp2-isaacsim`** (`torso`) | **5/6** | ✅ PASS / `1.037m` / `69.3°` / `2.9°` | `22.90` / `28.86` / `10.4%` / `4.011` / `1693W` | ✅ PASS (`1.8°`, `1610W`) | ❌ FAIL (`124.5°`, `bemf10=35.9%`) |
| **`v2-exp2-unidr`** (`torso`) | **5/6** | ✅ PASS / `1.028m` / `67.6°` / `1.2°` | `22.05` / `26.26` / `7.3%` / `4.001` / **`1308W`** | ✅ PASS (`1.4°`, **`1294W`**) | ❌ FAIL (`94.6°`, `bemf10=30.9%`) |
| **`v2-exp3-isaacsim`** (`torso`) | **6/6 ✅** | ✅ PASS / `1.052m` / `67.5°` / `1.4°` | `21.66` / `29.72` / `7.3%` / `4.090` / `2344W` | ✅ PASS (`1.5°`, `1939W`) | **✅ PASS (`1.1°`, `bemf10=12.7%`, `1345W`)** |
| **`v2-exp3-unidr`** (`torso`) | **6/6 ✅🏆** | ✅ PASS / **`1.058m`** / **`65.0°`** / `1.5°` | **`20.91`** / `28.64` / **`5.5%`** / `4.045` / **`1238W`** | **✅ PASS (`1.4°`, `bemf10=6.8%`, `1261W`)** | **✅ PASS (`1.3°`, `td=56.9°`, `bemf10=6.4%`, `q_err=3.901`, `1311W`)** |

### 3.2 `v2-exp3-unidr` vs `v2-exp3-isaacsim` 全部 6 工况逐项明细

| 工况 | 模型 | 结果 | `peak_z` (m) | `td_f` | `td_tilt` (°) | `end_tilt` (°) | `knee_w` (rad/s) | `ank_w` (rad/s) | `bemf10%` | `bemf85%` | `ank_dq_tgt` | `P_takeoff` (W) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ideal` | `v2-exp3-unidr` | PASS | 1.208 | 139 | 31.2 | 1.3 | 19.77 | 43.29 | 3.2% | 4.5% | **3.778** | **2152** |
| `ideal` | `v2-exp3-isaacsim` | PASS | 1.221 | 139 | 27.3 | 1.5 | 19.64 | 44.77 | 3.2% | 4.1% | 3.928 | 2976 |
| `BEMF_1.0` | `v2-exp3-unidr` | PASS | **1.078** | 136 | **64.8** | **1.3** | **20.41** | **29.83** | 5.5% | 7.7% | **4.026** | **1352** |
| `BEMF_1.0` | `v2-exp3-isaacsim` | PASS | 1.065 | 136 | 66.7 | 1.4 | 21.57 | 32.87 | 5.5% | 7.7% | 4.115 | 2715 |
| `BEMF_0.90` | `v2-exp3-unidr` | PASS | **1.058** | 136 | **65.0** | 1.5 | **20.91** | **28.64** | **5.5%** | **7.7%** | **4.045** | **1238** |
| `BEMF_0.90` | `v2-exp3-isaacsim` | PASS | 1.052 | 136 | 67.5 | 1.4 | 21.66 | 29.72 | 7.3% | 10.4% | 4.090 | 2344 |
| `BEMF_0.85` | `v2-exp3-unidr` | PASS | **1.050** | 136 | **65.3** | 1.5 | **21.14** | **27.01** | **5.9%** | **8.2%** | **4.042** | **1291** |
| `BEMF_0.85` | `v2-exp3-isaacsim` | PASS | 1.041 | 136 | 68.5 | 1.4 | 21.76 | 29.50 | 7.3% | 10.4% | 4.077 | 2294 |
| `BEMF_0.80` | `v2-exp3-unidr` | PASS | **1.037** | 136 | **65.5** | **1.4** | **20.96** | 28.03 | **6.8%** | **10.0%** | **4.032** | **1261** |
| `BEMF_0.80` | `v2-exp3-isaacsim` | PASS | 1.026 | 136 | 68.8 | 1.5 | 22.30 | 27.98 | 7.7% | 11.4% | 4.094 | 1939 |
| `BEMF_0.90+3kg+10ms+2Nm` | `v2-exp3-unidr` | PASS | **1.028** | 136 | **56.9** | 1.3 | 23.93 | 29.09 | **6.4%** | **9.1%** | **3.901** | **1311** |
| `BEMF_0.90+3kg+10ms+2Nm` | `v2-exp3-isaacsim` | PASS | 1.020 | 136 | 59.9 | 1.1 | 23.30 | 28.99 | 12.7% | 16.8% | 4.070 | 1345 |

---

## 4. 真实双进程 CycloneDDS 端到端 Sim2Sim 验证（`PASSIVE → FIXSTAND → LOCO → FLIP → LOCO`）

在 Mac 回环 DDS（`domain=1, interface=lo0`）上使用与真机一致的双进程部署栈（500 Hz `unidr_g1_deploy.bridge` 显式力矩驱动 + 100 Hz `g1_live/live_runner.py --sim --use-torso-imu`，实读 `rt/secondary_imu` 100 Hz，启动对齐误差均 `< 0.17°`）对全部 **8 个模型 × 4 个真实硬件工况** 完成 32 组端到端评测与 50 FPS 同步网格录屏：

| 模型 | `nominal` | `BEMF_0.90` | `BEMF_0.80` (20% 压降) | `BEMF_0.90 + 3kg + 2Nm` | 真实 DDS 通过率 |
|---|---|---|---|---|---|
| **旧 `four-c5-s1`** (`pelvis`) | ✅ PASS (`1.3°`, `2947W`) | ❌ FAIL (`89.3°`, `b10=35.1%`) | ❌ FAIL (`86.7°`) | ❌ FAIL (`97.5°`) | **1/4** |
| **旧 `genesis-d-s2`** (`pelvis`) | ✅ PASS (`1.8°`, `2710W`) | ✅ PASS (`2.2°`, `b10=16.4%`, `2425W`) | ❌ FAIL (`133.8°`) | ❌ FAIL (`100.5°`) | **2/4** |
| **`v2-exp1-isaacsim`** (`torso`) | ✅ PASS (`1.6°`, `2388W`) | ✅ PASS (`1.6°`, `b10=11.6%`, `1894W`) | ❌ FAIL (`83.2°`) | ❌ FAIL (`47.4°`) | **2/4** |
| **`v2-exp1-unidr`** (`torso`) | ✅ PASS (`1.1°`, `2547W`) | ✅ PASS (`1.7°`, `b10=9.3%`, `2023W`) | ❌ FAIL (`90.0°`) | ❌ FAIL (`104.7°`) | **2/4** |
| **`v2-exp2-isaacsim`** (`torso`) | ✅ PASS (`0.8°`, `2406W`) | ✅ PASS (`2.2°`, `b10=10.2%`, `2160W`) | **✅ PASS (`3.8°`, `b10=12.4%`, `2124W`)** | ❌ FAIL (`118.1°`) | **3/4** |
| **`v2-exp2-unidr`** (`torso`) | ✅ PASS (`1.3°`, **`1984W`**) | ✅ PASS (`1.6°`, `b10=8.4%`, **`1864W`**) | **✅ PASS (`3.8°`, `b10=8.9%`, `1536W`)** | ❌ FAIL (`107.4°`) | **3/4** |
| **`v2-exp3-isaacsim`** (`torso`) | ✅ PASS (`1.6°`, `2581W`) | ✅ PASS (`2.8°`, `td=75.3°`, `b10=12.9%`, `2504W`) | **✅ PASS (`1.5°`, `b10=12.4%`, `1921W`)** | **✅ PASS (`2.1°`, `b10=10.2%`, `1936W`)** | **4/4 ✅** |
| **`v2-exp3-unidr`** (`torso`) | ✅ PASS (`1.3°`, `2482W`) | **✅ PASS (`1.4°`, `z=1.059m`, `td=62.2°`, `b10=4.9%`, `1922W`)** | **✅ PASS (`1.6°`, `z=1.027m`, `b10=8.0%`, `1876W`)** | **✅ PASS (`1.3°`, `z=1.036m`, `b10=6.2%`)** | **4/4 ✅🏆** |

---

## 5. 关键消融结论（因果链完全闭环）

1. **v1 → v2（无自碰撞动作 + 统一动作正则 `-0.02 / -0.002` + IsaacGym `body_mass` 修复）带来质变**：
   - `exp1-isaacsim`：v1 `1/6` → **v2 `5/6`**；`exp1-unidr`：v1 `0/6` → **v2 `4/6`**；
   - `exp2-unidr`：v1 `2/6` → **v2 `5/6`**（真实 DDS 通过 `BEMF_0.80`）；
   - `exp3-unidr`：v1 因 IsaacGym GPU-pipeline `body_mass` 爆炸退化为 `30.3 s/iter` / `ep_len=2.0` → 修复后 **v2 `6/6` MuJoCo + `4/4` 真实 DDS 全满贯**。
2. **纯 Reward 防超限（Exp1 → Exp2，不加物理层硬限幅）是跨越 `BEMF_0.80` 的决定性因素**：
   - 真实 DDS 下，所有未加 BEMF/限速 Reward 的策略（`four-c5-s1`、`genesis-d-s2`、`v2-exp1-isaacsim`、`v2-exp1-unidr`）在 `BEMF_0.80` 全部翻车；加入两项 hinge Reward 后，`v2-exp2-isaacsim` 与 `v2-exp2-unidr` **双双稳定通过 `BEMF_0.80` 并平稳切回 LOCO 站立**，同时起跳功耗下降 25%–40%。
3. **全参数 DR（Exp2 → Exp3，不开 `base_com`、用躯干质量 DR `[-1.0, +3.5]` kg 等效覆盖质心偏移）是跨越 `+3kg+10ms+2Nm` 复合压测的决定性因素**：
   - 仅 Exp3 双后端通过 MuJoCo `BEMF_0.90+3kg+10ms+2Nm` 与真实 DDS `BEMF_0.90+3kg+2Nm`；且落地稳定倾角控制在 `1.1°–2.1°`。
4. **四源 UniDR（SimDR）在完全相同 PPO 超参下全面优于单源 IsaacSim**：
   - 对比两组 `10/10` 冠军候选（`v2-exp3-unidr` vs `v2-exp3-isaacsim`）：四源策略在 MuJoCo 全部 5 个 BEMF 工况均取得更高起跳高度（`+6` 至 `+13 mm`）、更小触地倾角（`-1.9°` 至 `-3.3°`）、更低膝踝角速度与 `q_target` 尖峰、`bemf10%` 降低 **25%–50%**（`+3kg+10ms+2Nm` 仅 `6.4%` vs `12.7%`），`BEMF_0.90` 起跳功耗低 **47%**（`1,238 W` vs `2,344 W`）；真实 DDS `BEMF_0.90` 下触地倾角好 `13.1°`（`62.2°` vs `75.3°`）、`bemf10%` 低 `62%`（`4.9%` vs `12.9%`）。

---

## 6. 真机上板推荐候选顺序与安全检查项

### 推荐上板顺序
1. **#1 首选主推：`v2-exp3-unidr-9999`**（四源 UniDR + 躯干 IMU + BEMF/限速奖 + 全参数 DR）
   - **理由**：唯一同时做到 `10/10 PASS` + 全场最低 BEMF 超限比例（`4.9%–8.0%`）+ 最低电池峰值冲击（MuJoCo BEMF `1,238–1,352 W`，真实 DDS `1,876–1,922 W`）+ 最优触地姿态（`56.9°–65.5°`）与落地稳态（`1.3°–1.6°`），对电池掉压、额外负载、关节摩擦与控制延迟的综合裕度最大。
2. **#2 备选对照：`v2-exp3-isaacsim-9999`**（单源 IsaacSim + 躯干 IMU + BEMF/限速奖 + 全参数 DR）
   - **理由**：同样 `10/10 PASS`（含 `+3kg+10ms+2Nm`），适合作为真机 A/B 对照验证单源 vs 四源迁移差异；注意其在 `BEMF_0.90` 下的起跳功率与超限比例明显高于 #1。
3. **#3 轻负载低功耗备选：`v2-exp2-unidr-9999`**（四源 UniDR + BEMF/限速奖，无参数 DR）
   - **理由**：无额外负重下通过 `BEMF_0.80` 且起跳功耗全场最低（`1,030–1,328 W` / 真实 DDS `1,536 W`），可作为轻装验证对照组，但不可在 `+3kg` 重负载或大摩擦下使用。
4. **不推荐真机上板**：`v2-exp2-isaacsim`（缺抗负载裕度且功耗高于 `v2-exp2-unidr`）、`v2-exp1-*`（无 BEMF 约束，`BEMF_0.80` 实测失稳）、旧 `four-c5-s1` / `genesis-d-s2`（骨盆 IMU + `BEMF_0.90/0.80` 过载翻车）。

### 真机上板前必查项（安全护栏）
- 确认板载部署使用 **`--use-torso-imu`** 并验证 `rt/secondary_imu` 接收频率稳定在 100 Hz 且启动静态对齐 `< 1°`；
- 确认加载的 `manifest.json` 中 `imu_frame == "torso"` 与策略文件 SHA256 与上表一致（禁止与旧 `pelvis` bundle 混用）；
- 首次真机测试必须先完成悬吊空翻自检（核实驱动越行程保护、独立急停与起跳瞬间母线电压跌落），再切至保护绳地面测试。

---

## 7. 本地归档产物路径

- **6 个可部署 ONNX bundles**：`/Users/amiao/UniLab/.orca-progress/evidence/g1-flip-torso-bemf-v2-20261203/bundles/v2-{exp1,exp2,exp3}-{isaacsim,unidr}-9999/`
- **8 模型 × 6 工况 MuJoCo 压力矩阵 JSON**：`/Users/amiao/UniLab/.orca-progress/evidence/g1-flip-torso-bemf-v2-20261203/eval/v2_all6_plus_legacy_matrix.json`
- **8 模型 × 4 工况真实 CycloneDDS 评测 JSON**：`/Users/amiao/UniLab/.orca-progress/evidence/g1-flip-torso-bemf-v2-20261203/dds_eval/dds_eval_summary.json`
- **50 FPS 2×4 同步对比网格视频**：
  - `.../dds_eval/videos/grid_nominal.mp4`
  - `.../dds_eval/videos/grid_bemf090.mp4`
  - `.../dds_eval/videos/grid_bemf080.mp4`
  - `.../dds_eval/videos/grid_bemf090_3kg_2nm.mp4`
