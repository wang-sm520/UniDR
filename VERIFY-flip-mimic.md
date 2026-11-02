# G1 后空翻 Mimic 验证记录

任务来源：仓库根目录 `TASK-flip-mimic.md`。工作分支：
`claude/g1-flip-mimic-20261102`，基线 `8763f24`。本任务只做 smoke，
不推送、不启动正式训练，不修改其他工作树、只读参考仓库或共享缓存。

归属遵循 [ADR-0003 配置 owner](docs/sphinx/source/adr/ADR-0003-task-owner-and-config-compose-contract.md)、
[ADR-0005 观测契约](docs/sphinx/source/adr/ADR-0005-unified-obs-critic-env-and-ipc-contract.md)、
[ADR-0006 NumPy managers](docs/sphinx/source/adr/ADR-0006-community-manager-api-on-numpy-runtime.md)
与 [ADR-0007 后端边界](docs/sphinx/source/adr/ADR-0007-unisim-extraction-boundary.md)。
本任务说明已授权新 profile、动作时序及四后端 DR；不新增训练器或绕过 backend 接口。

## 执行与验收

按 2.1–2.8、3、4 顺序推进，每阶段单独提交。以下记录随实际验收更新；
未列出成功结果的项目均不视为通过。

### 旧 owner 基线

在实现前运行（均退出码 0）：

```bash
source logs/flip-mimic-20261102/environment.sh
export UV_CACHE_DIR=$PWD/logs/flip-mimic-20261102/uv-cache
uv run --no-sync python scripts/train_unidr.py task=g1_flip_tracking/unidr_single_gpu_g157 --cfg job --resolve > logs/flip-mimic-20261102/baseline/unidr_single_gpu_g157.yaml
uv run --no-sync train --algo ppo --task g1_flip_tracking --sim genesis --profile g157 --cfg job --resolve > logs/flip-mimic-20261102/baseline/genesis_g157.yaml
```

最终实现后再次解析并逐字节比较。共享虚拟环境仅用于读取和运行，UV 缓存落在本工作树。

### 2.1 带过渡段的新参考（本节所在提交）

新增 `scripts/make_flip_leadin.py`、对应单测与
`src/unilab/assets/motions/g1/flip_360_001__A304_leadin.npz`。
模型确认是原转换脚本使用的 `robots/g1/scene_flat.xml`（包含 `g1.xml`），
31 个 body，0=world、1=pelvis，29 个关节为 SDK 顺序。
原 npz 和网格在本工作树缺失，已从现有资产只读复制到本工作树；未覆盖原文件。

| 验收 | 实测 |
| --- | --- |
| 原 225 帧全部 FK 最大位置误差 | 1.0685671e-7 m（门槛 1e-4） |
| 原 225 帧全部 FK 最大姿态角误差 | 1.5769907e-7 rad（门槛 1e-3） |
| 总帧数 / 频率 / 帧数时长 | 350 / 50 Hz / 7 s |
| 原片段区间 | 新参考第 75–299 帧 |
| 原片段 6 个数据字段逐元素相等 | 全部是，3 个速度字段最大差均 0 |
| 站姿最低脚碰撞体 / 骨盆高度 | 2.95e-17 m / 0.78420218 m |
| 第 25 帧接缝关节 / 骨盆位置跳变 | 0 / 0 |
| 第 75 帧接缝关节 / 骨盆位置跳变 | 0.00131464 rad / 1.65701e-5 m |
| 第 300 帧接缝关节 / 骨盆位置跳变 | 0 / 0 |
| 站姿与保存的 SDK 数组 / YAML 映射 | 均逐元素相等 |

生成命令：`uv run --no-sync python scripts/make_flip_leadin.py --render-dir logs/flip-mimic-20261102/leadin --report logs/flip-mimic-20261102/leadin/verification.json`。
`uv run --no-sync pytest -q tests/envs/test_flip_leadin.py tests/envs/test_motion_interpolation.py`：
9 passed；新增脚本与测试 ruff 通过。重复生成后 `cmp` 完全相同。
日志/数字见 `logs/flip-mimic-20261102/leadin/verification.json`，
图片为同目录 `frame_{000,025,050,075}.png`（正面与侧面）。

### 2.2 新观测

新增 `common/mimic_observations.py`，由观测 manager 的可选 `history_lags`
管理非连续历史，旧 `history_length` 的 oldest-first 语义不变。共享新 owner
`unidr_mimic.yaml` 在本阶段开始逐项配置，后续阶段继续补齐。
真实 MuJoCo 环境 actor=839、critic=286，8 项按任务表顺序排列：
232、48、24、21、21、203、203、87。critic 保留旧特权项，corruption=false。

未来窗口按 `[-8,-4,-2,0,1,2,3,4]`，每个时间点的全部分量连续存放；
超出当前 clip 时夹到该 clip 首末。根是 pelvis，不改变 critic/reward 的 torso 锚点。
rot6d 是现有 UniLab 的 `[R00,R01,R10,R11,R20,R21]`。
参考位置差只用参考 t 的 yaw，机器人当前姿态只用于未来参考姿态项。

历史按 `[0,1,2,3,4,8,16]`（当前在前），容量17；动作历史为 `[0,1,2]`、容量3，
保留 raw policy outputs。处理顺序 raw→noise→clip→scale→history。
读取旧槽不重新采噪；reset 后以当前处理后的帧填满所有槽，raw action 填0。
partial reset 只 backfill 指定行，不推进其他环境；重力 bias 每回合重采、固定至下一次reset。

真实环境检查：`uv run --no-sync pytest -q tests/envs/test_flip_mimic.py`，
1 passed，日志 `logs/flip-mimic-20261102/obs-integration.log`。
额外运行 `uv run --no-sync pytest -q tests/managers/test_observation_history_lags.py tests/managers/test_observation_buffers_noise.py tests/managers/test_observation_partial_reset.py tests/tasks/test_mimic_observations.py tests/training/test_sim2sim_resolver.py`：
95 passed，日志 `logs/flip-mimic-20261102/stage22-observation-tests.log`；
覆盖未来窗口边界、pelvis/torso 区分、参考 yaw、历史噪声、bias、partial reset、raw action
顺序与 Sim2sim 拒绝同维度不同 steps/lags。新增文件 ruff 通过。

### 2.3 起始状态和采样

复用现有 `sampling_mode: mixed`、`sampling_start_ratio: 0.3`，其余均匀采样全350帧；
均匀支路仍可能抽到0，理论概率为 `0.3+0.7/350=0.302`。
64,000 次固定种子抽样实测 **0.301703**，覆盖0–349全部范围。
pose 和 root velocity 使用既有范围；只补默认关闭的 `joint_velocity_range`，
零范围不消耗额外 RNG、保持旧行为。新 owner 的 joint pos/vel 扰动均 ±0.1，
关节速度扰动实测最大 **0.09999150 rad/s**。
新 owner 到 clip 末尾 timeout；旧 owner 不变。

命令：`uv run --no-sync pytest -q -s tests/envs/test_flip_mimic.py tests/envs/test_motion_loader.py tests/envs/test_motion_command_partial_reset.py`。
首次12 passed / 1 failed，失败是本树缺失已有 box motion；从主工作树只读复制
`sub3_largebox_003_boxconverted.npz` 后重跑 **13 passed**，日志
`logs/flip-mimic-20261102/stage23-tests-rerun.log`。原失败日志保留 `stage23-tests.log`。

### 2.4 动作延迟和平滑

新增默认 `delay=0, alpha=1` 的动作项，只有 mimic owner 使用1–3个物理子步延迟
与每回合 U[0.8,1.0] alpha。raw动作每控制步入队；每物理子步按 MimicLite
`ceil((delay-substep)/decimation)` 取历史，并执行
`applied += alpha * (delayed_raw - applied)`，再施加原 scale/offset 和编码器偏置。
reset 只清理选定环境，策略动作历史始终保存 raw 输出；目标不裁剪。

通过动作项可选能力预生成每子步控制，env 只调用已有公共 `backend.step(ctrl,1)`；
旧 owner 继续一次 `step(ctrl,sim_substeps)`，没有用 Isaac 不支持的 callback。
该方案会增加新 owner 的 IPC 调用次数，正式训练吞吐需要监督方评估；本任务仅 smoke。

真实 MuJoCo 集成检查3项通过；1280次 env/reset 抽样中 delay1/2/3 计数
**412/442/426**，alpha按[0.8,1.0]五等分计数 **270/243/257/257/253**，
同回合内保持不变。命令 `uv run --no-sync pytest -q -s tests/envs/test_flip_mimic.py`，
日志 `logs/flip-mimic-20261102/stage24-integration-sampling.log`。
四个训练后端的实测结果在第3节记录，不能以接口相同替代运行证据。
逐子步验收：`uv run --no-sync pytest -q tests/envs/test_mimic_action_timing.py`，
**6 passed**（delay1/2/3 × alpha0.8/1），记录真实 backend 收到的8次单子步控制，
验证低通递推、raw输出保留、partial reset隔离和超限目标不裁剪；日志 `stage24-timing.log`。
已有 Manager/action/NpEnv 回归 **143 passed**；首跑5项因Go2网格缺失失败，
只读复制已有Go2网格到本树后全过。日志 `stage24/regression{,-assets-restored}.log`。
新增返回类型的 mypy 错误已修复，最终 mypy、pyright、ruff 全过，日志同目录。

### 2.5 奖励

仅新 owner 的 `reward.motion_joint_pos.weight` 从0改为 **0.5**。
Hydra compose 后与 `unidr_g157` 整个 reward 字典比较，除这一数值外完全相同；
断言通过，日志 `logs/flip-mimic-20261102/stage25-rewards.log`。

## 待监督确认

1. MimicLite `tasks/observations/common.py` 中部分 `noise_std` 实为均匀半径或
   半区间，并非高斯标准差。本任务明确要求高斯，采用任务指定的高斯参数，
   不把它报告为与上游噪声分布完全相同。
2. MimicLite `JointPosition` 的 delay 单位是物理子步，reset 时采样整数
   `[1,3]`，alpha reset 时采样 `[0.8,1.0]` 并逐物理子步低通原始动作。
   “部署无延迟、alpha=1 在训练分布内”与严格 delay `[1,3]` 冲突：
   alpha=1 是连续分布边界，无延迟不在其支持集。采用指定训练参数，部署保持
   无人为延迟/滤波，并明确列为分布边界差异，不擅自扩大训练范围。
3. smoothstep 的静止端接原运动片段，保留原速度与静止末尾的要求导致接缝
   关节速度跳变 0.581654 / 0.392323 rad/s；新段使用每个 body 的
   `compute_motion_velocities`，原段位姿和速度原样保留，末尾 50 帧速度为零。
   没有为了平滑速度而改动原片段。
4. MimicLite 的历史噪声在新帧入库时加入，不在读出时重采；本实现相同。
   其 reset 对 gyro 每个槽独立加噪、joint history 用无噪当前值、gravity 用单个
   noisy current 填充。为复用已验证的 partial-reset 生命周期，本实现统一采用
   当前 noisy frame 填满；无噪部署与训练严格相同。高斯与 additive gravity bias
   按本任务要求，区别于上游球噪声/四元数偏差；其 rot6d 前两行也改为任务要求的
   UniLab 前两列约定。以上差异均为显式选择。
5. rewind 暂不实现（任务允许小改动做不了时说明）：MimicLite 在非首次、terminated
   且离片尾超过50帧时以0.8概率退25–124步，实际 dataset 回退/夹边界实现位于未提供的
   `any4hdmi` 依赖。直接插到 UniLab mixed sampler 会改变 frame0 占比和失败统计，
   也需要界定 clip wrap 与 autoreset；为保留明确的30%起点契约，采用已有 mixed/uniform，
   不把未经确认的回退规则带入本轮训练。
