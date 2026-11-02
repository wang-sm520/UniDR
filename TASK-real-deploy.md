# G1 舞蹈策略真机部署：控制器、对拍与 DDS 仿真（2026-10-31）

## 用户请求与范围

用户要求参考 unitree_rl_lab，完成：(1) 部署控制器；(2) 与仿真导出样本对拍；
(3) 在 MuJoCo 里通过 DDS 跑同一份部署代码；并根据已有仿真工作给出真机实验方案。

- worktree `/home/wsm/wang-sm/UniDR-real-deploy`，分支 `claude/g1-real-deploy-20261031`，起点 `d59e717`。
- 策略：四源 + 参数 DR 舞蹈 `model_9999.pt`（SHA256 `51bb94d3…`），导出包
  `UniDR-motion-deploy-dr/logs/motion-deploy-dr-20261015/formal/bundle`（manifest 哈希全部核对通过）。
- 未修改训练、后端、评测代码与历史产物；未安装到共享 venv（部署用 `deploy/.venv`）；未提交、未推送。
- 参考仓库只读克隆在 `/home/wsm/wang-sm/ref/`：unitree_rl_lab `4960b84`、unitree_mujoco `1eb6642`、
  unitree_sdk2_python `814556d`。
- 未在真机上运行。

## 实现（`deploy/`，不依赖 UniLab）

| 文件 | 作用 |
|---|---|
| `unidr_g1_deploy/bundle.py` | 读取并校验导出包：任务名、154 维布局与每项 owner、关节顺序 = SDK 顺序、动作公式、normalizer 内嵌、文件 SHA256；参考动作按 MuJoCo 刚体顺序（0 world、1 pelvis），用腰部 FK 自动确认躯干刚体（16，误差 1.6e-15） |
| `unidr_g1_deploy/observation.py` | 由 IMU 与编码器拼 154 维观测；躯干朝向 = 骨盆 IMU × Rz(腰 yaw) Rx(roll) Ry(pitch)；开始时 yaw 对齐 |
| `unidr_g1_deploy/controller.py` | 与通信无关的状态机（PASSIVE/FIXSTAND/MIMIC/END），500 Hz tick、50 Hz 策略、零阶保持；安全降级；逐步日志 |
| `unidr_g1_deploy/sdk_io.py` | unitree_hg LowState/LowCmd、CRC、mode_machine、lowcmd 占用检查、MotionSwitcher 释放 |
| `unidr_g1_deploy/run.py` | 真机/仿真入口，遥控器与键盘、脚本事件、日志 |
| `unidr_g1_deploy/inspect.py` | 只读检查（不发命令） |
| `unidr_g1_deploy/sim.py`、`bridge.py` | MuJoCo 机器人替身（每子步 PD；位置执行器或显式电机 PD）与 DDS 实时仿真桥（遥控脚本、虚拟吊架、真值日志） |
| `tools/record_golden.py` | 在 UniLab 环境内录制名义回放的原始传感器量 + 观测 + 动作 |
| `tools/lockstep.py`、`sim2sim_dds.sh`、`analyze_run.py` | 闭环对拍、DDS 一键运行、指标 |
| `tests/` | 22 项：对拍、FK 与 MuJoCo 模型一致、rot6d、yaw 对齐不变性、篡改检测、状态机与安全、遥控编码、收尾段、力矩模式步长 |

unitree_rl_lab 与本策略的观测结构完全同构（6 项、rot6d 约定、躯干 FK、kp/kd 与 scale 同为一套），
但关节顺序（IsaacLab 交错 + `joint_ids_map`）、参考格式（60 Hz CSV、有限差分速度）、默认姿态不同，
所以没有直接套用它的 C++ `State_Mimic`。

## 验证结果

产物在 `logs/real-deploy-20261031/`（git 忽略）。

**第 2 步：逐项对拍**（金标准：UniLab MuJoCo 名义回放 869 步，`golden/golden_mujoco_nominal.npz`）

| 检查 | 结果 |
|---|---|
| 给定 UniLab 同一躯干朝向，重建 154 维观测 | 6 项全部 < 2e-5 |
| 用真机式当前传感器 | 除躯干朝向 6 维（最大差约 0.013）外全部 < 2e-5 |
| ONNX vs 训练 PyTorch actor，869 步 | < 1e-4 |
| 腰部 FK vs MuJoCo 模型 50 组随机姿态 | < 1e-12 |

UniLab 的 MuJoCo 后端在 `mj_step` 后读取的刚体位姿/速度（骨盆、陀螺、躯干）比 qpos/qvel 滞后一个
5 ms 子步（后端 docstring 已写明）。真机读的是当前 IMU，这不是部署端误差。

**闭环对拍**（`lockstep/`，部署控制器 + 独立 MuJoCo，同一 MJCF，4×5 ms 子步）

| 配置 | 结果 |
|---|---|
| 复刻 UniLab IMU 时序 | 前 50 步观测差 3.8e-6、动作 2.4e-6、关节 1.7e-7；完成 869 步，RMS 0.1009（金标准 0.0995） |
| 真机式当前 IMU | 完成，RMS 0.1009，骨盆最低 0.649 m |
| 2 ms 步长：UniLab 模型位置执行器 / 显式电机 PD；Unitree 官方模型显式电机 PD | 均完成，RMS 0.1011 / 0.1007 / 0.1013 |

**第 3 步：DDS 实时全流程**（遥控 L2+上 → FixStand → 4.5 s 放吊架 → R1+X → 整段 → 阻尼）

| 模型 | 完成 | 关节 RMS（腿/臂） | 最大倾角 | 骨盆最低 | 传感器延迟 p99 | 推理 p99 | 超时 |
|---|---|---|---|---|---|---|---|
| UniLab `scene_flat.xml`，位置执行器，5 ms | 869/869 | 0.107（0.098/0.122） | 0.380 | 0.649 m | 0.78 ms | 0.21 ms | 0 |
| Unitree 官方 `scene_29dof.xml`，电机 PD，2 ms | 869/869 | 0.119（0.124/0.124） | 0.393 | 0.638 m | 0.80 ms | 0.22 ms | 0 |

实时运行有进程调度带来的非确定性，同配置两次 Unitree 官方模型 RMS 为 0.111 和 0.119。

## 发现（影响真机实验）

1. **结尾接管不可靠**（`ending/`）。片段结束后：插值回站姿 + FixStand 增益，约 1 s 内倾倒；
   追加合成的"平滑回第 0 帧站姿再保持"参考（`--settle`），1.0 s 过渡保持 20 s 成功一次，1.5/2.0 s 过渡和
   2 ms 步长都在保持期倾倒。参考动作开场后没有平稳段（关节速度 RMS 一直 ≥ 1.2 rad/s），无法截短。
   真机先用 `--end-mode passive` + 吊架。
2. **参考动作自穿模**：排除相距 ≤ 2 节的连杆后，129/870 帧有碰撞体穿透：左手腕–左髋最深 43 mm、
   双手腕 27 mm、右手腕–右髋 7 mm，集中在 3–15 s。训练源关闭了自碰撞，真机上手会碰到身体。
3. 显式电机 PD 在 5 ms 步长下发散，2 ms 下正常；真实电机 PD 在驱动器内高频运行。

## 真机实验方案（建议）

### 实验要回答的问题

仿真研究里每个结论都是"在没参与训练的仿真器上测"。真机就是最终的未见域。真机实验应当和仿真的
held-out 协议同构：**同一任务、同一观测/动作接口、同一预算，只改变训练源组合，在真机上用同一协议评测**，
再把真机成绩和各策略的仿真 held-out 成绩对照（仿真到真机的差距、排名是否一致）。

### 需要的策略（训练前固定，全部用 154 维部署接口和当前舞蹈参考）

| 组 | 训练源 | 参数 DR | 现状 |
|---|---|---|---|
| M | Isaac Sim + Isaac Gym + Genesis + Motrix | 有 | 已有（`51bb94d3`） |
| S | 单仿真器（建议 MuJoCo，即原 UniLab deploy 配方；或 Isaac Sim） | 有 | 需训练 |
| M0 | 四源 | 无 | 需训练（把多仿真器与参数 DR 的作用分开） |

可选：四个单源各一个（复刻仿真的 leave-one-out 结构）。每组至少 2 个训练种子（仿真研究已注明单种子的局限）。
单源总环境数同为 4096、10000 轮。按容量测试外推，四源每次约 27 h。

### 阶段

1. **接入检查（每次换机器人/固件做一次）**：调试模式下机器人吊着，运行 `inspect`：逐个关节手动转动，
   核对名字、正负号、限位；倾斜机器人核对 IMU 倾角和朝向；核对遥控按键；`mode_machine` 应为 5（腰部未锁）。
2. **吊架、脚离地**：只做 FIXSTAND，确认插值平稳、没有振荡；再在空中跑一段 MIMIC（只看方向和幅度是否合理，
   不判成败）。
3. **吊架放松、脚着地**：绳子留 5–10 cm 余量，整段 + `--end-mode passive`。连续 3 次成功后再进入正式试验。
4. **正式试验**：每个策略 10 次（和仿真每个后端 10 次一致）；顺序按 ABBA 或随机区组，抵消电池电压和电机
   温度的漂移；两次之间冷却到电机最高温度低于设定阈值（日志里有温度）；记录电池电压、地面材质、
   固定机位视频；判定成败的人不知道当前是哪个策略。

### 指标（与仿真一致的部分直接用 `analyze_run.py`）

- 完成：整段跑完，期间没有触发安全降级，没有被吊架承重（由操作员标注）。
- 首次失败时刻和原因。
- 关节 RMS：机器人到达状态 vs 参考帧，与仿真定义相同（腿/腰/臂分组）。
- 最大骨盆倾角、动作幅值、电机温升、力矩估计峰值。
- 可选：动作捕捉得到根部/末端误差（仿真里的 MPJPE、根误差）。

### 先决问题与风险

- 结尾：真机必须靠吊架接住。要做无吊架演示，需要在训练参考里加入收尾到站姿的一段并重训全部组
  （要改训练数据，属于实验设计决定）。
- 自穿模：手腕会碰到髋和另一只手腕，可能损伤腕部电机或手。正式试验前建议修参考动作并重训；
  至少在阶段 2、3 时观察接触位置，并包住腕部。
- 未实测：`--hardware` 的 MotionSwitcher 释放；在机载 PC2（Jetson）上的运行时延；真机 IMU 坐标系
  （仿真里 IMU 与骨盆系一致）。阶段 1 会覆盖其中的 IMU 坐标系核对。

## 命令

```bash
source logs/real-deploy-20261031/environment.sh   # UniLab 侧（录制金标准）
uv run --no-sync python deploy/tools/record_golden.py CKPT logs/real-deploy-20261031/golden/golden_mujoco_nominal.npz --steps 869
deploy/.venv/bin/python -m pytest -q deploy/tests                                   # 22 passed
deploy/.venv/bin/python deploy/tools/lockstep.py --bundle B --model src/unilab/assets/robots/g1/scene_flat.xml \
    --golden logs/real-deploy-20261031/golden/golden_mujoco_nominal.npz --steps 869 --unilab-imu-timing --output X.json
deploy/tools/sim2sim_dds.sh B MODEL OUTDIR [position|torque] [DT] --end-mode passive
uv run --no-sync ruff format deploy && uv run --no-sync ruff check deploy          # 通过
```

全仓 `make check` / `make test` 未运行：本次只新增 `deploy/` 目录和本文件，没有改 `src/`、`vendor/`、`tests/`。

## 157 维接口与单源快速验证（2026-11-01）

用户决定：舞蹈和后空翻都改用 157 维 actor（舞蹈用来验证 sim2real 链路，后空翻用于最终验证多仿真器 DR），
先在 3090 上训练单仿真器 5000 轮，录 MuJoCo sim2sim 视频供检查；确认后迁移到 air-5090，两台机器并行跑消融。

### 接口

157 = 原 154 维部署接口 + `projected_gravity`（`unilab.envs.mdp.projected_gravity`，骨盆系下的世界 −z，
真机由骨盆 IMU 四元数计算），追加在末尾（偏移 154）。后空翻同时去掉 `motion_anchor_pos_b` 与 `base_lin_vel`，
陀螺改为 `pelvis_gyro`；critic 不变（保留仿真真值）。参照：BXI ELF3 前空翻（`bxi_controller_ros2` `58a382a`，
`com.bxi.forward_flip`）为 154 维同类项 + `projected_gravity` 共 157 维，无线速度、无锚点位置。

| 新配置 | 继承 | 改动 |
|---|---|---|
| `g1_motion_tracking_deploy/genesis_g157.yaml` | `unidr_genesis`（含 mass/COM/friction/push DR） | 4096 环境、5000 轮；actor 加重力投影 |
| `g1_flip_tracking/genesis_g157.yaml` | `unidr_genesis`（原后空翻对齐配置，无 DR 事件） | 4096 环境、5000 轮；actor 去两项、骨盆陀螺、加重力投影 |

训练入口：`uv run train --algo ppo --task <任务> --sim genesis --profile g157`（标准单后端 PPO；
本分支的同步多源训练器只接受四源）。原 154/160 维配置与模型不变。
`motion_export.py` 只放宽任务名检查以允许导出 `G1FlipTracking`。

### 冒烟验证

64 环境 × 2 轮：两个配置都能在 Genesis 上训练；导出得到 157 维输入，ONNX 误差约 1e-7；
通用金标准录制（`deploy/tools/record_golden.py`）对后空翻 224 步、舞蹈 869 步；部署对拍 36 项全部通过，
重力投影项与 UniLab 逐位一致（< 2e-5）。

### 正式训练

`logs/real-deploy-20261031/train-g157/`，systemd 服务 `unidr-g157-{dance,flip}-20261101`
（`KillMode=control-group`、`Restart=no`），两者同卡并行：舞蹈约 4.2 s/轮、后空翻约 3.6 s/轮。
`postprocess.sh` 在训练结束后执行：导出 → 金标准 → 对拍测试 → MuJoCo 录像
（`tools/sim2sim_video.py`：部署运行时闭环驱动 UniLab `scene_flat.xml`，从参考第 0 帧开始，片段后保持末帧 3 s，
青色半透明为参考；后空翻另录关闭自碰撞版本）。

### 部署运行时改动

按 manifest 布局组装观测（支持 154/157 维、舞蹈/后空翻），拒绝真机测不到的项；`--hold` 保持末帧；
`--max-tilt 0` 关闭倾角保护（后空翻经过倒立，真机需要按阶段判断的保护，尚未实现）。

### 迁移到 air-5090（待用户确认视频后执行）

air-5090 上 `~/wang-sm/UniDR` 停在 `1ac99d4`（`main`，远程 `wang-sm520/UniDR`），GPU 被另一训练占用约 28.5 GB，
磁盘剩余约 74 GB。本分支基于 `d59e717`，与统一物理分支（`ca365e3` 一系）是两条线；消融若要用统一物理和单源/多源训练器，
需要把 157 维配置迁到统一物理分支后再同步两台机器。

2026-11-01 用户改为只训后空翻：`unidr-g157-dance-20261101` 在第 157 轮手动停止（仅有 `model_0.pt`，不作为结果，
见 `train-g157/dance-STOPPED.md`）；`postprocess.sh` 改为只处理后空翻（原版保留为 `postprocess.both.sh.orig`）。
后空翻单独占卡后约 2.4 s/轮。

### 157 维后空翻单源结果（Genesis，5000 轮，`model_4999.pt`）

- 训练域末期：每回合跑满 500 步，`error_anchor_rot` 0.0455、`error_body_pos` 0.0228 m、`error_joint_pos` 0.364 rad。
- 导出 157 维，ONNX 误差 2.4e-6；对拍测试 42 项通过（含本模型、两个冒烟模型和 154 维舞蹈）。
  一项测试初次失败：后空翻腰部速度大，UniLab 躯干朝向滞后一个子步造成的 anchor 差达 0.077，超过按舞蹈定的 0.05；
  改为验证“差异由一个子步滞后解释”（滞后 FK 去掉大部分差异），原日志 `parity-tests.log` 保留，重跑见 `parity-tests-rerun.log`。
- Genesis 回放（`uv run eval ... --sim genesis --profile g157`，`flip/play_video.mp4`）：完成后空翻并站稳。
- MuJoCo 闭环（部署运行时，`video-flip-mujoco*`）：转体不足，后仰倒地；片段关节 RMS 0.72（自碰撞开）/0.69（关），
  骨盆最低 0.21/0.18 m，结束未站立。1500 轮中间模型同样失败（`interim-1500/`）。
- 对照：旧物理配置下 160 维 Genesis 单源在 MuJoCo 的 5000 轮也失败（落地阶段，整段关节 RMS 0.484），8000–9500 轮才通过；
  四源联合 10000 轮通过（`UniDR-baselines-resume-10000` 评测报告，评测工具不同，仅作参考）。

## 迁移与双机实验（2026-11-01 晚）

提交 `02818dd`（本分支，未推送）。以 `git bundle`（`1ac99d4..claude/g1-real-deploy-20261031`，
SHA-256 `9fda0dac…6906`）经本机中转到 air-5090，在新 worktree `~/wang-sm/UniDR-g157` 检出，未改动原
`~/wang-sm/UniDR`。62 个忽略资产（G1 网格、后空翻参考）与 3090 逐个 SHA-256 一致；`uv.lock` 与 `1ac99d4` 相同，
复用其 `.venv`，导入路径由 `logs/real-deploy-20261101-air/environment.sh` 指向新 worktree。
air-5090 的 venv 无 Isaac Sim/Gym，GPU 被另一训练占用约 29 GB、利用率 99%，因此四源放在 3090。

新增后空翻 157 维配置：`unidr_g157`（公共观测）、`unidr_{isaacsim,isaacgym,genesis,motrix}_g157`、
`unidr_four_gpu_g157`、`unidr_single_gpu_g157`（单卡四源）、`motrix_g157`（Motrix 单源 4096 环境 10000 轮）。
冒烟：四源每源 8 环境 2 轮通过并可导出（同步清单一致性校验通过）；Motrix 单源在两台机器都通过并可导出。

| 机器 | 服务 | 实验 | 输出 |
|---|---|---|---|
| 3090 | `unidr-g157-flip-four-20261101` | 四源，每源 1024 环境，10000 轮 | `logs/real-deploy-20261031/four-g157-10000/` |
| 3090 | `unidr-g157-flip-genesis-resume-20261101` | Genesis 单源从 `model_4999` 续训到 10000 | `logs/real-deploy-20261031/train-g157/flip-resume-10000/` |
| air-5090 | `unidr-g157-flip-motrix-20261101` | Motrix 单源 4096 环境 10000 轮 | `~/wang-sm/UniDR-g157/logs/real-deploy-20261101-air/motrix-g157-10000/` |

三者预算同为 10000 轮、每轮 4096×24 个样本；Genesis 单源为续训（恢复优化器与 normalizer，重新开始回合）。

### 5090 能力边界与调整（2026-11-01 23:00）

用户暂停了 air-5090 上的 airdreamer 训练以释放显存。四源冒烟在 5090 上失败：Isaac Gym 工作进程报
`CUDA error: no kernel image is available`。原因：Isaac Gym 只支持 Python 3.8，其环境 `hsgym` 的 PyTorch 2.4.1+cu121
只含 sm_50–sm_90，RTX 5090 为 sm_120（需要 CUDA 12.8 的构建，Python 3.8 没有）。因此含 Isaac Gym 的实验只能在 3090 运行；
Isaac Sim 在 5090 正常（worker 通过 `UNISIM_ISAACSIM_HOME=~/.cache/unisim/isaacsim-atec51` 指向已有的
`atec_isaac51` 环境，Isaac Sim 5.1.0 / IsaacLab 0.54.2，与 3090 相同；原 `~/.cache/unisim/isaacsim` 未改）。

调整：四源继续在 3090；5090 新增 Isaac Sim 单源 157 维 10000 轮（`isaacsim_g157.yaml`，提交 `cc9d3bc`，
服务 `unidr-g157-flip-isaacsim-20261101`，输出 `logs/real-deploy-20261101-air/isaacsim-g157-10000/`）。
冒烟 64 环境 × 2 轮通过并可导出。

### 调度调整与监控（2026-11-01 23:10）

用户要求更多利用 5090。3090 上的 Genesis 续训在第 5295 轮停止，从 `model_5000.pt`（SHA-256 `5a1a292d…8546`，
已逐字节拷到 air-5090）在 5090 续训到 10000（服务 `unidr-g157-flip-genesis-resume-20261101`，输出
`logs/real-deploy-20261101-air/genesis-g157-resume/`）；3090 上 5000 之后的轮次弃用（`train-g157/flip-resume-10000-MOVED.md`）。
Genesis 在 5090 冒烟通过。3090 只剩四源，速度由约 8.7 提升到约 6 s/轮。

当前分配：3090 四源；air-5090 Motrix、Isaac Sim 单源与 Genesis 续训。两台机器各有只读状态脚本
`unidr_status.sh`；本会话每 30 分钟（:07/:37）由 Sonnet 子代理只读检查并汇报，会话结束即失效，最长 7 天。

### Genesis 单源 157 维 10000 轮结果（2026-11-02 约 02:10）

air-5090 续训完成（`model_9999.pt`，服务退出码 0）。air-5090 导出与金标准（`postprocess_air.sh`），复制到 3090
`logs/real-deploy-20261031/from-air/genesis-g157-resume/` 后对拍 30 项通过、录像。MuJoCo 闭环：自碰撞开/关
片段关节 RMS 0.685/0.681 rad，骨盆最低 0.195/0.163 m，结束倾角 1.43/1.33 rad，未站立；与 5000 轮（0.72/0.69）几乎相同。
画面：起跳高度明显低于参考，腾空不足、转体不足，后仰落地。

### Motrix 单源 157 维 10000 轮结果（2026-11-02 约 05:40）

air-5090 训练完成（`model_9999.pt`，退出码 0），导出与金标准后复制到 3090 `from-air/motrix-g157-10000/`，对拍 30 项通过。
MuJoCo 闭环：自碰撞开/关片段关节 RMS 0.701/0.743 rad，骨盆最低 0.072/0.063 m，结束倾角 1.73/1.88 rad，未站立。
画面：起跳与 Genesis 单源类似偏低，转体不足，落地后躺倒。

### Isaac Sim 单源 157 维 10000 轮结果（2026-11-02 约 12:00）

air-5090 训练完成（`model_9999.pt`，退出码 0），导出与金标准后复制到 3090 `from-air/isaacsim-g157-10000/`，对拍 30 项通过。
MuJoCo 闭环：自碰撞开/关片段关节 RMS 0.770/0.787 rad，骨盆最低 0.072/0.089 m，结束倾角 1.83/2.09 rad，未站立。
画面：腾空高度比 Genesis/Motrix 单源更接近参考，但转体不足，落地后躺倒。三个单源基线在 MuJoCo 中均未完成后空翻。

### 四源 157 维 10000 轮结果（2026-11-02 约 15:30 完成）

训练完成（`model_9999.pt`，退出码 0），systemd 后处理 `unidr-g157-four-postprocess-20261102` 全部成功：导出、金标准、对拍 30 项通过、视频。
MuJoCo 闭环：
- 自碰撞开：片段关节 RMS 0.343 rad（单源基线 0.685–0.770），完成转体并双脚落地、短暂站起，随后后仰倒地（骨盆最低 0.082 m，结束未站立）。
- 自碰撞关：片段关节 RMS 0.680，转体不足后仰倒地，与单源基线相近。
每种条件仅一次确定性回放，两种碰撞设置结果差别大，说明落地处于临界状态；需要多初态评测后才能下结论。

## 更正：之前的 MuJoCo 视频受部署运行时目标角裁剪影响（2026-11-02）

部署控制器把 PD 目标裁剪到 manifest 的软关节限位，UniLab 训练没有这个裁剪；后空翻策略在起跳时输出远超限位的目标
（|action| 最大 14–75）来获得峰值力矩，裁剪后起跳力不足、转体不足。证据：UniLab 原生 MuJoCo 金标准中 Genesis 10000 与四源
均落地站稳；`lockstep.py --unilab-imu-timing` 关闭裁剪后与金标准 224 步全程一致（观测 ≤ 4.6e-5、关节 ≤ 1.4e-6），开启裁剪则
第 10–50 步开始偏离并倒地（`clip-diagnosis/`）。新增 `ControllerConfig.clip_targets`（默认仍为 True）与工具参数
`--no-clip-targets`；此前带裁剪的单源/四源 MuJoCo 视频与指标作废。

不裁剪重录（`noclip-videos/`，自碰撞开/关，片段关节 RMS）：

| 模型 | 开 | 关 |
|---|---|---|
| Genesis 单源 5000 | 倒地，0.538 | 落地站稳，0.180 |
| Genesis 单源 10000 | 落地站稳，0.184 | 落地站稳，0.151 |
| Motrix 单源 10000 | 倒地，0.531 | 倒地，0.459 |
| Isaac Sim 单源 10000 | 倒地，0.427 | 倒地，0.439 |
| 四源 10000 | 落地站稳，0.118 | 落地站稳，0.109 |

真机含义：策略依赖超出限位的目标角来出力，硬件上需要决定是否裁剪；更稳妥的是在训练中加入同样的动作/目标裁剪，使仿真与真机一致。

## 不裁剪目标角、正面视频与起步方式（2026-11-02）

用户决定：之后都不做目标角裁剪。`ControllerConfig.clip_targets` 默认改为 False（仅作显式选项），`run.py`、
`sim2sim_video.py`、`lockstep.py` 默认不裁剪。正面视频（`front-videos/`）结论与侧面相同：四源与 Genesis 10000 落地站稳，
Motrix/Isaac Sim 单源失败。

真机式 DDS 流程（吊架 → FixStand → 放下 → 开始）中四源后空翻失败。离线定位（`start-sensitivity/`）：
- 从参考第 0 帧姿态静止开始（无 FixStand）：四源与 Genesis 10000 都成功；
- 放下吊架后用 FixStand 纯 PD 保持后空翻第 0 帧姿态：1–2 s 内倾倒（舞蹈第 0 帧姿态稳定，后空翻的不稳定）；
- 吊架上提前启动策略、先保持第 0 帧 1–2 s（新增 `--prehold`）再开始：离线成功，但实时 DDS 中仍失败——刚性固定骨盆时策略
  持续输出，关节误差从 0.13 增至约 1 rad，放下后摔倒。
- 起步关节误差敏感性（`tools/start_noise.py`，各 10 次）：±0.05 rad 四源 9/10、Genesis 10/10；±0.1 rad 四源 5/10、Genesis 7/10。
  后空翻训练配置的初始状态随机化全为 0（pose/velocity/joint 范围为 0）。

### 从行走模式直接切换后空翻（2026-11-02）

- 新增 `deploy/unidr_g1_deploy/locomotion.py`：按 unitree_rl_lab C++ 语义复刻其 G1 29 自由度行走（velocity）策略。
  观测 480 维 = 96 维 × 5 步历史；关节用 IsaacLab 顺序，经 `joint_ids_map` 映射到 SDK 顺序。
- 状态机新增 LOCO 状态（`--loco-policy`，遥控 L1+上 / 键盘 w）：可以从 LOCO 直接按 R1+X 启动后空翻，
  结束后用 `--end-mode loco` 回到行走。
- 新增 `tools/render_bridge.py`：用 DDS 仿真的真值数据渲染视频。

DDS 实测（UniLab 模型，`dds-walk-to-flip-four/`）：
- 放下吊架后，行走策略以零速度指令站稳：骨盆 0.788 m，倾角 0.02。
- 7.0 s 切换到四源后空翻。切换时与第 0 帧的关节误差 1.09 rad，约 2 s 后前倾倒地。

行走站姿与后空翻第 0 帧的差异（`switch-from-stand/pose_compare.npz`）：肩 yaw 分别差 1.11 / 0.78 rad，整体 RMS 0.29 rad。

离线测试（`tools/switch_from_stand.py`），四源与 Genesis 都是 0/6：
- 直接切换；
- 加 1–2 s 参考过渡后再切换。
