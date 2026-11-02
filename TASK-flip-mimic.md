# TASK: G1 后空翻 tier-2（MimicLite 风格观测 + 训练鲁棒性 + 参数 DR）

执行者：Codex（gpt-6-astra）。监督/验收：Claude Opus。所有回报用中文写。

## 0. 背景（先读这些，再动手）

- 仓库：本工作树 `/home/wsm/wang-sm/UniDR-flip-mimic`，分支 `claude/g1-flip-mimic-20261102`，
  基于 `8763f24`。环境：`source logs/flip-mimic-20261102/environment.sh`（注意它设置了
  `CUDA_VISIBLE_DEVICES=` 为空，跑 GPU 任务时显式覆盖为 `CUDA_VISIBLE_DEVICES=0`）。
- 必读：`README_zh.md`「可部署 157 维配置与 G1 运行时」、`TASK-real-deploy.md`、
  `HANDOFF-real-deploy-20261102.md`、`deploy/README.md`。
- 现有 157 维后空翻配置：`src/unilab/conf/ppo/task/g1_flip_tracking/*_g157.yaml`。
  四源单卡入口 `scripts/train_unidr.py task=g1_flip_tracking/unidr_single_gpu_g157`
  （本分支四源 runner 要求正好 4 个 source；不要覆盖 `save_interval`）。
  单源入口 `uv run --no-sync train --algo ppo --task g1_flip_tracking --sim <backend> --profile g157`。
- 参考实现（只读）：`/home/wsm/wang-sm/ref/egalahad-mimic-lite`
  （`cfg/task/tracking-base.yaml`、`cfg/task/robot/g1.yaml`、`cfg/task/command/future_steps/short.yaml`、
  `cfg/task/observation/command/joint.yaml`、`mimic_lite/tasks/command.py`、`mimic_lite` 中的
  `JointPosition` 动作、`*_history` 观测、`ref_root_*_future*` 观测）。
- 为什么做：现有 157 维策略在 MuJoCo 里从参考第 0 帧起跳能成功，但第 0 帧在 PD 下站不稳；
  真机从吊架 FixStand 或从 unitree_rl_lab 行走站姿直接切换都失败。需要重新训练：参考动作前面
  加「行走站姿 → 第 0 帧」过渡段，并加入起始随机化、动作延迟、观测历史/噪声、参数 DR。

## 1. 硬性约束

- 只在本工作树里改代码。不要改/删其他工作树（`/home/wsm/wang-sm/UniDR-*`）、`ref/` 和 `~/.cache`
  里的任何东西。不要 `git push`。不要 kill 任何不是你自己启动的进程。
- 不要写 `rm -rf $VAR` 这类带变量的删除；需要新输出就用新目录。
- 不改变现有配置（`*_comparison`、`*_g157`、`g1_motion_tracking_deploy/*`、160 维 owner）的行为。
  新功能全部默认关闭，只在新 owner 中打开。用 Hydra `--cfg job --resolve` 对比改动前后
  `g1_flip_tracking/unidr_single_gpu_g157` 与 `genesis_g157` 的解析结果，必须完全一致（写进报告）。
- 目标角不裁剪（训练与部署一致，见 README）。机器人自碰撞保持关闭，不加自碰撞奖励。
- 只跑 smoke（小环境数、少轮数）。不要启动正式长训练，正式训练由监督方启动。
- 每完成一个阶段做一次小 commit（英文 commit message，结尾加
  `Co-Authored-By: Codex <noreply@openai.com>`）。

## 2. 要实现的内容

### 2.1 带过渡段的参考动作（新资产，不覆盖原文件）

新文件 `src/unilab/assets/motions/g1/flip_360_001__A304_leadin.npz`，格式与原文件完全相同
（键 `fps, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w`，50 fps，
body 0 是 world，body 1 是 pelvis，body 顺序与原文件相同）。生成脚本放 `scripts/make_flip_leadin.py`，可重复运行。

时间线：
1. 站姿保持 0.5 s：关节 = unitree_rl_lab 速度策略默认站姿（SDK/UniLab 关节顺序已保存在
   `/home/wsm/wang-sm/UniDR-real-deploy/logs/real-deploy-20261031/switch-from-stand/unitree_velocity_stand_sdk.npy`，
   也可从 `/home/wsm/wang-sm/ref/unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml`
   经 `joint_ids_map` 自己算并核对二者一致）；骨盆 = 第 0 帧骨盆的 yaw（roll/pitch 为 0），
   高度取「最低脚部碰撞体刚好触地」；xy = 第 0 帧骨盆 xy。
2. 过渡 1.0 s：smoothstep（3τ²−2τ³）从站姿插值到原片段第 0 帧（关节线性插值，骨盆姿态 slerp，骨盆位置线性插值）。
3. 原片段全部帧，原样保留。
4. 末尾保持 1.0 s 最后一帧（零速度）。

所有 body 位姿用 MuJoCo 正运动学由（骨盆位姿 + 关节角）算出，模型用 UniLab 生成原 npz 所用的 G1 MJCF
（自己确认是哪个文件）。速度用与 `src/unilab/tasks/motion_tracking/common/motion_loader.py` 中
`compute_motion_velocities` 一致的方式计算（或说明为何不同）。

验收（写进报告）：
- 用同一 FK 重算原 npz 的全部帧，`body_pos_w` 最大误差 < 1e-4 m，`body_quat_w` 最大角误差 < 1e-3 rad。
  不满足就先查清 body 顺序/模型，不要绕过。
- 新文件中原片段部分与原 npz 逐元素一致（位姿完全相同；速度如果重算，给出差异）。
- 过渡段首末与站姿/第 0 帧连续：关节最大跳变、骨盆位置跳变打印出来。
- 用 `deploy/tools/render_pose_compare.py` 或类似方式渲染第 0、25、50、75 帧的图存到
  `logs/flip-mimic-20261102/leadin/`，供监督方查看。

### 2.2 新 actor 观测（MimicLite 风格，全部可在真机上获得）

在 UniLab 中新增观测项（放在合适的 mdp 模块里，带单元测试），未来/历史步固定为：
`future_steps = [-8, -4, -2, 0, 1, 2, 3, 4]`，`history_steps = [0, 1, 2, 3, 4, 8, 16]`（控制步，50 Hz）。

| 项 | 维度 | 定义 |
|---|---|---|
| `ref_joint_pos_future` | 8×29 | 参考关节角在 t+k 帧（超出片段时夹到首/末帧） |
| `ref_root_ori_future_b` | 8×6 | 参考骨盆姿态在 t+k 帧，表达在**机器人当前骨盆**坐标系下，rot6d（与现有 `motion_anchor_ori_b` 的 rot6d 约定一致） |
| `ref_root_pos_future_local` | 8×3 | 参考骨盆位置 (t+k) − (t)，旋转到**参考自身** t 帧的 yaw 坐标系 |
| `root_ang_vel_history` | 7×3 | 骨盆陀螺仪（`pelvis_gyro`，与 157 维一致） |
| `projected_gravity_history` | 7×3 | 骨盆投影重力；噪声 std 0.01，外加每回合固定 bias（std 0.03，reset 时重采） |
| `joint_pos_history` | 7×29 | 与现有 157 维 `joint_pos` 相同约定 |
| `joint_vel_history` | 7×29 | 与现有 157 维 `joint_vel` 相同约定 |
| `prev_actions` | 3×29 | 最近 3 步策略原始输出 |

噪声（高斯 std，按 MimicLite `tracking-base.yaml`）：ref_root_pos 0.002、ref_root_ori 0.02、ref_joint_pos 0.01、
ang_vel 0.2、projected_gravity 0.01（+bias 0.03）、joint_pos 0.01、joint_vel 0.5。确认 MimicLite 噪声是加在
历史中每一帧上还是只加在当前帧，照它的做法，并在报告里写明。

必须写清楚并在单元测试中固定的语义：
- 每项内部的排列顺序（例如 `[k0 的全部分量, k1 …]`）和历史顺序（lag 0 在前还是在后）。
- reset 后历史缓冲区如何填充（用当前帧填满，还是 0）。部署端必须一模一样。
- 观测在 noise/clip/scale 之后进入历史，还是历史存原始值、取出时加噪。
- 非连续 lag 需要长度 17 的环形缓冲；跨回合必须正确重置（autoreset 的 env）。

critic 不变（保留现有特权观测），但不加噪声。
最终 actor 维度 = 232+48+24+21+21+203+203+87 = **839**。如果实现中维度不同，停下来在报告里解释。

### 2.3 起始状态与采样

- 回合起点：`p_start = 0.3` 的回合从新参考的第 0 帧（站姿）开始，其余按现有 adaptive/uniform 方式在全片段采样。
  先看 `MotionCommand` 已有的 sampling mode（start/clip_start/uniform/adaptive/mixed）能否直接组合；
  只有不能时才加代码。
- rewind（MimicLite `rewind_prob 0.8`、`rewind_steps_range [25,125]`）：读 `mimic_lite/tasks/command.py` 搞清楚语义，
  能以小改动实现就做（默认关闭，新 owner 打开）；做不了就在报告中说明原因，不要硬做。
- 初始扰动（MimicLite 值）：pose x/y ±0.05、z ±0.01、roll/pitch/yaw ±0.1；速度 x/y/z ±0.2、roll/pitch/yaw ±0.5；
  关节角噪声 0.1、关节速度噪声 0.1。使用 `MotionCommand` 已有的 `pose_range/velocity_range/joint_position_range` 等字段。

### 2.4 动作延迟与平滑

按 MimicLite `JointPosition(min_delay=1, max_delay=3, alpha_range=[0.8,1.0])`：先读其实现，确认 delay 的单位
（物理子步还是控制步）和 alpha 的含义（每回合采样？对目标做一阶低通？），在 UniLab 动作项中实现同样语义，
每个 env 在 reset 时采样，默认关闭。四个后端都要生效（动作项应与后端无关，确认这一点）。部署端不做延迟/滤波
（alpha=1、无延迟落在训练分布内），在报告中确认这一点成立。

### 2.5 奖励

现有 flip 的 `motion_joint_pos` 权重为 0，新 owner 设为 0.5。其余奖励不变。

### 2.6 参数 DR

从已在四个训练后端验证过的舞蹈 owner（`src/unilab/conf/ppo/task/g1_motion_tracking_deploy/unidr*.yaml`）
移植事件配置，并对齐 MimicLite 的范围：脚/手腕摩擦 0.3–1.6、pelvis/torso 质量 ×[0.9,1.1]、pelvis/torso COM ±3 cm、
关节零位偏置 ±0.01 rad（`RandomizeEncoderBias` 或等价）、根速度推扰每 4–6 s（x/y ±0.2、z ±0.1、roll/pitch ±0.2、
yaw ±0.4）。kp/kd、armature 随机化只有在四个后端都能确认真正生效时才加，否则不加并说明。
**每个后端**都要用读回参数的方式证明事件确实生效（例如 reset 后读质量/摩擦/COM），输出一张表：
事件 × 后端 → 生效/不支持/报错。不支持的不允许静默跳过。

### 2.7 新 owner（profile 名 `mimic`）

在 `src/unilab/conf/ppo/task/g1_flip_tracking/` 新增，结构仿照 `*_g157`：
- `unidr_mimic.yaml`（共享：新参考、新观测、采样、延迟、奖励、DR）
- `unidr_{isaacsim,isaacgym,genesis,motrix}_mimic.yaml`
- `unidr_four_gpu_mimic.yaml`、`unidr_single_gpu_mimic.yaml`（四源，默认 10000 轮）
- 单源 `{genesis,motrix,isaacsim}_mimic.yaml`（4096 env、10000 轮、`save_interval: 500`），
  使 `train --task g1_flip_tracking --sim <b> --profile mimic` 可用。
episode 长度要覆盖新参考全长（0.5+1.0+原片段+1.0 s）。

### 2.8 导出与部署运行时

- `scripts/export_motion_policy.py` / `src/unilab/training/motion_export.py`：manifest 中记录新观测布局，
  每项要写明 `name, size, steps/lags, 顺序约定, reset 填充方式`，以及参考文件（导出新参考 npz）。
- `deploy/unidr_g1_deploy`：`bundle.parse_layout` 支持新项；`ObservationBuilder` 实现未来窗口与非连续历史
  （环形缓冲、reset 语义与训练一致）；控制器从 LOCO/FIXSTAND 进入 MIMIC 时重置历史。
  旧的 154/157 维 bundle 行为不变（现有测试必须照样通过）。
- 部署 venv：按 `deploy/README.md` 在本工作树建 `deploy/.venv`（unitree_sdk2_python 在
  `/home/wsm/wang-sm/ref/unitree_sdk2_python`）。离线装不上就用
  `/home/wsm/wang-sm/UniDR-real-deploy/deploy/.venv/bin/python` 并设置 `PYTHONPATH=$PWD/deploy`，并在报告中写明。
- `deploy/tools/record_golden.py` 支持新任务；生成 smoke checkpoint 的 golden，并让
  `UNIDR_DEPLOY_CASES=bundle=golden pytest deploy/tests` 覆盖新 bundle：
  无噪声时每个观测项误差 < 1e-4，ONNX 与训练 actor 动作误差 < 1e-4。专门测一次「autoreset 之后」的若干步。

## 3. Smoke 验证（全部做完、全部记录）

在 `logs/flip-mimic-20261102/` 下保存日志：
1. `pytest` 跑新增的 UniLab 单元测试 + 与改动相关的已有测试。
2. Hydra 解析：新 owner 解析成功；旧 owner 解析结果与改动前一致（diff 为空）。
3. 单源 smoke：genesis、motrix、isaacsim 各 `algo.num_envs=64 algo.max_iterations=20`（Isaac Sim 可以更小）；
   打印 actor/critic 维度、每回合起始帧分布（确认约 30% 在第 0 帧）、延迟/alpha 的采样直方图。
4. 四源 smoke：`scripts/train_unidr.py task=g1_flip_tracking/unidr_single_gpu_mimic algo.num_envs=2 algo.max_iterations=2`，
   新输出目录。Isaac Gym 只能在 3090 上跑。
5. 参数 DR 生效表（2.6）。
6. 导出 smoke checkpoint → golden → 部署 parity 测试；跑 `deploy/tests` 全部测试（旧 case 也要过）。
7. 部署运行时 + MuJoCo：用 `deploy/tools/sim2sim_video.py` 跑一次新 bundle（smoke 策略不会翻，只验证流程不报错、维度正确）。

## 4. 交付

- 最后写 `VERIFY-flip-mimic.md`（中文，提交进分支）：每一节做了什么、对应 commit、所有验收数字、
  命令和日志路径、偏离本说明的地方及原因、没做成的事情。不要夸大：没测过的写“未测”。
- 不确定的设计点（尤其是 MimicLite 语义）写在报告的「待监督确认」一节，而不是自己猜一个就悄悄往下做。
