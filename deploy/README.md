# UniDR G1 部署运行时（`unidr_g1_deploy`）

把 `scripts/export_motion_policy.py` 导出的 154/157 维策略包（`G1MotionTrackingDeploy` 舞蹈或 `G1FlipTracking` 后空翻；
`manifest.json`、`policy.onnx`、`reference_motion.npz`）通过 unitree_sdk2py（DDS，`unitree_hg`）
跑在 Unitree G1 29 自由度上；同一份代码也能连 `bridge.py` 的 MuJoCo 实时仿真。
本目录不依赖 UniLab，可以单独拷到机器人或笔记本上运行。

设计参照 unitree_rl_lab `deploy/robots/g1_29dof`（Passive → FixStand → Mimic 状态机、
遥控器按键、躯干正运动学、yaw 对齐、rot6d 约定）。与它的区别：

| 项目 | unitree_rl_lab | 本运行时 |
|---|---|---|
| 关节顺序 | IsaacLab 交错顺序，`joint_ids_map` 映射到 SDK | 策略本身就是 SDK 电机顺序，不映射（加载时逐名核对） |
| 参考动作 | 60 Hz CSV，有限差分速度，插值 | 50 Hz `reference_motion.npz`，原样使用导出的速度和躯干朝向 |
| 观测/增益/scale | 写在 deploy.yaml | 全部取自 manifest，并校验观测布局、动作公式和文件哈希 |
| 开场姿态 | FixStand 固定姿态 + `time_start` | FixStand 插值到参考第 0 帧姿态 |

## 安装

```bash
cd deploy
uv venv --python 3.10 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -e /path/to/unitree_sdk2_python --no-deps   # editable：要用到它的 CRC .so
VIRTUAL_ENV=$PWD/.venv uv pip install -e ".[test]"
```

## 命令

```bash
B=/path/to/bundle
# 只读检查（不发电机命令）：核对关节名/正负号/限位、IMU、遥控器
.venv/bin/python -m unidr_g1_deploy.inspect --bundle $B --interface enp3s0
# 真机
.venv/bin/python -m unidr_g1_deploy.run --bundle $B --interface enp3s0 --hardware --end-mode passive
# 仿真：一个终端起仿真桥，另一个终端跑同一个 run（domain 1、lo）
.venv/bin/python -m unidr_g1_deploy.bridge --model ../src/unilab/assets/robots/g1/scene_flat.xml \
    --bundle $B --band-release 4.5 --remote-script "0.5:L2+up,5.0:R1+X" --output bridge.npz
.venv/bin/python -m unidr_g1_deploy.run --bundle $B --domain 1 --interface lo --script "30:quit"
# 一键：tools/sim2sim_dds.sh BUNDLE MODEL OUTDIR [position|torque] [DT]
# 指标：tools/analyze_run.py run-*.npz [--bridge bridge.npz]
```

遥控器（键盘输入在括号里，回车生效）：

| 按键 | 作用 |
|---|---|
| L2 + 上 [s] | PASSIVE → FIXSTAND：3 s 插值到参考第 0 帧姿态（FixStand 增益） |
| L1 + 上 [w] | FIXSTAND/END → LOCO：unitree_rl_lab 速度策略原地站立（需 `--loco-policy`） |
| R1 + X [g] | FIXSTAND/LOCO → MIMIC：从 FIXSTAND 需插值完成、骨盆倾角 < 0.35 rad、关节离起始姿态 < 0.3 rad；从 LOCO 只检查倾角；开始时对齐 yaw |
| L2 + B [p] | 任意状态 → PASSIVE（kp=0，kd=3 阻尼） |
| [q] | 阻尼 1 s，保存日志，退出 |

自动进入 PASSIVE：lowstate 超过 0.1 s 未更新、骨盆倾角 > 1.0 rad、观测或动作非有限值、任何异常。
目标关节角按策略输出原样发送，不裁剪到关节限位（与 UniLab 训练一致；后空翻起跳依赖超限目标角获得峰值力矩，裁剪会导致转体不足）。片段结束：`--end-mode passive`（阻尼，靠吊架接住，**真机推荐**）、
`stand`（插值回起始姿态，FixStand 增益；仿真里会倒，见下）或 `loco`（交回速度策略）。

日志 `run-*.npz`：每个策略步的观测、动作、目标、IMU、关节、电机温度/估计力矩、传感器延迟、推理耗时，
以及 `meta`（事件、配置、策略哈希、yaw 对齐量、控制周期超时次数）。

## 已验证（2026-10-31/11-01，3090 服务器，详见 `../TASK-real-deploy.md`）

- 与 UniLab 逐步对拍：给定相同传感器量，154 维观测每项误差 < 2e-5，ONNX 与训练 actor 动作误差 < 1e-4。
- 部署控制器 + 独立 MuJoCo 闭环：复刻 UniLab 的 IMU 时序时，前 50 步观测误差 3.8e-6、关节 1.7e-7。
- DDS 实时全流程（遥控脚本、吊架、FixStand、整段舞蹈）：UniLab 模型与 Unitree 官方 G1 模型都完整完成。
- **没有在真机上运行过**；`--hardware` 的 MotionSwitcher 释放流程未实测。

## 已知限制

- 舞蹈结束时参考速度约 8 rad/s，结束后任何接管方式（PD 站立、合成回站姿再由策略保持）在仿真中都不可靠，
  真机请用 `--end-mode passive` + 吊架。
- 参考动作有自穿模（手腕–同侧髋最深 43 mm、双手腕 27 mm，129/870 帧），训练源关闭了自碰撞。
- 仿真桥 `torque` 模式（显式电机 PD）要求步长 ≤ 2 ms。

## 157 维与后空翻（2026-11-01）

- 观测按 manifest 布局组装：支持 154 维和 157 维（末尾 `projected_gravity`），舞蹈与后空翻；
  `base_lin_vel`、`motion_anchor_pos_b` 等真机测不到的项会被拒绝。
- `--hold S`：片段后保持末帧 S 秒（零速度）。`--max-tilt 0`：关闭倾角保护（仅限吊架/仿真，后空翻需要）。
- `tools/record_golden.py CKPT OUT.npz`：任意导出任务的 UniLab 金标准；
  `UNIDR_DEPLOY_CASES=bundle=golden,... pytest deploy/tests` 对每组做对拍。
- `tools/sim2sim_video.py --bundle B --model scene.xml --view front|side`：部署运行时在 MuJoCo 闭环，
  输出带青色参考的视频和 `metrics.json`。

## 行走模式与起跳（2026-11-02）

- `--loco-policy DIR`：加载 unitree_rl_lab G1 29 自由度速度策略（`params/deploy.yaml` +
  `exported/policy.onnx`），按其 C++ 部署语义复现：IsaacLab 关节顺序经 `joint_ids_map` 映射、
  逐项 5 帧历史（旧在前，reset 时用当前帧填满）、`0.25 × action + offset`、SDK 顺序的 kp/kd。
  机器人可以先在 LOCO 原地站立，再按 R1+X 直接切到动作策略，全程不离开底层控制。
- `--prehold S`：片段前插入 S 秒第 0 帧，用于吊架起跳（MIMIC 先在吊架上保持起始姿态，放下后再开始）。
- 目标角默认不裁剪（`lockstep.py`、`sim2sim_video.py` 的 `--clip-targets` 仅作对照）。
- 工具：`start_sensitivity.py`、`start_noise.py`（起始扰动）、`switch_from_stand.py`（站姿直接起跳/
  插值过渡）、`render_pose_compare.py`（行走站姿与第 0 帧对比）、`render_bridge.py`（DDS 运行渲染）。
- 现状：157 维后空翻在 MuJoCo 中从参考第 0 帧起跳能完成，但第 0 帧在 PD 下不能静态站稳；
  吊架 FixStand 起跳和行走站姿直接切换在 DDS sim2sim 中都失败。真机起跳需要重新训练
  （带站姿→第 0 帧过渡段与起始随机化），**后空翻还没有上过真机**。
