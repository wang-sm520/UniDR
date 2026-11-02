# 交接：G1 真机部署链路 + 157 维后空翻多仿真器实验（2026-11-02 12:30）

完整过程记录在同目录 `TASK-real-deploy.md`（按时间追加）。本文件只写现状和下一步。

## 研究目标与用户决定

- 研究：用多仿真器作为域随机化（UniDR）提升 G1 高难动作的 sim2real。最终在真机上用**后空翻**验证；舞蹈只用来验证 sim2real 链路打通。
- 接口：舞蹈和后空翻都用 **157 维 actor**：
  - 前 154 维是部署接口：参考关节角/速度 58、躯干相对参考的 rot6d 6、骨盆陀螺 3、关节角 29、关节速度 29、上一步动作 29。
  - 末尾 3 维是 `projected_gravity`，由骨盆 IMU 姿态算出。
  - 去掉了真机测不到的 `base_lin_vel`、`motion_anchor_pos_b`；critic 保留仿真真值。
  - 参照 BXI ELF3 前空翻（`bxi_controller_ros2` `58a382a`），同为 157 维。
- 用户偏好：
  - 中文回复。
  - 含 Isaac Sim 的重任务优先放 5090。
  - 用 Sonnet 每 30 分钟只读监控训练。原会话里的定时器已删除，desktop 需要重新建。

## 代码

- **3090**：
  - worktree `/home/wsm/wang-sm/UniDR-real-deploy`，分支 `claude/g1-real-deploy-20261031`（基于 `d59e717`）。
  - 提交 `02818dd`（部署运行时 + 157 维配置）、`cc9d3bc`（Isaac Sim 单源配置）。
  - 未推送到 GitHub；之后追加到 `TASK-real-deploy.md` 的内容和本文件均未提交。
- **air-5090**：
  - worktree `~/wang-sm/UniDR-g157`，同一分支，停在 `cc9d3bc`，通过 git bundle 迁移；原 `~/wang-sm/UniDR`（`1ac99d4`）未动。
  - 环境脚本 `logs/real-deploy-20261101-air/environment.sh`，复用 `~/wang-sm/UniDR/.venv`。
  - Isaac Sim 工作进程走 `UNISIM_ISAACSIM_HOME=~/.cache/unisim/isaacsim-atec51`，指向 `atec_isaac51`。
- **部署运行时 `deploy/`**（独立包，独立 `deploy/.venv`，只在 3090 上有），内容：
  - 按 manifest 拼观测（154/157 维，舞蹈/后空翻）、ONNX 推理。
  - 状态机与安全降级。
  - unitree_sdk2py DDS 收发、MuJoCo DDS 仿真桥。
  - 只读检查工具 `inspect`。
  - `tools/`：`record_golden.py`、`lockstep.py`、`sim2sim_video.py`、`analyze_run.py`、`sim2sim_dds.sh`。
  - 测试命令：`UNIDR_DEPLOY_CASES=bundle=golden,... deploy/.venv/bin/python -m pytest -q deploy/tests`。
- **157 维配置**（`src/unilab/conf/ppo/task/`）：
  - 单源后空翻：`g1_flip_tracking/{genesis,motrix,isaacsim}_g157.yaml`，训练用 `uv run train --algo ppo --task g1_flip_tracking --sim <后端> --profile g157`。
  - 四源后空翻：`g1_flip_tracking/unidr_g157.yaml`、`unidr_<后端>_g157.yaml`、`unidr_single_gpu_g157.yaml`，训练用 `scripts/train_unidr.py task=g1_flip_tracking/unidr_single_gpu_g157 algo.num_envs=1024 algo.max_iterations=10000`。
  - 舞蹈：`g1_motion_tracking_deploy/genesis_g157.yaml`，训练曾手动停止，未使用。

## 当前在跑

| 机器 | systemd 用户服务 | 内容 | 状态（12:17） |
|---|---|---|---|
| 3090 | `unidr-g157-flip-four-20261101` | 157 维四源后空翻，每源 1024 环境，10000 轮 | 8073/10000，约 5.8 s/轮，预计 15:20 左右结束 |
| 3090 | `unidr-g157-four-postprocess-20261102` | 四源结束后自动执行：导出 → 金标准 → 对拍测试 → MuJoCo 视频（自碰撞开/关） | 等待中，日志 `four-g157-10000/postprocess.log` |

air-5090 已空闲：用户暂停了自己的 airdreamer 训练让出 GPU，该任务目前不在 GPU 上。

只读查询状态：
```bash
ssh 3090-ubuntu-22.04 'L=/home/wsm/wang-sm/UniDR-real-deploy/logs/real-deploy-20261031; $L/unidr_status.sh four:unidr-g157-flip-four-20261101:$L/four-g157-10000/train.log'
ssh 3090-ubuntu-22.04 'cat /home/wsm/wang-sm/UniDR-real-deploy/logs/real-deploy-20261031/four-g157-10000/postprocess.log'
```

## 已有结果

评测方式：157 维后空翻，部署运行时在 MuJoCo 里闭环驱动 UniLab `scene_flat.xml`，从参考第 0 帧开始，片段结束后保持末帧 3 s。

| 训练 | 片段关节 RMS（自碰撞开/关） | 骨盆最低 | 结束站立 | 现象 |
|---|---|---|---|---|
| Genesis 单源 5000 | 0.72 / 0.69 rad | 0.21 / 0.18 m | 否 | 起跳低、转体不足、仰面倒地；Genesis 域内回放能翻并站稳 |
| Genesis 单源 10000 | 0.685 / 0.681 | 0.195 / 0.163 | 否 | 同上 |
| Motrix 单源 10000 | 0.701 / 0.743 | 0.072 / 0.063 | 否 | 同上，最后躺倒 |
| Isaac Sim 单源 10000 | 0.770 / 0.787 | 0.072 / 0.089 | 否 | 腾空更接近参考，仍转体不足后躺倒 |
| 四源 10000 | 待出 | | | |

产物位置：
- 3090 `logs/real-deploy-20261031/` 下：
  - `train-g157/`：Genesis 5000 及其视频。
  - `from-air/{genesis-g157-resume,motrix-g157-10000,isaacsim-g157-10000}/`：每组含 bundle、golden、对拍日志、`video-mujoco*/side-reference.mp4` 与 `metrics.json`。
  - `four-g157-10000/`：四源，结果待出。
- air-5090 上的原始训练：`~/wang-sm/UniDR-g157/logs/real-deploy-20261101-air/`。

注意：
- Genesis 单源 5000→10000 是续训：3090 上 5000 轮之后的轮次弃用，从 `model_5000.pt` 在 5090 上接着训。
- 单源与四源的样本预算相同（每轮 4096×24）。
- 每组只有 1 个训练种子。

## 已确认的事实与限制

- 5090（sm_120）不能跑 Isaac Gym：它的 Python 3.8 环境里 PyTorch 2.4.1+cu121 只支持到 sm_90。含 Isaac Gym 的实验（四源）只能在 3090 跑。
- UniLab MuJoCo 后端里，刚体姿态/IMU 比 qpos 滞后一个 5 ms 子步。对拍测试已按此区分：给定 UniLab 的躯干朝向时，154/157 维每项误差都 < 2e-5。
- 舞蹈参考：
  - 结尾关节速度约 8 rad/s，结束后不管怎么接管都会倒；真机上用吊架 + 阻尼结束。
  - 有手腕–髋部自穿模，最深 43 mm。
- 后空翻参考同样有手部穿模（旧交接记录 52/225 帧，最深 8.9 cm），上真机前需修参考动作。
- 后空翻上真机前还缺：
  - 按动作阶段判断的倾角保护。现在只能用 `--max-tilt 0` 整体关掉，仅限仿真或吊架上用。
  - 电机速度/力矩可行性检查（参考里膝、肩关节速度约 25 rad/s）。
- 统一物理分支（`UniDR-unified-physics`，`ca365e3` 一系）仍停在 F2.3。它的 15 组用 160 维观测，和本分支是两条线。

## 下一步

1. 四源完成后看 `four-g157-10000/postprocess.log` 和 `video-mujoco*/`，与三个单源基线对比。这是 157 维接口下多仿真器 DR 的第一组对照。
2. 根据结果决定：
   - 是否加种子（5090 空闲）。
   - 是否做三源/两源消融：需要把统一物理分支的单/双/三源训练器移植过来，或者在那个分支上加 157 维配置。
   - 是否改用统一物理配置。
3. 上真机前：
   - 后空翻按阶段的安全保护、电机可行性检查、参考动作穿模修复。
   - 先用舞蹈走一遍真机链路：`inspect` → 吊架上 FixStand → 吊架上跑整段，见 `deploy/README.md`。舞蹈的 154 维模型已导出在 `UniDR-motion-deploy-dr/logs/motion-deploy-dr-20261015/formal/bundle`。
