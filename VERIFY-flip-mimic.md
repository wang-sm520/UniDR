# G1 后空翻 Mimic 验证记录

任务来源：仓库根目录 `TASK-flip-mimic.md`。工作分支：
`claude/g1-flip-mimic-20261102`，基线 `8763f24`。本任务只做 smoke，
不推送、不启动正式训练，不修改其他工作树、只读参考仓库或共享缓存。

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
