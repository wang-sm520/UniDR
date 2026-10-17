# 部署观测舞蹈策略的 MuJoCo 验证

本次用户请求：对新完成的四源舞蹈加参数 DR 模型做 sim2sim，并交付正面、青色参考轨迹录像。
基线提交为 `068d591a95c93a5584bdfa7bcbf751ba520a5410`；工作分支为
`codex/motion-deploy-sim2sim-20261018`。这次不创建 PR、不更改训练或后端接口。

## 固定模型与协议

- 模型：`/home/wsm/wang-sm/UniDR-motion-deploy-dr/logs/motion-deploy-dr-20261015/formal/train/model_9999.pt`。
- SHA256：`51bb94d31d64d02fa9c8e9fb65aa1f7082b8c9995382a07c7d792a1fa8d44c11`。
- 使用最终 10000 轮模型，不按评测结果挑选模型。预检原始训练配置、来源、预算、资产、网络与 normalizer；154 维 actor、286 维 critic、29 维动作。
- 单次确定性名义场景，seed=1，从参考第 0 帧开始。评测关闭训练时的参数、初态和推力随机化，包括默认关节角偏置；不改变动作、观测、奖励、原生失败条件和 MuJoCo 物理配置。
- 连续运行完整 17.38 秒参考，再保持原始末帧参考 5 秒。策略一直控制，1119 步、22.38 秒；记录原生失败与超时，但不 reset。末帧包含非零速度，尾段不是训练好的静止站立任务。
- 动作期与尾段分别报告原生真实终止，超时本身不作为失败；同时报告关节 RMS、14 个身体点的 MPJPE、骨盆误差和姿态。误差采用每步物理推进后的状态与下一参考帧，不做空间对齐。
- 单次名义录像不能给出随机扰动成功率或真机可部署结论。

## 实现及验证

新 `motion_preflight.py` 复用训练导出的来源审计、网络加载和完整运行预算审计。
新 `motion_holdout.py` 复用现有无 reset 延长观察、物理快照、参考 FK 与录像模块；
`scripts/play_motion_holdout.py` 只做命令编排。原有录像器允许实际参考长度和录制帧数，旧默认值保持不变。

独立工作树使用本机现有依赖和资产，不安装依赖。评测命令：

```bash
source logs/motion-sim2sim-20261018/environment.sh
uv run --no-sync python scripts/play_motion_holdout.py \
  --checkpoint /home/wsm/wang-sm/UniDR-motion-deploy-dr/logs/motion-deploy-dr-20261015/formal/train/model_9999.pt \
  --output /home/wsm/wang-sm/UniDR-motion-deploy-eval/logs/motion-sim2sim-20261018/final-mujoco
```

用独立 systemd 服务执行，`KillMode=control-group`、`Restart=no`。检查定向测试、
`make test`、`make check`，完整解码录像并人工查看抽帧。最终结果与命令记录写入输出目录。

## 完成记录

2026-10-18：服务退出码 0，录像 1119 帧、22.38 秒、1280×720、50 FPS，全帧解码通过。
模型哈希、actor、normalizer 未变，原训练工作树干净。舞蹈期 RMS 0.0994635 rad，
没有原生真实终止；18.36 秒首次触发末端位置误差终止，18.60 秒已倒地，没有通过结束后 5 秒观察。

相关测试 96 项通过。完整测试及缺资产定向复核合计 1994 项通过，保留 1 项已知共享
editable 安装来源元数据错误、27 跳过、852 排除。Ruff、Mypy、测试 lint 通过；
Pyright 仍为 10 个既有错误，没有新增。本次未创建 PR、没有推送。
完整数值、限制、运行命令与日志见 `logs/motion-sim2sim-20261018/REPORT.md`。
