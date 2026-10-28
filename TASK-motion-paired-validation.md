# 舞蹈多仿真器配对初态验证（2026-10-28）

用户要求继续多仿真器验证。对已有两版舞蹈最终策略补做初态扰动；不训练，不更改训练配置、后端物理实现或历史评测。

## 固定范围

- 旧四源舞蹈：`UniDR-motion-four-source/logs/motion-four-source-20261010/train/model_9999.pt`，SHA256 `c1c73f95a4bfb1cd83bbe79517795ea09f8922983958cf679d146f6aef4090cf`。
- 新四源舞蹈＋参数 DR：`UniDR-motion-deploy-dr/logs/motion-deploy-dr-20261015/formal/train/model_9999.pt`，SHA256 `51bb94d31d64d02fa9c8e9fb65aa1f7082b8c9995382a07c7d792a1fa8d44c11`。
- 每版在 MuJoCo、Motrix、Isaac Gym、Genesis、Isaac Sim 分别运行 10 次，共 100 次。四个训练后端为域内验证，MuJoCo 为跨域验证。
- 两个模型均为训练 seed=1；十次是十组测试初态，不是十个独立训练种子。
- 原两版的观测、动作尺度和仿真频率也不同，因此这不是单独隔离参数 DR 的消融。

## 初态与运行

在物理试验前保存 `logs/motion-perturb-20261028/samples.json`，使用 NumPy PCG64、种子 20261028 均匀抽取，所有模型和后端读取同一文件。记录文件 SHA256。

已生成样本 SHA256：`cb76d8a2978178c891ac40a2ace50f58d252ab1ca041903021a6b66d9fa0cb65`。这是探索性验证方案；未用任何本批成绩选择幅度、初态或展示编号。

- 根 x/y：±0.0125 m；yaw：±0.05 rad。
- 根水平速度 x/y：±0.125 m/s；世界坐标 yaw 角速度：±0.195 rad/s。
- 腰和手臂关节位置：±0.025 rad。
- 根 z、roll/pitch、腿部关节位置、竖直速度、roll/pitch 角速度不加扰动。
- 所有偏移加在参考第 0 帧状态上，保留参考原始速度；遵循正常复位的软关节限位并记录裁剪。
- 所有物理参数取已审计的各自训练 owner；评测关闭参数 DR、随机推力和关节默认位置偏置。仅注入上述初态。
- 同一组复用一个环境，每次通过正常 reset 事务注入初态，reset seed=1；首个动作前严格读回根与关节状态、足部高度。没有用于沉降的额外物理步。
- 保持原舞蹈 869 步（17.38 s），再保持原最后一帧 250 步（5 s），策略持续输出控制。过程中不 reset，不循环轨迹。
- 原末帧存在非零参考速度，不是训练过的站姿。尾段单独解释，不用它替代完整动作成绩。

## 统计与录像

- 沿用原终止项和阈值。记录真正终止与 timeout；timeout 不算失败，真正终止首次触发即记失败，后续继续录像也不恢复成功。
- 报告完整动作成功数/10、动作＋5秒成功数/10、29 关节动作期 RMS 均值/标准差/范围、逐次失败时刻及终止项。
- RMS 沿用逐步物理状态与下一参考帧的误差，不做轨迹拟合；统计包括失败后的动作期，必须与成功数和失败时间一起看。
- 每次保存初态验证、动作、物理状态、原终止项、指标与输入哈希；记录不同动作/状态轨迹数，避免把重复回放当独立初态。
- 每组固定展示编号 0 的录像，不按成绩选择；真实状态＋参考轨迹，包含完整尾段。其他九次保留可离线渲染状态。
- Motrix 原公开 body pose 存在一个仿真子步时序差，沿用历史语义，不能据微小 MPJPE/root error 差异精确排列各引擎。
- 工程异常停止队列并保留记录，不补零，不计作策略失败。修复后原异常目录保留，使用新目录记录重新开始的组。

## 工程约束

复用 `motion_preflight`、`motion_holdout`、`FailureTailTerminations`、正常 reset、现有 FK/录像；实现只在 visualization owner 和薄 CLI 内。遵循 [ADR-0003 任务 owner](docs/sphinx/source/adr/ADR-0003-task-owner-and-config-compose-contract.md)、[ADR-0002 后端播放和快照边界](docs/sphinx/source/adr/ADR-0002-backend-capability-boundary-for-play-and-snapshot.md) 与 [ADR-0008 PlaybackSession](docs/sphinx/source/adr/ADR-0008-debug-overlay-primitive-contract-and-playback-session.md)，不扩展训练/后端公共契约。

使用 `uv run --no-sync`，不安装依赖。长队列用专用 systemd user service，`KillMode=control-group`、`Restart=no`。产物全部写新目录。验证定向测试、`make check`、`make test`，如有基线失败必须如实报告。
