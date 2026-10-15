# G1 四源舞蹈：参数域随机化训练与模型导出

## 用户目标与当前边界

2026-10-15，用户要求在此前四源舞蹈训练基础上加入 MuJoCo 训练已有的参数域随机化，重新训练更稳定、可部署的策略。

本任务位于独立 worktree `/home/wsm/wang-sm/UniDR-motion-deploy-dr`，分支
`codex/g1-motion-deploy-dr-20261015`，起点 `fa81af1e34b3858c739dc9acdfcdef5cfeaf39f3`。
旧舞蹈训练、未提交的评测修改和统一物理实验均不在此处修改。

用户已回复：先训练并导出模型，真机部署接口后续接入。采用原 MuJoCo deploy 的 154 维观测，
不实现硬件控制循环、不承诺已经通过真机验收。后端验收通过之前，不启动正式训练。
沿用前次预算：四源固定比例，每源 1024、总计 4096 环境，从头 10000 次 PPO 更新。

## 已核验的旧实验

- 原路径：`/home/wsm/wang-sm/UniDR-motion-four-source/logs/motion-four-source-20261010/train`。
- Isaac Sim、Isaac Gym、Genesis、Motrix 各 1024 环境，固定比例；10000 次更新完成，预算审计通过。
- 四源的实际 `sources_manifest.json` 均无参数随机化事件。
- actor 160 维、critic 286 维、29 维动作；控制 50 Hz；每轮每源 24 步。
- 最终 `model_9999.pt` SHA256：`c1c73f95a4bfb1cd83bbe79517795ea09f8922983958cf679d146f6aef4090cf`。
- 参考 `dance1_subject2_part.npz` 共 870 帧（50 Hz，最后时间 17.38 s）。末帧关节速度非零，不能当作静止站姿。
- 旧训练使用 10 s episode 和参考末端重采样，不能把带物理 reset 的播放成功计作连续整段动作成功。

## MuJoCo 已有 DR 的准确含义

来源：`src/unilab/conf/ppo/task/g1_motion_tracking_deploy/mujoco.yaml`。

| 项目 | 参数 | 执行时机 |
| --- | --- | --- |
| 骨盆质量 | 默认质量加均匀 ±1.5 kg，不重算惯量 | episode reset |
| 骨盆 COM | 默认 COM 加 xyz ±0.025 / 0.05 / 0.05 m | episode reset |
| 摩擦 | 选中几何的滑动摩擦绝对值 U(0.3, 1.2)，同环境共用一次抽样 | episode reset |
| 速度扰动 | 世界坐标线速度增量 xyz ±1 / 1 / 0.5 m/s；角速度不变 | 每 15 s，全局计时 |
| 默认关节角偏置 | ±0.01 rad | motion command 原生逻辑 |

原 owner 的机器人逻辑几何列表只有 14 个足底胶囊，不包括另 8 个 priority=1、friction=0.6 的足底小球。
复用原配置不等于全部足底接触都随机化。是否扩大几何选择应在最终配置中明确记录，不能悄悄改变。

部署 owner 同时改动了非 DR 配置：actor 154 维、pelvis gyro、分关节组动作 scale 和 0.005 s 仿真步长。
160 维旧模型不能删去输入后当作 154 维模型部署。现仓库不含 G1 SDK/DDS 硬件控制循环。

## 工程范围与验收

按 ADR-0007（UniSim 边界）、ADR-0002（后端能力）和 ADR-0003（任务 owner）实施。
适配行为只放在 UniSim 后端，任务通过已有公开 DR payload / interval plan 接口调用。
不整体迁移上游 vendor 或升级 SDK；不修改训练算法；不放宽源间行为一致性校验。

1. 在旧版 vendor 中补本任务确需的缺失能力：Isaac 两端 reset mass/COM/friction 与速度增量；Genesis COM/friction 与速度增量；Motrix 速度增量。
2. 不把速度增量实现为 reset 或外力。不改位置、关节速度、控制、时间、其他环境及已抽样的 DR 参数。
3. 每环境参数独立；读回实际物理参数，检查 reset 不累计和未选环境不变。仅有配置或缓存读回不算物理验收。
4. 摩擦使用本引擎的真实接触模型，必须说明滑动/滚动/扭转的映射。不能把逐连杆倍率冒充逐几何绝对滑动摩擦。
5. 先做小规模后端检查和四源 PPO 冒烟，再以正式容量验证。全部通过后才能启动正式服务。
6. 导出附带实际观测布局、关节顺序、默认角、scale、PD、normalizer 与动作文件哈希；PyTorch/ONNX 校验须通过。
7. 正式运行使用专用 systemd service，`KillMode=control-group`、`Restart=no`；用原预算审计核验完成。

动作结束后的站稳另作任务/参考设计决定。当前阶段不修改舞蹈资产，不把 DR 改善当作已验证的末端站稳能力。
实际真机部署和机器人运动不在本次已确认的执行范围内。

## 准备记录

- 已在新 worktree 用 `uv run --no-sync` 完成 Hydra 静态组合，保存于
  `logs/motion-deploy-dr-20261015/composed-configs.json`。
- 断言通过：旧四源无事件；MuJoCo deploy 有 mass、COM、friction、push 四类事件。
- 此条记录对应准备开始时的状态；后续物理验收见下文。尚未启动正式训练或机器人控制。

## 本轮准备进展（不等于正式验收）

- 已新增独立 `g1_motion_tracking_deploy/unidr*` 候选配置，继承原 MuJoCo deploy
  的观测、动作、事件；原普通舞蹈 owner 不变。
  用户已选择先训练和导出，采用该 154 维接口，尚未据此训练。
- 新增配置与历史四源配置测试：20 passed、1 slow deselected。
  含拒绝单源 DR 漂移、拒绝几何选择漂移、拒绝混入旧 160 维任务。
- Isaac Gym Preview 4 文档明确 GPU tensor pipeline 不支持运行时 COM 修改。
  后续 9 个原生对照发现，即使改 CPU tensor，GPU PhysX 的运行时 COM 写入仍改变关节锚点，
  首步出现质量加权位置跳变。CPU PhysX 对照没有此问题。因此新 owner 显式选
  `isaacgym_use_gpu_physx=false` 和 `isaacgym_use_gpu_pipeline=false`；collector 的 CUDA
  设备绑定不变。原 owner 仍走原默认，不更改 COM 幅度、抽样频率或 PPO 预算。
  CPU 路径的实际 G1 验收和吞吐验证通过后才能正式训练。
  证据：`logs/motion-deploy-dr-20261015/gym-com-native-gpu-reference/derived.json` 和
  `gym-com-native-cpu-reference/result.json`。
- Motrix 原生 SDK 两环境微测：直接写 dof velocity 后 link/sensor 缓存仍旧；
  `forward_kinematic` 后立即刷新，无需 step/reset。
  证据：`logs/motion-deploy-dr-20261015/motrix-check/velocity-native-readback.json`。
- 旧 160 维最终策略的 CPU 导出检查通过：64 个真实 MuJoCo rollout 观测，
  PyTorch/ONNX 最大绝对误差 2.384185791015625e-06（atol=1e-4、rtol=1e-5）。
  这是旧模型导出通路检查，不是新模型，也不是 G1 硬件部署验收。
  产物：`logs/motion-deploy-dr-20261015/export-old-final-160/`。

### 足底覆盖决定

新 owner 将摩擦选择从 14 个胶囊扩展为 22 个足底碰撞几何，补齐 8 个接触小球。
范围仍是 U(0.3, 1.2)，每环境的两脚共用一个滑动摩擦系数。这是对原配置覆盖缺口的明确修正，
不是声称与原 14 几何配置完全相同。旧 owner 和 XML 不修改；source manifest 记录新列表。
此处范围描述形状的滑动摩擦系数，不是地面接触对的有效系数；接触混合仍遵循各引擎，未做统一物理配置声明。

Isaac Gym 不提供可靠的具名逐形状映射，因此只支持同一刚体全部碰撞形状取同一滑动系数的请求，
对不能等价表达的混合值报错。新配置覆盖两脚踝各自的完整碰撞集合，避免猜测连杆内形状排列；
实际验收仍需检查每个 native shape 的写入与非选身体不变。

### 2026-10-16 工程进展

- Genesis、Motrix 已通过两环境真实 G1 owner 的 reset/step、参数抽样与 native 读回。
  Genesis 的缓存几何映射和 reset 后 COM 状态刷新已修正；Motrix 的速度增量刷新使用
  原生 forward kinematics，不推进时间或触发 reset。
- Isaac Sim 小夹具及完整 G1 验收通过；原 articulation 级 COM setter 会重写未选 link 的
  惯性四元数，产生约一个 float32 ULP 的变化。已改公开 RigidBodyView 只写变化的 COM；
  惯量及惯性姿态仍以 `np.array_equal` 严格核验，没有放宽容差。
- Isaac Gym 的 CPU PhysX 路径通过两环境全项 DR/kick/不累计/位置检查，以及真实 G1
  reset + 3 step 检查。四个训练源现在均已完成小规模物理验收。
- 新配置、历史舞蹈契约和导出定向检查：52 passed、1 slow deselected。
- 共享虚拟环境的 editable 安装元数据仍指向原 `UniDR/vendor/unisim`，实际导入由显式
  PYTHONPATH 指向本 worktree。安装源一致性测试不能通过；不伪造元数据或放宽该测试。
  全仓 `make test` 实跑为 1934 passed、1 failed（上述元数据检查）、27 skipped、852 deselected。
- `make check` 的 Ruff format/check 与 Mypy 通过，Pyright 仍有原有 10 个错误和缺少 Drake
  的 1 个 warning；对应三个文件未改。另行 `make check-tests` 通过。
- `make -C vendor/unisim check`：Ruff 通过；368 passed、15 skipped、1 failed。
  失败为原视频测试假设相同的两帧 GIF 必须保存为两帧，Pillow 合并为一帧并累加 duration。
  CPU 最小复现与未改动的源文件哈希记录在
  `logs/motion-deploy-dr-20261015/debug-overlay-gif-diagnosis.md`。不修改历史断言或训练代码来绕过。
  本次 Isaac/IPC 定向测试为 116 passed、1 skipped，导出测试为 30 passed。
- 四源每源 2 环境、2 次 PPO 更新的真实冒烟成功退出，预算审计通过：384 transitions、
  40 optimizer steps；由实际新 154 维 checkpoint 导出的 ONNX 在 64 个 MuJoCo rollout
  观测上最大绝对误差 2.086162567138672e-07。
- 正式训练从头开始，不续训任何准备模型；最终容量结果见下文。

### 摩擦采样档位补记

首次正式容量检查在完成 15 次更新后，Gym reset request 376 的严格摩擦读回失败，产物
`capacity/` 原样保留，不用于正式续训。256 环境仅 3 次 reset、612 次 shape 写入就复现：
请求 0.4716673552375053、读回 0.4716666340827942。SDK 使用 `%.6f` 材料缓存键，
两值都变成 0.471667。随后两环境、两次原生 setter、零物理步的最小复现确认：
0.300000608 和 0.300001413 共用缓存键，第二次返回第一个系数，差 8.0466e-7。
这不是 64K 材料容量耗尽。证据在 `gym-friction-native-key-collision/result.json`。

新任务统一设置 `foot_friction.params.num_buckets=9001`：在 [0.3, 1.2] 含端点的等距
档位上均匀采样，间隔 0.0001；每次 reset 抽样、每环境两脚共用同一值的语义不变。
这是显式的连续均匀分布离散近似，应用于全部四源，不是后端静默量化，也不放宽读回阈值。
质量、质心、速度扰动和旧 owner 不变。`num_buckets=None` 保留原连续采样。
新协议须重新通过各源事件路径、四源 PPO、容量与实际导出检查后才正式训练。

- 新事件接口及历史/新 owner 定向 86 项通过；配置与导出定向 53 项通过。
- 最终 `make test`：1958 passed、1 failed（同一个 editable 安装元数据检查）、27 skipped、
  852 deselected。`make check` 的 Ruff/Mypy 通过，Pyright 仍是原有 10 错误/1 warning。
- 原生 G1 压力测试通过：256 环境 × 200 次 reset，51,200 次 actor 参数更新，45.05 秒，
  实际采到 8967 个档位。每次检查 22 足部几何原生读回、同环境共享及档位精度。
  记录：`gym-reset-stress-grid.json`。原连续采样失败结果仍保留。
- 新容量验证延长到 40 次更新（每源 960 控制步、19.2 秒），覆盖 15 秒的 global velocity
  kick。使用新目录 `capacity-grid/`，不覆盖旧的容量失败产物。
- 40 次更新已成功完成，预算审计通过：3,932,160 transitions、800 optimizer steps，
  实测累计训练 383.7817 秒，平均 9.5945 秒/更新，显存峰值 7583 MiB。
  按该短测外推 10000 次更新约 26.65 小时；正式训练速度可能随策略和 reset 频率变化。
- 最终配置的实际 `model_39.pt` 导出通过：64 个真实 MuJoCo rollout 观测，
  ONNX/PyTorch 最大绝对误差 7.152557373046875e-07。
  结果：`capacity-grid-summary.json`、`export-new-154-grid/manifest.json`。
  该模型仅用于工程验收，不是训练完成的动作策略。
- 最终 vendor gate：369 passed、15 skipped、1 failed（同一 GIF 重复帧合并测试）；
  Ruff 通过。所有门禁限制保留在报告中，不将其记为全绿。

## 操作入口

先激活本 worktree 的导入绑定（使用既有依赖，不安装）：

```bash
source logs/motion-deploy-dr-20261015/environment.sh
uv run --no-sync python scripts/train_unidr.py \
  task=g1_motion_tracking_deploy/unidr_single_gpu \
  algo.num_envs=1024 algo.max_iterations=10000 \
  training.log_dir=/absolute/path/to/a/fresh/run
```

正式运行使用 `logs/motion-deploy-dr-20261015/train-and-export.sh`，执行前必须指定已审查的完整
commit，并通过 clean tree 与 package import 检查。具体专用 systemd 命令在同目录 `LAUNCH.md`。
流程：fresh train → `vendor/unilab_rl/examples/report_synchronous.py` 完整预算核验 →
`scripts/export_motion_policy.py` 实际模型导出/数值比较。不会续用容量模型。

```bash
uv run --no-sync python scripts/export_motion_policy.py \
  /absolute/path/to/run/model_9999.pt /absolute/path/to/a/fresh/bundle \
  --root /home/wsm/wang-sm/UniDR-motion-deploy-dr --steps 64
```

导出包含 `policy.onnx`、参考动作、run config、原始观测样本和 `manifest.json`。
manifest 记录关节与观测顺序、动作 scale/offset、PD、频率、normalizer、文件哈希、
ONNX/PyTorch 误差。nominal 检查只关闭 reset/interval 事件；command 初态和关节偏置采样
保留并明确标注。数值导出通过不等于动作稳定性或真机部署通过。
