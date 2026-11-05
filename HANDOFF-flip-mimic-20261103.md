# 交接：G1 后空翻 mimic 观测 + 关节初始角扰动 + 线速度 push（2026-11-03）

过程记录：`TASK-flip-mimic.md`（v1，大部分已被取代）、`TASK-flip-mimic-v2.md`（当前任务，含第 7、8 节追加）、
`VERIFY-flip-mimic.md`（执行方验收记录，含全部命令和日志路径）。本文件只写现状和下一步。

## 用户决定（按时间）

1. 第二档最初范围（过渡段参考、30% 站姿起跳、动作延迟/低通、参数 DR、观测噪声）**全部撤回**。
2. 在 g157 基础上**只改观测**：actor 换成 MimicLite 形式 839 维，不加噪声和重力 bias；另外保留
   `motion_joint_pos` 权重 0→0.5。仍用原 225 帧参考、从第 0 帧起跳。
3. 原 npz 角速度存储约定有误（见“已知问题”）：本轮**不改**，与 g157 一致。
4. `ref_root_pos_future_local` 采用 MimicLite 写法（`projected_yaw_quat` + z 取绝对高度）。
5. simulator DR 是为了补仿真动力学不真实，所以**参数 DR 严禁**（摩擦/质量/COM/重力/kp/kd/armature/偏置）。
   只加：**关节初始角** ±0.1 rad（根位姿、根速度、关节速度都不扰动）和**随机线速度 push**。
6. 同步到 5090，按“5090 多跑”分工开训。

## 代码

- 分支 `claude/g1-flip-mimic-20261102`，HEAD `b89f604`，基于 `8763f24`。**未推送 GitHub**。
  - 3090：worktree `/home/wsm/wang-sm/UniDR-flip-mimic`。
  - air-5090：worktree `/home/user/wang-sm/UniDR-flip-mimic`（git bundle 经本机中转，SHA256 已核对）；
    G1 网格和原 npz 从 `~/wang-sm/UniDR-g157` 复制，npz SHA256 `bd6785de…604d` 与 3090 一致。
    5090 上三个单源 owner 的 Hydra 解析结果与 3090 逐字节一致（路径归一化后）。
- 相对 `8763f24` 只改了 4 个源文件：`observation_manager.py`（可选 `history_lags`）、
  `mimic_observations.py`（三个参考窗口项 + numpy `projected_yaw_quat`）、`motion_export.py`（manifest 布局）、
  `synchronous.py`（只有根速度 push 时忽略后端 `geom_names` 差异）。`vendor/unisim` 无改动。
  部署端：`deploy/unidr_g1_deploy/{bundle,observation,controller,math3d}.py`、`deploy/tools/record_golden.py`。
- 新 owner（profile `mimic`）：`src/unilab/conf/ppo/task/g1_flip_tracking/` 下
  `unidr_mimic.yaml`（共享）、`unidr_{isaacsim,isaacgym,genesis,motrix}_mimic.yaml`、
  `unidr_{four,single}_gpu_mimic.yaml`、单源 `{genesis,motrix,isaacsim}_mimic.yaml`。

## actor 839 维（全部无噪声）

| 项 | 维度 | 内容 |
|---|---|---|
| `ref_joint_pos_future` | 8×29 | 参考关节角，步 `[-8,-4,-2,0,1,2,3,4]`，夹到 [0,224] |
| `ref_root_ori_future_b` | 8×6 | 参考骨盆姿态相对机器人当前骨盆，rot6d 取前两列 |
| `ref_root_pos_future_local` | 8×3 | 参考骨盆：xy 相对第 t 帧、z 绝对高度，旋到参考第 t 帧的 `projected_yaw_quat` |
| `root_ang_vel_history` | 7×3 | 骨盆陀螺，lag `[0,1,2,3,4,8,16]`，最新在前 |
| `projected_gravity_history` | 7×3 | 同上 |
| `joint_pos_history` / `joint_vel_history` | 7×29 ×2 | 同上，约定同 157 维 |
| `prev_actions` | 3×29 | 最近 3 次策略原始输出，reset 填 0 |

reset 时历史用当前帧填满；部署端进入 MIMIC 时清历史、动作清零、再做朝向对齐。critic 286 维不变。

## 当前在跑（2026-11-03 05:2x 启动，代码 `b89f604`）

| 机器 | systemd 用户服务 | 任务 | 日志目录 |
|---|---|---|---|
| air-5090 | `unidr-mimic-flip-genesis-20261103` | 单源 genesis，4096 env，10000 轮（命令行覆盖，owner 默认 5000） | `~/wang-sm/UniDR-flip-mimic/logs/flip-mimic-train-20261103/genesis-mimic-10000/` |
| air-5090 | `unidr-mimic-flip-isaacsim-20261103` | 单源 isaacsim，4096 env，10000 轮 | 同上 `isaacsim-mimic-10000/` |
| air-5090 | `unidr-mimic-flip-motrix-20261103` | 单源 motrix，4096 env，10000 轮 | 同上 `motrix-mimic-10000/` |
| 3090 | `unidr-mimic-flip-four-20261103` | 四源 `unidr_single_gpu_mimic`，每源 1024 env，10000 轮 | `/home/wsm/wang-sm/UniDR-flip-mimic/logs/flip-mimic-train-20261103/four-mimic-10000/` |

每个目录有 `command.sh`（实际命令）和 `train.log`；checkpoint 在 `train/`，`save_interval=500`。
05:20 的实测速度（取最近 15 轮的平均）：

| 任务 | 每轮耗时 | 预计剩余时间 | 同后端 g157 的每轮耗时 |
|---|---|---|---|
| 5090 genesis | 2.87 s | 约 8 h | 2.20 s |
| 5090 isaacsim | 5.48 s | 约 15 h | 3.71 s |
| 5090 motrix | 2.94 s | 约 8 h | 2.28 s |
| 3090 四源 | 6.84 s | 约 19 h | 5.6–6.8 s |

5090 上三个任务同时跑，比 g157 那次慢一些，可能是因为 dreamer 刚停，GPU 还有其他进程在用。

启动过程中出过一次问题：5090 上 genesis 和 isaacsim 首次启动时显存不够，因为用户的 dreamerv3 训练占了 24.6 GB。
用户停掉 dreamer 之后，两个任务用同样的命令重启了，失败的那次保留在 `*-oom-attempt1/` 目录，里面没有 checkpoint。
motrix 不受影响，从一开始就在跑，所以比另外两个早约 10 分钟。

## 已有验收结果（冒烟级别，见 VERIFY）

- 配置：5 对 (g157, mimic) 解析结果只差 actor 观测、`motion_joint_pos` 0→0.5、`joint_position_range`、`push_robot`
  和四源子配置名；旧 owner 与改动前基线逐字节一致。
- 四后端读回：关节初始角偏差最大 0.0998 rad；根位姿/速度偏差 ≤6e-8；push 增量 x/y ±0.2、z ±0.1 内，间隔 1.05–3.00 s。
- 冒烟训练：单源三后端 64 env×20 轮，mimic 比 g157 每轮慢 1–15%；四源 2 env×2 轮通过。
- 部署：839 维对拍观测最大误差 3.6e-7、动作 1.2e-6；含 4 次 autoreset 的对拍也通过；`deploy/tests` 86 通过 2 跳过；
  sim2sim 流程跑通（冒烟策略不会翻）。
- 非 slow 测试 2135 通过 1 失败（共享 venv 安装元数据路径不一致，环境问题）；Pyright 10 个错误与基线相同。

## 已知问题与限制

1. **原 npz 速度约定错误**：`body_ang_vel_w` 存的是 R·ω_world（复现误差 0.002），按正确约定空翻段第 71–168 帧最大差约 12 rad/s；
   子 body `body_lin_vel_w` 也受影响。影响 `motion_body_ang_vel`/`motion_body_lin_vel` 奖励目标（g157 同样受影响），不影响 actor 观测。
   本轮按用户决定未修。
2. **`projected_yaw_quat` 没有消除空翻中的朝向跳变**：原参考上最大逐帧跳变 2.64 rad（第 116→117 帧），atan2 是 1.35 rad。
   后空翻骨盆倒置时 x 轴水平投影指向身后，两种写法都会跳。该项只依赖参考和时间，训练与部署逐位一致，不造成 sim2real 偏差。
   若要连续朝向，可改用骨盆 y 轴定朝向（会偏离 MimicLite）。
3. push 生效的“物理层”证据只有 Isaac Gym 做了有/无 push 的成对对照（差 0.21 m/s，重复误差 3e-4）；
   Genesis、Motrix、Isaac Sim 只证明了 push 增量正确写入公共状态。
4. 部署 venv：本工作树离线装不上 cyclonedds，部署测试用 `/home/wsm/wang-sm/UniDR-real-deploy/deploy/.venv` + `PYTHONPATH=$PWD/deploy`。
5. 被中止/作废的中间产物都保留了：`logs/flip-mimic-20261102/stopped-round1*/`（参数 DR 未提交改动）、
   `v2/paused-before-yaw/`、`v2/paused-before-dr8/`、`v2/paused-at-8-4/`。

## 下一步

1. 训练监控：每 30 分钟只读查看四个训练（迭代、每轮耗时、reward、episode 长度、报错）。
2. 训练完成后：各后端最新 checkpoint 导出 bundle → `record_golden` → parity → `sim2sim_video` 在 MuJoCo 中看是否翻成功，
   并与 g157 同后端结果对比（这是本轮唯一改动观测/关节奖励/扰动的对照）。
3. 待决定：是否修原 npz 速度约定（新 npz 或修转换器，会影响与 g157 的对照）；yaw 是否改为连续写法；
   push 间隔 1–3 s 和关节扰动 ±0.1 是否调整；角速度 push 需要扩展 `vendor/unisim`（Isaac/Genesis/Motrix 目前不支持）。
4. 分支未推送 GitHub；推送前先确认。

## 训练后验收：genesis、motrix（2026-11-03 15:00 CST）

两者都训完 10000 轮（`model_9999`，服务退出码 0）。5090 上 CPU 导出 + golden，经本机中转到 3090
（SHA256 核对）后验收：`logs/flip-mimic-train-20261103/from-air/{genesis,motrix}/`（`eval/` 下是视频和日志）。
脚本：5090 `logs/flip-mimic-train-20261103/postprocess_mimic_air.sh`，3090 同目录 `accept_mimic_3090.sh`、
`landing_diag.py`；g157 基线补测在 `g157-baseline/`，落地诊断在 `landing/`。

- 导出/对拍：两者导出均为 839 维；参考 npz 与原文件逐字节一致；`deploy/tests` 79 通过 2 跳过（跳过项为躯干朝向，
  839 维不用），含普通回放与 autoreset 两份 golden 的逐项观测 <1e-4、ONNX 动作 <1e-4。

| 指标（MuJoCo，部署运行时，位置控制 5 ms） | mimic genesis | g157 genesis | mimic motrix | g157 motrix |
|---|---|---|---|---|
| 片段内关节 RMS，自碰撞开/关（rad） | 0.114 / 0.065 | 0.184 / 0.151 | 0.116 / 0.062 | 0.531 / 0.459 |
| sim2sim 视频（保持末帧 3 s）最终站立 | 否（保持段倒） | 是 | 否（保持段倒） | 否（落地失败） |
| 静止起跳 → 末帧保持 3 s，扰动 0 / ±0.05 / ±0.1 | 0/1、0/10、0/10 | 1/1、10/10、7/10 | 0/1、1/10、1/10 | 0/1、0/10、0/10 |
| 静止起跳 → 落地即交给 unitree 行走策略 5 s | 0/1、4/10、3/10 | 1/1、10/10、7/10 | 1/1、10/10、9/10 | 0/1、0/10、0/10 |
| Unitree 官方模型，力矩 PD 2 ms（参考初速度起跳，passive 2 s） | 完成，骨盆 0.786 m | 完成，0.787 m | 完成，0.787 m | 完成但倒，0.213 m |

结论与原因：
1. **保持段倒地是训练分布外**：g157 和 mimic 的 owner 都是 `sampling_mode: start` + `truncate_on_clip_end: false`，
   片段结束后立即绕回第 0 帧再翻（10 s 回合约连翻两次），从未训练过“末帧静止保持”。g157 genesis 能保持是碰巧。
   mimic motrix 每次都落地站稳（片段结束时骨盆 0.786 m、倾角 <0.07），在冻结末帧后 0.3–2.6 s 才倒。
2. **motrix 明显变好**：g157 motrix 从未落地成功；mimic motrix 落地后交给行走策略 10/10（±0.05）、9/10（±0.1）。
3. **genesis 从静止起跳变差**：mimic genesis 用参考第 0 帧的初速度（根 ~0.02 m/s、关节最大 0.58 rad/s）起跳能落地，
   但从静止起跳时约 3.6–3.9 s 落地失败；g157 genesis 不受影响。真机是静止起跳，此项对 sim2real 更重要。
4. 待决定：真机结束方式改为 `--end-mode loco`（运行时已支持）；或重训时加入片段后静止保持段（例如参考末尾追加保持帧、
   或 clip end 截断）以及起始速度置零/随机化。isaacsim 与四源训练结束后按同一流程验收。

## 训练后验收：isaacsim + DDS 从行走切换（2026-11-03 20:55 CST）

isaacsim 训完 10000 轮（`model_9999`，退出码 0），同一流程验收：导出 839 维、参考逐字节一致、`deploy/tests` 79 通过 2 跳过。

| 指标 | mimic isaacsim | g157 isaacsim |
|---|---|---|
| 片段内关节 RMS，自碰撞开/关（rad） | 0.086 / 0.070 | 0.43 / 0.44 |
| 静止起跳 → 末帧保持 2 s（start_noise），0/0.02/0.05/0.1 | 10/10 ×4 | – |
| 静止起跳 → 末帧保持 3 s，扰动 ±0.05 / ±0.1 | 0/10、0/10（落地都成功，保持 2.4–2.9 s 后倒） | 0/10、0/10（落地失败） |
| 静止起跳 → 落地交给行走策略，±0.05 / ±0.1 | **10/10、10/10** | 0/10、0/10 |
| Unitree 官方模型，力矩 PD 2 ms | 站住，0.786 m | – |

DDS 实时 sim2sim，从行走模式静止直接切换后空翻（`dds_walk_flip.sh`：0.5 s FixStand、3.8 s 行走、4.5 s 放吊架、7.0 s R1+X，
起跳关节误差 1.086 rad，落地交回行走，30 s 脚本退出）：`logs/flip-mimic-train-20261103/dds-walk-to-flip/`

| 策略 | 最高点 | 片段结束 11.5 s | 14 s | 29 s |
|---|---|---|---|---|
| mimic isaacsim | 1.19 m | 0.766 m，倾角 0.32 | 0.790 m | 0.790 m，站立 |
| mimic motrix | 1.14 m | 0.797 m，倾角 0.39 | 0.790 m | 0.790 m，站立 |
| mimic genesis | 1.16 m | 0.789 m，倾角 0.34 | 0.183 m，倒 | 倒 |
| g157 四源（11-02） | – | – | 约 2 s 后倒 | 倒 |

小结：mimic 观测在三个单源后端里，isaacsim 和 motrix 都从“无法落地”变为“落地 + 交给行走策略稳定站立”；genesis 从静止起跳变差。
三者都不能在冻结末帧下长时间保持（训练从未包含末帧静止段）。四源训练仍在 3090 上进行。

## 训练后验收：四源（2026-11-04 02:10 CST）

四源 `unidr_single_gpu_mimic` 训完 10000 轮（`model_9999`，退出码 0），3090 上直接导出验收（`four-mimic-10000/accept/`）：
839 维、参考逐字节一致、`deploy/tests` 79 通过 2 跳过（对拍 <1e-4）。

| 指标 | mimic 四源 | g157 四源 |
|---|---|---|
| 片段内关节 RMS，自碰撞开/关（rad） | 0.49 / 0.35 | 0.118 / 0.109 |
| 静止起跳 → 末帧保持 3 s，±0.05 / ±0.1 | 0/10、0/10（落地失败） | 9/10、5/10 |
| 静止起跳 → 交给行走策略，±0.05 / ±0.1 | 0/10、0/10 | 9/10、5/10 |
| Unitree 官方模型，力矩 PD 2 ms | 倒，0.169 m | 站住 |
| DDS 从行走切换 | 最高 1.07 m，11.5 s 时已倒 | 起跳后约 2 s 倒（11-02） |

- UniLab 自身 MuJoCo 回放（`golden-nominal.npz`）同样失败：骨盆最高 1.05 m（参考 1.19 m，isaacsim 单源 1.23 m、genesis 1.15 m），
  转体不足后落地摔倒；不是部署端问题。
- 训练日志中四源在四个训练后端上跟踪正常（最后 400 行：anchor_pos 误差 4.0–5.1 cm，body_pos 2.2–2.9 cm，joint_pos 0.28–0.42 rad；
  g157 四源分别为 2.2–2.7 cm、2.1–2.9 cm、0.55–1.13 rad），失败只出现在 MuJoCo 留出域。
- 按协议不用 MuJoCo 结果挑 checkpoint 或调参。

## 本轮汇总（mimic vs g157，MuJoCo 静止起跳 → 落地交给行走策略，±0.05 / ±0.1）

| 训练源 | mimic | g157 |
|---|---|---|
| isaacsim 单源 | 10/10、10/10 | 0/10、0/10 |
| motrix 单源 | 10/10、9/10 | 0/10、0/10 |
| genesis 单源 | 4/10、3/10 | 10/10、7/10 |
| 四源 | 0/10、0/10 | 9/10、5/10 |

DDS 从行走静止切换后空翻（单次）：mimic isaacsim、motrix 成功站立；mimic genesis、mimic 四源失败。
观测从 157 维换成 839 维后，留出域结果在训练源之间大幅交换，单次训练、单个随机种子的差异不能区分是观测带来的还是训练方差。

## 四源 mimic 失败定位（2026-11-04）

- 配置：`four-mimic-10000/train/sources_manifest.json` 中四个 source 均为 839 维 actor、push（x/y ±0.2、z ±0.1 m/s，1–3 s）、
  关节初始角 ±0.1、`motion_joint_pos` 0.5；与单源 `*_mimic` 解析结果只差 `num_envs`（1024 vs 4096）；PPO 参数与 g157 四源相同。
  g157 四源三项都没有（无关节随机化、无 push、关节奖励 0）。未发现配置错误。
- 跨仿真器标称回放（`cross_sim_rollout.py`，无事件、第 0 帧起跳）：四源 mimic 在训练源里也是“低空翻”——
  峰值 genesis 1.06 / motrix 1.07 / isaacsim 1.06 / isaacgym 1.10 m（参考 1.19），第 144 帧骨盆 0.24 / 0.19 / 0.25 / 0.53 m（参考 0.59）；
  g157 四源 genesis 1.16 m / 0.60 m，motrix 1.15 m / 0.60 m。
- 渲染（`xsim/landing.npy`）：四源 mimic 落地时双腿劈叉、骨盆接近地面，再站起；在 genesis/motrix/isaacsim 中能恢复，MuJoCo 中摔倒。
- 训练过程（genesis 回放）：model_2000/4000/6000/8000 峰值 1.01/0.99/1.00/1.05 m，第 144 帧骨盆 0.19–0.23 m，
  即 2000 轮前已收敛到该策略且未离开；g157 四源 4000/8000 为 1.15/1.16 m、0.58/0.60 m。
- 终止条件允许这种落地：躯干 z 误差 0.5 m、末端 z 误差 0.5 m、朝向阈值 1e9（相当于关闭）、
  不期望接触列表不含小腿/脚。劈叉落地时躯干 z 误差约 0.39 m，不触发终止。
- 结论：失败来自训练收敛到劈叉落地的局部最优，不是配置或部署问题；单次训练无法区分是 839 维观测导致还是随机种子。
  可选修正：收紧 anchor z 终止阈值（如 0.25 m）或打开朝向终止、换种子重训。

## 四源 mimic 与单源 mimic 的逐项对比（2026-11-04 晚）

用户要求：四源应与单源 mimic 完全同配置，不单独收紧终止阈值。

- 配置：`sources_manifest.json` 中四个 source 的 env（场景、观测、命令、事件、终止）和 reward，与 5090 上
  genesis/motrix/isaacsim 单源 `run_config.json` 逐键相同；isaacgym 与 genesis 只差 device 键和 per-source seed（2–5）。
  PPO 参数逐键相同，只差 `num_envs` 1024×4 vs 4096（每轮总样本同为 98304）。终止阈值单源同为 0.5 m / 朝向 1e9。
- 训练器：`vendor/unilab_rl/.../synchronous_ppo.py` + `multi_source_ppo._prepare_ppo_window`：按 source 分别 GAE、
  超时用 final observation 自举、全局优势归一化、5×4 minibatch、同一 KL 自适应学习率规则；与单源 FinalObservationAwarePPO 等价，未发现 bug。
- 训练动态（tensorboard / synchronous_metrics）：
  - 所有 flip 训练都先停在 episode 长度 120–150 的平台（起跳/空翻段失败），再“突破”到 ~500。
    单源 mimic genesis/motrix/isaacsim 在 600–900 轮突破（突破时 std ≈0.58–0.73），最终 std 0.17/0.23/0.30，reward 83.9/83.3/82.4。
    g157 单源 300 轮 std 已 0.33，仍在 400–700 轮突破；g157 四源 600–900 轮突破。
  - 四源 mimic：四个 source 一起卡在平台到 ~1300 轮（不是单个 source 拖累），之后 value loss 升到 0.6、std 从 0.38 升到 1.19（2700 轮），
    在高噪声下突破，收敛到劈叉落地；std 停在 0.42 不再下降，最终 reward 75.7（低于单源）。
- 结论：配置与训练器均与单源一致，四源 mimic 的失败是这次训练的突破过程走进了劈叉落地局部最优（突破晚、靠 std 爆升），
  单次训练不能区分四源特性还是随机种子。与单源同配置的做法是换种子重训；
  可在 ~2000 轮用 genesis 回放（峰值骨盆高度、第 144 帧骨盆高度）提前判断是否又走进劈叉落地。

## 四源 mimic 换种子重训（2026-11-04 23:3x CST 启动，用户批准）

- 代码 `5597ee5`：`synchronous.py` 的 PPO 契约检查让单源 owner 的期望 seed 跟随 `algo.seed`（与 `num_envs` 同样处理），其余参数仍逐键比对。
- 命令与第一次完全相同，只加 `algo.seed=2`（learner 2，source isaacsim/isaacgym/genesis/motrix = 3/4/5/6）；
  已核对 manifest 除 seed 外 env/reward/PPO/资产与 `four-mimic-10000` 相同。
- systemd：`unidr-mimic-flip-four-seed2-20261104`，目录 `logs/flip-mimic-train-20261103/four-mimic-seed2-10000/`，约 6.5 s/轮，约 18.7 h。
- 提前检查：`unidr-mimic-four-seed2-earlycheck-20261104` 运行 `early_check_seed2.sh`，对 model_1000/1500/2000/2500/3000 做
  Genesis 标称回放（CPU，约 30 s），结果写 `four-mimic-seed2-10000/early-check.jsonl`（peak_z、z144）。
  判据参考：seed 1 劈叉落地 ≈1.0 m / 0.19–0.23 m；g157 四源正常 ≈1.15 m / 0.60 m。脚本只记录，不自动停训练。

### seed 2 中期结果（2026-11-05 15:00 CST，训练在 7298 轮，仍在跑，预计 ~20:30 结束）

- 提前检查（Genesis 标称回放）model_1000–3000：峰值 1.10–1.15 m，第 144 帧骨盆 0.56–0.60 m，与 g157 四源相当，无劈叉落地。
- 训练动态：500–700 轮突破（单源 600–900），突破时 std 峰值约 0.8；5000 轮 std 0.385、reward 76.1（seed 1 同期 0.48 / 73.8）。
- model_7000 MuJoCo 静止起跳 → 落地交行走（`interim-7000/landing.jsonl`）：loco ±0.05 **10/10**、±0.1 **10/10**，片段结束骨盆 0.79 m；
  hold 模式 0/10（约 2.3 s 后倒，原因同前：片段末回绕到第 0 帧，未训练落地后保持）。对照 seed 1 四源 0/10、0/10。
- 结论：seed 1 的劈叉落地是该次训练的局部最优，非四源配置/训练器问题。最终 checkpoint 的完整验收与 DDS 尚未做。

### seed 1 vs seed 2 差异定位（2026-11-05）

- 曲线（tensorboard，genesis source）：两颗种子在 200–400 轮分岔。seed 1 的回合主要因末端 z 误差终止（约 9 次/轮），锚点朝向误差降到 0.11，
  std 单调降到 0.38；seed 2 同期锚点终止和朝向误差上升（在尝试翻转），std 保持约 0.6，450–700 轮突破。
- Genesis 标称回放（`seed-compare/`，`cross_sim_rollout.py --save` + `seedcmp_an*.py`，绕机体 y 轴累计转角）：

| checkpoint | 峰值骨盆 | 第 144 帧骨盆 | 第 144 帧累计转角 |
|---|---|---|---|
| s1-500 | 0.99 m | 0.50 m | −142°（只转半圈） |
| s1-1000 | 1.01 m | 0.23 m | −338° |
| s1-1500 | 0.97 m | 0.18 m | −373° |
| s2-500 | 1.25 m | 0.58 m | −356°（已完整翻一圈） |
| s2-1500 | 1.10 m | 0.59 m | −320° |

- 结论：seed 1 早期锁定了低起跳（峰值约 1.0 m，之后到 8000 轮都没升高），后来靠加快转速在低高度补完一圈，
  落地时间不够只能劈叉；seed 2 在 500 轮前就学到高起跳（1.25 m），有足够滞空时间完成翻转。差别是早期探索决定的起跳高度，不是配置。
