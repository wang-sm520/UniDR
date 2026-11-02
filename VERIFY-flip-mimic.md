# G1 后空翻 Mimic 验证记录

## 范围变更（v2）

以 `TASK-flip-mimic-v2.md` 为当前任务，起点 HEAD 已核实为 `1d69f58`。
最终范围以第8.4节更正为准：无噪声839维actor、`motion_joint_pos.weight=0.5`，
以及仅mimic启用的初始关节角扰动和1–3秒线速度push。其他配置与对应g157相同。
2.1 资产保留、未启用；2.3 已撤回（`d92ca71`）；2.4 已撤回（`49eaf1c`）；
旧2.5已撤回（`53a1398`），已在新owner重加；2.6参数DR按用户决定不做，
第8节只通过已有字段加入关节角扰动和线速度push，不恢复旧2.3的混合采样或关节速度扰动。
初始根位姿与速度范围保持g157的零范围，第8.1节最初提出的根状态扰动已按8.4删除。
以下旧版章节保留为历史过程记录，不能视作 v2 的启用配置或最终验收。

沿用现有架构契约：[owner配置](docs/sphinx/source/adr/ADR-0003-task-owner-and-config-compose-contract.md)、
[actor/critic与IPC](docs/sphinx/source/adr/ADR-0005-unified-obs-critic-env-and-ipc-contract.md)、
[manager与scene生命周期](docs/sphinx/source/adr/ADR-0006-community-manager-api-on-numpy-runtime.md)。
本轮不扩展后端接口，不修改`vendor/unisim`。

### v2 第 1 节：清理

依次执行 `git revert --no-edit ce51a8f`、`git revert --no-edit 9185934`、
`git revert --no-edit abd8bb0`，全部无冲突。
`git diff 8763f24 HEAD -- src/unilab/base src/unilab/envs src/unilab/managers/action_manager.py`
为空；`mimic_actions.py` 与 `test_mimic_action_timing.py` 已删除。
回归命令为 `uv run --no-sync pytest -q tests/envs/test_flip_mimic.py tests/envs/test_motion_loader.py tests/envs/test_motion_command_partial_reset.py tests/managers/test_observation_history_lags.py`。
结果 **22 passed**，日志位于 `logs/flip-mimic-20261102/v2/section1-regression-rerun.log`。
首个命令因误写不存在的 action-manager 测试文件而未收集测试，保留于
`section1-regression.log`；修正路径后重跑。

流程偏离：上述三个 revert 使用 Git 自动生成的原始 message，未追加 Co-Authored-By；
为遵守不重写历史的要求保留原提交。后续阶段提交均追加指定署名。

### v2 第 2 节：owner

建立 10 个对应 owner（共享 1、后端 4、四源 2、单源 3），仅 actor 和关节跟踪奖励改变。
原参考为 225 帧 `flip_360_001__A304.npz`；8 项 noise 均为 null，actor corruption=false，
无gravity bias。本阶段critic、动作、采样、初始状态、事件、自碰撞与g157相同；
后续第8节只覆盖初始状态和push事件，最终diff见第8节证据。
Genesis 单源保留 5000 轮，Motrix/Isaac Sim 单源及四源保留 10000 轮；save_interval=500。

运行 `uv run --no-sync python logs/flip-mimic-20261102/v2/compare_owners.py`（退出码0）。
脚本分别调用实际单源 CLI / 四源脚本的 `--cfg job --resolve`，保存全部10份 YAML，
逐 key 对比五对 owner。`owner-diff/*.diff.json` 为完整结构化 diff；
`owner-diff/summary.json` 为汇总。五对均 **0 个非预期差异**。
非 actor 差异逐条为：每对 `reward.motion_joint_pos.weight: 0→0.5`；
两个四源 owner 各自 `unidr.sources[0].task`、`[1].task`、`[2].task`、`[3].task`
的后缀 `_g157→_mimic`（依次 Isaac Sim、Isaac Gym、Genesis、Motrix）。
task_name、输出目录、实验名没有额外差异。
旧 `unidr_single_gpu_g157`、`genesis_g157` 与 `baseline/` **逐字节一致**。

### v2 第 3 节：观测语义

只加强 `tests/tasks/test_mimic_observations.py` 与 `tests/envs/test_flip_mimic.py`，
未修改 005e8a5 的运行时语义。固定并逐值断言 8 项顺序、每项 step/lag 外层和分量内层、
当前在前、传感历史 reset 当前帧填满、动作历史 reset 全零。
用原始225帧资产检查 t=0、1、223、224 时三个窗口的夹取；姿态与局部位置使用独立矩阵计算。
真实 MuJoCo 覆盖显式 partial reset 和 `env.step()` 内单行 autoreset，
检查 terminal observation、reset observation、未重置行只推进一次和之后17步全部历史。
动作 lag0 等于刚提交的 raw action（下一次策略调用的上一控制步），与 `last_action` 相同。

`uv run --no-sync pytest -q tests/tasks/test_mimic_observations.py tests/envs/test_flip_mimic.py tests/managers/test_observation_history_lags.py`：
**19 passed**，`v2/section3-tests.log`。
`uv run --no-sync pytest -q tests/managers/test_observation_history_lags.py tests/managers/test_observation_buffers_noise.py tests/managers/test_observation_partial_reset.py tests/envs/test_observation_partial_reset.py tests/training/test_sim2sim_resolver.py tests/envs/mdp/test_joint_position_action.py tests/base/test_np_env.py tests/envs/test_manager_based_rl_env.py`：
**218 passed, 1 deselected**，`v2/section3-regression.log`。

### v2 追加：第 7.1 节

监督追加说明的 HEAD 为 `efdb3bb`。保留第4节未提交改动，先单独修正
`ref_root_pos_future_local`：参考 pelvis 的 xy 相对当前帧，z 为绝对高度；
参考当前姿态使用 MimicLite 的 `projected_yaw_quat`，x 轴水平投影范数严格大于0.1时取x，
否则取z轴投影并按x轴z分量符号取反。其他 yaw 用途及 `ref_root_ori_future_b` 不变。
训练/deploy各保留一份独立 NumPy 实现；manifest 记录 `yaw_method=projected_yaw_quat`、
`x_axis_xy_threshold=0.1`、`z_convention=absolute_height`。

225帧原参考 + 4096随机姿态 + 36个x轴近竖直用例，共4357个，float32/float64输入均
训练与部署 **逐位一致**。正常导入 MimicLite 因 `active_adaptation` 缺失失败；
从只读原仓库提取未修改的函数AST，并从上游固定提交 `b6a6b3f` 下载其真实数学依赖到本树日志，
仅加载 `projected_yaw_quat`、`quat_rotate`、`quat_from_yaw`，未加载仿真器。
与原Torch函数最大绝对误差：float32 **2.795406112e-7**，float64 **7.771561172e-16**。
来源hash、逐类误差及最大跳变位置见 `v2/mimiclite-projected-yaw-parity.json`；
复现命令 `uv run --no-sync python logs/flip-mimic-20261102/v2/compare_mimiclite_projected_yaw.py`。

原225帧最大相邻yaw跳变：旧atan2 **1.351009 rad**，新projected **2.642820 rad**；
原MimicLite Torch函数同为 **2.642820 rad**，最大位于116→117帧（fallback切换为x轴）。
这是按指定上游规则复现的结果，并非跳变减小。初测误加“新跳变更小”断言导致1失败；
删除任务未要求的假设，保留逐值语义验收，初测日志 `section71-tests-initial.log`。
新增测试含手算竖直姿态、独立SciPy旋转矩阵和原参考夹取；
`uv run --no-sync pytest -q -s tests/tasks/test_mimic_projected_yaw.py tests/tasks/test_mimic_observations.py tests/envs/test_flip_mimic.py tests/managers/test_observation_history_lags.py`：
**30 passed**，`section71-tests-final.log`；四个本节代码/测试文件ruff通过。
重新执行 owner diff，五对仍为 **0个非预期差异**，两份旧owner仍逐字节一致；
日志 `v2/owner-diff-after71.log`，完整diff仍在 `v2/owner-diff/`。

#### 已知问题（v2）

监督指出原npz的 `body_ang_vel_w` / 子body `body_lin_vel_w` 坐标约定有误
（存为 R·ω_world，空翻段最大差约12 rad/s），影响速度奖励目标而不影响actor。
本轮按用户决定保留原参考和速度奖励，与g157一致；未独立复测该速度误差。

#### 待监督确认（v2）

1. projected yaw在原参考上最大跳变反而增大，已与原Torch函数核对一致。
   按明确要求保留上游阈值/规则继续，不自行平滑或改变其他观测。
2. 第4节将沿用g157的torso yaw对齐方式；仅本项局部参考位置使用projected yaw。
   合成settle扩展的骨盆位置保守保持末帧；正式原参考不启用任何扩展。
3. 第8.4节启用push后，原四源检查因后端`geom_names`差异而拒绝构造。
   采用最小例外：仅所有事件均为已知根速度push（或无事件）时忽略该元数据差异；
   其他事件（包括未知自定义事件）继续严格比较，事件参数和源manifest不放宽。
   源构造和四源checkpoint导出使用相同规则，不改owner、后端或仿真行为。

### v2 第 4 节：导出与部署

manifest 为8项记录size/width、steps/lags、展平顺序、历史容量、存储阶段及reset填充值，
位置项含7.1的yaw和z语义。`parse_layout` 严格验证完整839布局，旧154/157路径保持兼容。
ReferenceMotion保存原npz的pelvis位置；ObservationBuilder实现17/3容量环形缓冲；
FIXSTAND/LOCO进入MIMIC统一清历史，传感器当前帧填满、动作全零。目标角仍不裁剪。
golden新增真实gyro、previous raw action、reset标志，默认不reset行为保留；
`--autoreset`开启原生终止/重置，`--autoreset-interval 24`仅缩短录制环境的timeout，
不更改训练owner。parity覆盖reset帧及其后3帧，实际839 checkpoint结果见第5节。

追加7.1后的导出测试：`uv run --no-sync pytest -q tests/training/test_motion_export.py`，
**31 passed**，`v2/section4-export-tests-after71.log`。
部署独立839测试35项，包含首末夹取、人工竖直姿态、绝对高度、环形回绕、两种FSM入口重入。
旧154、157 flip、157 dance对拍 **27 passed**，观测最大 **9.53674316e-7**、动作最大
**5.7220459e-6**，`section4-parity-154-157.log`。
全量 `uv run --no-sync --project deploy python -m pytest -q deploy/tests` 带上述两组157 case，
**74 passed**，见 `v2/section4-deploy-all.log`。无839 checkpoint时不将其称作真实839对拍。

部署环境：`uv venv --python /home/wsm/wang-sm/UniDR/.venv/bin/python deploy/.venv`成功；
`uv pip install --python deploy/.venv/bin/python -e './deploy[test]'`离线失败，缺cyclonedds缓存。
按授权回退到 `/home/wsm/wang-sm/UniDR-real-deploy/deploy/.venv`，通过
`PYTHONPATH=$PWD/deploy UV_PROJECT_ENVIRONMENT=<该venv> uv run --no-sync --project deploy python ...`
运行本树部署代码；未安装/改写共享环境。详见 `v2/deploy-venv.log`。

### v2 第 5 节：smoke中的dtype修正

首轮六组单源均完成64环境×20轮，但严格四源IPC和导出检查暴露了7.1的dtype回归：
projected yaw计算使用float64，局部位置输出使step actor观测升为float64。
单源RSL适配器会转float32，因而不能替代严格IPC验收。
复现 `uv run --no-sync pytest -q tests/envs/test_flip_mimic.py::test_mimic_actor_dimensions_and_partial_reset`：
新增真实step dtype断言失败（shape仍为2×839），`v2/obs-dtype-red.log`。
修复仅在本观测项输出端恢复float32；两个projected yaw函数仍保持逐位一致，语义/owner不变。
回归覆盖reset、step、partial reset和autoreset返回dtype。
首轮失败日志保留为 `v2/four-source-smoke.log`、`v2/export-genesis-mimic.log`，后续使用新目录重跑。

### v2 追加：第 8 节（以8.4为准）

更正起点HEAD为`92b5264`。在保留未提交工作的基础上，删除8.1曾加入的
`pose_range`和`velocity_range`覆盖。生产配置只修改`unidr_mimic.yaml`：
`joint_position_range=[-0.1,0.1]`；每环境独立计时、reset重采的1–3秒线速度push，
x/y为±0.2 m/s，z为±0.1 m/s，三个角速度分量均为0。
沿用已有命令/事件实现与软限位裁剪，没有新增运行时代码。
采样仍为start，参考仍为原225帧；根位姿、根速度和关节速度无新增扰动，
没有摩擦、质量、COM、重力、kp/kd、armature或任何bias事件。

运行`logs/flip-mimic-20261102/v2/run-readonly.sh uv run --no-sync python logs/flip-mimic-20261102/v2/dr8/compare_owners.py`。
五对owner均为**0个非预期差异**；两四源各54个leaf差异（非actor17），三单源各50个（非actor13）。
旧`unidr_single_gpu_g157`、`genesis_g157`仍与baseline逐字节一致。
原允许范围之外，最终只增加`env.commands.motion.params.joint_position_range`和
`env.events.push_robot`；根pose/velocity六轴零范围均与g157完全相同。
完整diff、逐条key、解析命令、共享owner SHA256和events字典见
`v2/dr8/owner-diff/{summary.json,commands.json,*.diff.json}`。
g157的Hydra链没有声明events，运行时默认为`{}`；参考reset由MotionCommand执行，
不是reset事件。全部mimic解析后的events只有push_robot，四个后端均未覆盖为null。
来源链见`v2/dr8/owner-diff/events-provenance.md`，14份完整解析YAML也保存在同目录。

8.4最终owner的观测/历史/导出/事件相关测试：
`uv run --no-sync pytest -q tests/envs/test_flip_mimic.py tests/tasks/test_mimic_observations.py tests/tasks/test_mimic_projected_yaw.py tests/managers/test_observation_history_lags.py tests/training/test_motion_export.py tests/envs/mdp/test_events.py`，
**131 passed**，日志`v2/dr8-related-tests-final.log`。

四后端读回命令为`logs/flip-mimic-20261102/v2/run-readonly.sh uv run --no-sync python logs/flip-mimic-20261102/v2/dr8/probe_state_push.py <backend> <output.json>`，
依次Genesis、Motrix、Isaac Sim IPC、Isaac Gym IPC，显式GPU0。
每后端4环境×8次reset（928个关节角样本）及20次push，全部退出0。
下面reset值是相对参考第0帧的最大绝对误差；根位置扣除env origin，姿态用相对四元数转Euler，
速度使用世界坐标读回。微小非零值为浮点误差，未新增根状态扰动。

| 项目 | Genesis | Motrix | Isaac Sim | Isaac Gym |
| --- | ---: | ---: | ---: | ---: |
| 关节初始角度扰动max，rad（生效） | 0.099802494 | 0.099802494 | 0.099802494 | 0.099802494 |
| 根位置误差，m | 0 | 0 | 5.96e-8 | 0 |
| 根姿态误差，rad | 9.31e-10 | 2.33e-10 | 5.96e-8 | 9.31e-10 |
| 根线速度误差，m/s | 3.73e-9 | 1.86e-9 | 0 | 0 |
| 根角速度误差，rad/s | 1.49e-8 | 1.49e-8 | 6.98e-10 | 6.98e-10 |
| 关节速度误差，rad/s | 0 | 0 | 0 | 0 |
| push x增量范围，m/s（生效） | [-0.198366,0.183731] | [-0.198366,0.183731] | [-0.198366,0.183731] | [-0.198366,0.183731] |
| push y增量范围，m/s（生效） | [-0.192083,0.199420] | [-0.192083,0.199420] | [-0.192083,0.199420] | [-0.192083,0.199420] |
| push z增量范围，m/s（生效） | [-0.099068,0.091486] | [-0.099068,0.091486] | [-0.099068,0.091486] | [-0.099068,0.091486] |
| push角速度变化/未触发env线速度变化 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 抽样间隔范围，s | [1.045527,2.999818] | [1.045527,2.999818] | [1.045527,2.999818] | [1.045527,2.999818] |

事件读回隔离了物理步：真实EventManager按0.02秒推进12秒，逐次调用前后读取公共robot.data，
同时验证每env独立计时及partial reset只重采选中环境。这样push增量不混入重力/接触造成的变化。
Isaac Gym的即时读回是IPC待提交状态，native setter在下一STEP提交；额外同初态对照
实测基线重复误差**0.000290252 m/s**，push后真实STEP差异**0.209775180 m/s**，
初态差为0、无autoreset覆盖，证明原生仿真受影响。该STEP差异含物理演化，不作为push采样范围。
其余后端为即时写入，全部无unsupported或静默跳过。
原始读回与完整分布见`v2/dr8/*-readback-8-4-full.json`，精简表见`v2/dr8/readback-summary.json`。

### v2 第 5 节：最终代码检查

所有正式验收的Python命令经`v2/run-readonly.sh`运行：共享环境、其他工作树和
`vendor/unisim`只读挂载，缓存/临时文件写入本工作树，显式`CUDA_VISIBLE_DEVICES=0`。
训练用共享venv且`--no-sync`；部署用第4节记录的已有部署venv，不改共享安装。

`run-readonly.sh env UV_NO_SYNC=1 make check`：Ruff格式/静态检查通过，mypy的156个
source文件通过；Pyright **10 errors, 1 warning**，因而整体退出非0。
三个报错源文件与基线`8763f24`逐字节一致，基线与当前Pyright输出归一化后完全相同。
最终代码复跑结果相同，证据为`v2/final-make-check.log`、`v2/pyright-baseline-comparison.txt`、
`v2/pyright-baseline-evidence.json`。另行完成`make check-tests`，通过。
本轮未扩大范围修改这些基线类型问题。

8.4最终owner下执行与`make test`相同的非slow集合：
`run-readonly.sh uv run --no-sync env -u UV_PROJECT_ENVIRONMENT python -m pytest -m 'not slow'`，
**2135 passed, 1 failed, 27 skipped, 859 deselected**，132.14秒，
`v2/final-nonslow-tests.log`（包含四源修复新增3项回归）。唯一失败为
`tests/base/test_backend_imports.py::test_unisim_dependency_uses_an_approved_source`：
共享venv的editable metadata指向`/home/wsm/wang-sm/UniDR/vendor/unisim`，
而实际导入和`UNILAB_LOCAL_UNISIM`均指向本工作树的vendor，检查要求二者相等。
这是环境安装元数据限制；未改vendor或共享安装来消除此失败。

此前全量检查曾缺少Go1、A2、Allegro和dance资产，已从已有只读来源复制37个缺失文件
（32,705,927 bytes）到本树，全部SHA256核验、不覆盖已有文件、保持gitignored。
清单`v2/assets-restored.json`；第一次全量结果20 failed、2113 passed是历史失败，不作为最终结果。
CLI测试通过在uv选定解释器后清除`UV_PROJECT_ENVIRONMENT`避免继承错误的CLI环境假设。
没有创建/更新PR，因此未运行`make test-all`和昂贵benchmark；slow测试未测。

### v2 第 5 节：新owner训练与部署smoke

最终单源批次为`v2/single-smokes-20261102T172829Z-2532307/`，代码`ab032cb`，
共享owner SHA256为`9445deee26534ceb3c60679117c83d1edde22a0da20b8f9799c8e36f6d304181`。
运行`bash logs/flip-mimic-20261102/v2/run-single-smokes.sh`，每组实际命令写在各目录
`command.sh`，核心为`uv run --no-sync train --algo ppo --task g1_flip_tracking --sim <backend> --profile <g157|mimic> algo.num_envs=64 algo.max_iterations=20 training.no_play=true`，
使用独立training/hydra目录，不覆盖save_interval。六组均完成20轮、退出0；
actor由157变839，critic均286。120条逐轮TensorBoard采样和checkpoint路径见该批次`summary.json`。

| 后端 | g157均值，秒/轮 | mimic均值，秒/轮 |
| --- | ---: | ---: |
| Genesis | 0.570538 | 0.593717 |
| Motrix | 0.211718 | 0.244004 |
| Isaac Sim | 1.666248 | 1.698913 |

耗时只作本次相同小规模参数下的相对参考，不作性能承诺。第8节前的两批单源是历史证据，
不作为新owner验收；被监督中断的四源结果作废并保留原日志。

第8.4后首个四源命令在构造前失败（`v2/dr8-four-source-smoke.log`）：
Isaac Sim/Gym/Genesis各只有`env.scene.entities.robot.geom_names`与common不同，
Motrix无差异，完整定位文件`v2/dr8-four-source-behavior-diff.json`。
旧检查仅在events为空时忽略此后端元数据；加入纯根速度push使它误判为行为差异。
`6b64372`在源构造和导出验证中加入仅针对根速度push的例外，其他事件保持严格。
真实owner回归先**2 failed, 1 passed**，修复后相关同步训练/导出测试
**73 passed, 1 deselected**；日志`v2/dr8-four-source-{red,green}.log`。
这不改变单源运行时或owner，因此六组新owner单源数据仍有效。

修复后执行`uv run --no-sync python scripts/train_unidr.py task=g1_flip_tracking/unidr_single_gpu_mimic algo.num_envs=2 algo.max_iterations=2 training.no_play=true`
并指定新目录`v2/dr8-four-source-smoke-fixed`及对应hydra目录，**退出0**。
四个后端各2环境、每轮24步、2轮，共**384 transitions**（每源96），
actor为839维、critic为286维，源IPC和PPO均通过严格float32检查。
两轮耗时2.426243/2.100228秒，进程总墙钟23.66秒；精简证据
`v2/dr8-four-source-smoke-fixed-summary.json`，原日志同名`.log`。
进一步在`6b64372`导出该四源`model_1.pt`，16个实测样本的ONNX最大误差
**1.341104507e-7**，保存`v2/dr8-four-source-bundle/`和`v2/dr8-four-source-export.log`，
证明新的共享行为比较同时支持真实四源checkpoint导出。

部署命令为`bash logs/flip-mimic-20261102/v2/dr8/run-deploy-acceptance.sh <新批次Genesis mimic training/model_19.pt>`，
完整命令、日志、golden、bundle及视频保存在`v2/dr8-deploy-20261102T173227Z-2535969/`。
导出64个实测样本的ONNX误差max **3.576278687e-7**；原参考225帧NPZ逐字节一致，
SHA256为`bd6785de42e569deb0f680057c0ff62449d3d99058e3c0c1ce437c373e8b604d`。
manifest含839布局、17/3历史容量、reset填充规则、projected yaw阈值0.1与绝对高度约定。

普通golden录制224步；原生autoreset golden录制100步，reset位置为`[0,24,48,72,96]`，
包含4次实际重置，每段都覆盖reset帧及后续3步。录制采用现有nominal回放覆盖：
关闭push和初始关节扰动，actor不加噪声，依据实际传感器逐步重建部署观测。
完整`deploy/tests`包含旧154、旧157 flip/dance及两组新839，共**86 passed, 2 skipped**；
两项skip仅因新839不含torso项，不适用旧torso时延测试。

| 对拍范围 | 最大观测绝对误差 | 最大动作绝对误差 |
| --- | ---: | ---: |
| 新839普通回放 | 3.57627869e-7 | 1.19209290e-6 |
| 新839 autoreset回放 | 1.60187483e-7 | 3.57627869e-7 |
| 全部旧/新case | 9.53674316e-7 | 5.72204590e-6 |

全部小于1e-4。`sim2sim_video.py`使用新bundle、关闭自碰撞、目标角不裁剪、hold=0，
完成224次策略推理和225帧视频，actor为839维，completed为true。
视频`sim2sim/front-reference.mp4`为172,601 bytes；smoke策略最终未站稳，不宣称空翻成功。
首次汇总脚本误把225帧等同于225次推理而失败；既有控制器在最后参考帧前结束推理，
仅修正验证脚本为224次并重跑汇总，保留`summary.log`和`summary-retry-note.md`。
实际导出、对拍、视频均一次成功。
最终代码再次重跑owner diff，仍0个非预期差异，两个旧owner逐字节一致；
最终`v2/dr8/owner-diff/summary.json`绑定`6b64372`和相同owner SHA256，
日志`v2/final-owner-diff.log`。`git diff 8763f24 HEAD -- src/unilab/base src/unilab/envs src/unilab/managers/action_manager.py vendor/unisim`仍为空。
文档契约检查最终**20 passed**（`v2/final-doc-tests-rerun.log`）；初次因报告中的
裸`actor`等式被识别为CLI override失败，改为中文维度表述后通过，未改文档检查器。

### v2 第 6 节：交付与未完成项

本轮任务要求的实现、四后端读回、六组单源/四源smoke、新owner重新导出、
逐项parity、autoreset与sim2sim流程均已完成。训练配置最终只启用无噪声839维actor、
关节奖励0.5、初始关节角±0.1和线速度push；没有参数DR或根初始扰动。

| 阶段 | 对应提交 |
| --- | --- |
| 第1节撤回与记录 | `53a1398`、`49eaf1c`、`d92ca71`、`a6e0491` |
| 第2节新owner | `f61b0d7` |
| 第3节确定性观测测试 | `f969ca1` |
| 第7.1节独立语义修正 | `522e499` |
| 第4节导出与部署 | `bf7fab4` |
| step观测float32修正 | `36c653e` |
| 第8/8.4节owner、diff和四后端读回 | `ab032cb` |
| 仅push的四源行为比较修正 | `6b64372` |
| 第5节最终smoke和数值记录 | `36ea737` |
| 第6节交付整理 | 本提交 |

主要交付文件：

- `src/unilab/conf/ppo/task/g1_flip_tracking/*mimic.yaml`：10个owner及最终8.4启用项。
- `src/unilab/tasks/motion_tracking/common/mimic_observations.py`、观测manager/环形缓冲和Sim2Sim契约：
  窗口、非连续历史、局部参考位置与float32输出；对应`tests/envs`、`tests/tasks`、`tests/managers`回归。
- `src/unilab/training/motion_export.py`、`synchronous.py`：839元数据与四源行为比较；
  对应`tests/training`回归。
- `deploy/unidr_g1_deploy/{bundle,math3d,observation,controller}.py`、
  `deploy/tools/record_golden.py`、`deploy/tests`：独立运行时、录制及旧/新对拍。
- 本报告及`logs/flip-mimic-20261102/v2/dr8/`中提交的脚本、owner diff、读回汇总；
  最终单源/四源/部署精简JSON随交付提交，大日志、checkpoint、bundle和视频保留本树gitignored路径。
- 第一轮的leadin脚本和资产仍保留，但最终owner不引用。

未完成的通用门禁只有两项：Pyright的10个基线类型错误，以及共享venv的1个安装元数据路径检查。
两者原因与证据见第5节，不能把它们报告为全绿。没有修改无关基线代码、共享环境或vendor来绕过检查。
slow测试、正式训练、真机运行未测；smoke策略表现不作为训练成功或真实空翻成功的证据。
原参考速度坐标问题按7.2保留；projected yaw最大相邻跳变增大已如实记录在「待监督确认」。
没有push远端、没有改写历史；`vendor/unisim`和旧g157均未修改。

## 第一轮历史记录（已由v2及第7/8节取代）

以下命令和数字只描述第一轮。噪声/bias、混合采样、动作延迟/滤波均未在最终owner启用。

历史任务来源：仓库根目录 `TASK-flip-mimic.md`。工作分支：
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

## 第一轮待监督确认（历史，非当前启用项）

1. MimicLite `tasks/observations/common.py` 中部分 `noise_std` 实为均匀半径或
   半区间，并非高斯标准差。本任务明确要求高斯，采用任务指定的高斯参数，
   不把它报告为与上游噪声分布完全相同。
2. MimicLite `JointPosition` 的 delay 单位是物理子步，reset 时采样整数
   `[1,3]`，alpha reset 时采样 `[0.8,1.0]` 并逐物理子步低通原始动作。
   “部署无延迟、alpha 为1在训练分布内”与严格 delay `[1,3]` 冲突：
   alpha 为1是连续分布边界，无延迟不在其支持集。采用指定训练参数，部署保持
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
