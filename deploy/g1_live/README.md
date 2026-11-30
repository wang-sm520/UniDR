# G1 Orin NX · 官方 SDK2 真机电机接管运行时（`g1-live`）

直接基于宇树官方 `unitree_sdk2py`（`MotionSwitcherClient.ReleaseMode()` + `rt/lowstate` + `rt/lowcmd` + Linux `timerfd` 100 Hz 循环 / 50 Hz 策略）驱动 G1 29-DoF 电机，整合 **官方行走 (`loco-v0`) + 154 维舞蹈 (`dance-154`) + 839 维 MimicLite 后空翻 (`D-isaacsim-c5-s2`)**。

## 相比旧版 R3 适配器的关键改进

1. **直接接入官方电机控制链**：启动先确认 `rt/lowstate` 与 `mode_machine=5`，操作员输入 `yes` 后调用官方 `MotionSwitcherClient.ReleaseMode()` 释放原厂 `ai` 运控，确认 `rt/lowcmd` 无其他写入者后立刻进入 `PASSIVE` 阻尼 (`kp=0, kd=3`) 接管电机。
2. **修复 FixStand 起立姿态**：采用宇树官方 `unitree_rl_lab` 对称站立姿态（不再插值到后空翻第 0 帧的扭转姿态）。
3. **彻底消除板载 46 ms 调度抖动与 6.5% 掉速**：
   - 1 kHz `rt/lowstate` DDS 回调零分配，仅记录最新引用与时间戳；
   - 三个 ONNX 模型全部单线程 + 启动预热 + `OPENBLAS/OMP_NUM_THREADS=1`；
   - 默认 100 Hz 循环（`--tick-dt 0.010`，`decimation=2`，单 tick 预算 10 ms > 推理峰值 ~6 ms）+ Linux `timerfd` (`CLOCK_MONOTONIC`) 无累积漂移 + 保持帧零拷贝复用已签名 CRC 的 `LowCmd` + 动作期间暂停 GC。
4. **支持中途安全退回行走与退出阻尼**：动作中按 `L1 + up` 可直接切回 `LOCO` 平衡，任意时刻 `L2 + B` 或终端 `p`/`Ctrl-C` 立刻进阻尼。

## 遥控器与终端按键

| 操作 | 遥控器组合键 | 终端键盘 | 说明 |
|---|---|---|---|
| **急停阻尼** | `L2 + B` | `p` | 任意状态立刻进入 `PASSIVE` (`kp=0, kd=3`) |
| **起立插值** | `L2 + up` | `s` | `PASSIVE` → `FIXSTAND`（3 秒平滑插值到官方站姿） |
| **进入行走 / 退回平衡** | `L1 + up` | `w` | `FIXSTAND`（满 3 秒）→ `LOCO`；或动作中提前退回 `LOCO` |
| **行走控制** | 左摇杆前后/左右、右摇杆转向 | — | 官方 `unitree_rl_lab` 方向约定（`+ly, -lx, -rx`），带平滑滤波 |
| **触发舞蹈** | `F1 + A` | `d` | `LOCO` 松杆满 0.5 秒后触发（17.38 s），结束自动回 `LOCO` |
| **触发后空翻** | `F1 + X` | `f` | `LOCO` 松杆满 0.5 秒后触发（4.50 s，允许倒立），落地自动回 `LOCO` |
| **安全退出** | — | `q` 或 `Ctrl-C` | 持续发送 0.8 秒阻尼后退出并保存日志到 `deploy_logs/` |

## 启动方式

```bash
cd /home/unitree/unidr-deploy/site-20261130/g1-live

# 1) 正式接管真机电机（先确保机器人已上吊架、周围清空、急停在手）
bash run_live.sh

# 若已用手柄 L2+R2 切入调试模式，也可跳过 ReleaseMode RPC：
bash run_live.sh --skip-release

# 若需切换后空翻策略或改键位（例如实测发现 F1 未透传时）：
bash run_live.sh --flip four-c5-s1
bash run_live.sh --dance-keys L2+right --flip-keys L2+left

# 2) 只读监听实机状态与实体手柄按键（不释放原厂运控，不发电机命令）：
bash run_dry.sh
```
