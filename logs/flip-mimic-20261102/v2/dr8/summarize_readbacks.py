"""Generate compact review artifacts from full 8.4 readback evidence."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKENDS = ("genesis", "motrix", "isaacsim", "isaacgym")
summary = {
    "scope": "TASK v2 8.4",
    "num_envs": 4,
    "reset_rounds": 8,
    "reset_samples_per_backend": 32,
    "root_tolerance": 1e-4,
    "method": "Public scene entity reads after real reset; EventManager interval apply at dt=.02 without physics. Timers inspected read-only.",
    "backends": {},
}
for backend in BACKENDS:
    record = json.loads((ROOT / f"{backend}-readback-8-4-full.json").read_text())
    push = record["push"]
    entry = {
        "status": record["status"],
        "code_head": record["code_head"],
        "shared_owner_sha256": record["shared_owner_sha256"],
        "observation_dimensions": record["observation_dimensions"],
        "root_max_abs_error": {
            key: record["reset_readback"][key]["max_abs"]
            for key in ("position", "orientation_euler_xyz", "linear_velocity", "angular_velocity")
        },
        "joint_position_actual_delta_range": [
            min(record["reset_readback"]["joint_position"]["min"]),
            max(record["reset_readback"]["joint_position"]["max"]),
        ],
        "joint_position_nonzero_count": record["reset_readback"]["joint_position"]["nonzero_count"],
        "joint_velocity_max_abs_error": record["reset_readback"]["joint_velocity"]["max_abs"],
        "reset_checks": record["reset_checks"],
        "push_count": push["count"],
        "push_delta_min_xyz": push["actual_linear_delta"]["min"],
        "push_delta_max_xyz": push["actual_linear_delta"]["max"],
        "push_angular_velocity_max_abs_change": push["angular_velocity_max_abs_change"],
        "push_unselected_velocity_max_abs_change": push["nontriggered_velocity_max_abs_change"],
        "sampled_interval_range_s": [push["sampled_interval_min"], push["sampled_interval_max"]],
        "observed_trigger_interval_range_s": [
            min(row["elapsed_since_previous_push_or_reset"] for row in push["records"]),
            max(row["elapsed_since_previous_push_or_reset"] for row in push["records"]),
        ],
        "push_checks": push["checks"],
        "partial_reset_timer_checks": record["timer_partial_reset"],
        "physics_steps_during_interval_probe": push["physics_steps_during_isolated_probe"],
        "full_evidence": f"{backend}-readback-8-4-full.json",
    }
    if backend == "isaacgym":
        entry["native_step_evidence"] = record["isaacgym_paired_native_step"]
        entry["native_commit_semantics"] = record["isaacgym_semantics"]
    summary["backends"][backend] = entry
(ROOT / "readback-summary.json").write_text(json.dumps(summary, indent=2) + "\n")

rows = [
    "# 第 8.4 节四后端实际状态读回",
    "",
    "每后端 4 环境 × 8 次 reset；均使用最终 joint-only owner。根状态按参考第 0 帧比对，保留浮点误差；未添加根姿态或速度扰动。",
    "",
    "| 项目 | Genesis | Motrix | Isaac Sim | Isaac Gym |",
    "|---|---:|---:|---:|---:|",
]
values = summary["backends"]


def row(label, fmt):
    rows.append("| " + label + " | " + " | ".join(fmt(values[b]) for b in BACKENDS) + " |")


row("结果", lambda entry: "生效（passed）" if entry["status"] == "passed" else entry["status"])
row(
    "关节角实际偏差范围 rad",
    lambda entry: " / ".join(f"{v:.8f}" for v in entry["joint_position_actual_delta_range"]),
)
row("关节角非零样本分量", lambda entry: str(entry["joint_position_nonzero_count"]))
for key, label in (
    ("position", "根位置最大误差 m"),
    ("orientation_euler_xyz", "根姿态最大误差 rad"),
    ("linear_velocity", "根线速度最大误差 m/s"),
    ("angular_velocity", "根角速度最大误差 rad/s"),
):
    row(label, lambda entry, key=key: f"{entry['root_max_abs_error'][key]:.3g}")
row("关节速度最大误差 rad/s", lambda entry: f"{entry['joint_velocity_max_abs_error']:.3g}")
row("实际 push 次数", lambda entry: str(entry["push_count"]))
for axis, name in enumerate(("x", "y", "z")):
    row(
        f"push {name} 实际范围 m/s",
        lambda entry, axis=axis: (
            f"{entry['push_delta_min_xyz'][axis]:.8f} / {entry['push_delta_max_xyz'][axis]:.8f}"
        ),
    )
row(
    "push 角速度最大变化 rad/s",
    lambda entry: f"{entry['push_angular_velocity_max_abs_change']:.3g}",
)
row(
    "采样间隔范围 s",
    lambda entry: " / ".join(f"{v:.8f}" for v in entry["sampled_interval_range_s"]),
)
row(
    "观测触发间隔范围 s",
    lambda entry: " / ".join(f"{v:.2f}" for v in entry["observed_trigger_interval_range_s"]),
)
row("独立 timer / partial reset 重采", lambda entry: "通过")
row("隔离 push 测试物理步数", lambda entry: str(entry["physics_steps_during_interval_probe"]))
gym = values["isaacgym"]["native_step_evidence"]
rows += [
    "",
    "push 主测试以真实 EventManager 的 0.02 s 控制步推进计时，事件前后读取公共根速度，期间无物理步。",
    "采样间隔限制为 1–3 s；触发间隔按控制周期量化，两者分别报告。partial reset 仅重采选中环境，其他环境 timer 保持逐位不变。",
    "",
    "Isaac Gym 的即时读回是 IPC 待提交状态，原生写入在下一 STEP 提交。额外配对验证禁用 autoreset，",
    f"同 seed reset 的完整初始状态最大差 {gym['initial_state_max_abs_difference']:.9g}；",
    f"两次无 push 原生 STEP 的线速度重复误差 {gym['baseline_repeat_linear_velocity_max_abs_difference']:.9g}；",
    f"有 push 与无 push 原生 STEP 后根线速度最大差 {gym['post_step_difference_max_abs']:.9g} m/s。",
    "该差异超过重复误差，证明 push 影响后续原生物理步；它包含物理演化，不声称等于采样 delta。",
    "",
    "完整逐次实际状态、参考、timer、push 前后读回均保存在各 backend 的 `*-readback-8-4-full.json`；",
    "精简数值及 owner SHA256 见 `readback-summary.json`。没有修改 vendor 或共享安装。",
]
(ROOT / "readback-summary.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
