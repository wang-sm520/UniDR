"""Resolve section-8 owners, reject unexpected changes, and record event provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import yaml

OUT = Path(__file__).resolve().parent / "owner-diff"
ROOT = Path(__file__).resolve().parents[4]
CONF = ROOT / "src/unilab/conf/ppo"
BASELINE = ROOT / "logs/flip-mimic-20261102/baseline"
PAIRS = ("unidr_single_gpu", "unidr_four_gpu", "genesis", "motrix", "isaacsim")
MISSING = object()
ZERO_RANGES = {axis: [0.0, 0.0] for axis in ("x", "y", "z", "roll", "pitch", "yaw")}
PUSH = {
    "func": "unilab.envs.mdp.push_by_setting_velocity",
    "mode": "interval",
    "interval_range_s": [1.0, 3.0],
    "is_global_time": False,
    "params": {
        "velocity_range": {
            "x": [-0.2, 0.2],
            "y": [-0.2, 0.2],
            "z": [-0.1, 0.1],
            "roll": [0.0, 0.0],
            "pitch": [0.0, 0.0],
            "yaw": [0.0, 0.0],
        }
    },
}
NEW_ALLOWED_ROOTS = (
    "env.commands.motion.params.joint_position_range",
    "env.events.push_robot",
)


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def serializable(value):
    return {"__missing__": True} if value is MISSING else value


def differences(a, b, key=""):
    # Descend into a newly introduced mapping: missing env.events must expose the
    # exact added event/fields rather than admitting the entire events namespace.
    if a is MISSING and isinstance(b, dict):
        a = {}
    if b is MISSING and isinstance(a, dict):
        b = {}
    if isinstance(a, dict) and isinstance(b, dict):
        for child in sorted(a.keys() | b.keys()):
            yield from differences(
                a.get(child, MISSING), b.get(child, MISSING), f"{key}.{child}".lstrip(".")
            )
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, f"{key}[{i}]")
    elif a != b:
        yield {"key": key, "g157": serializable(a), "mimic": serializable(b)}


def belongs(key, root):
    return key == root or key.startswith(root + ".") or key.startswith(root + "[")


def allowed(difference):
    key = difference["key"]
    if belongs(key, "env.observations.actor") or any(
        belongs(key, root) for root in NEW_ALLOWED_ROOTS
    ):
        return True
    if key == "reward.motion_joint_pos.weight":
        return difference["g157"] == 0 and difference["mimic"] == 0.5
    return (
        key.startswith("unidr.sources[")
        and key.endswith("].task")
        and isinstance(difference["g157"], str)
        and difference["mimic"] == difference["g157"].replace("_g157", "_mimic")
    )


def resolve(owner, *, backend=None):
    if backend is None:
        cmd = [
            "uv",
            "run",
            "--no-sync",
            "python",
            "scripts/train_unidr.py",
            f"task=g1_flip_tracking/{owner}",
        ]
    else:
        profile = owner.removeprefix(backend + "_")
        cmd = [
            "uv",
            "run",
            "--no-sync",
            "train",
            "--algo",
            "ppo",
            "--task",
            "g1_flip_tracking",
            "--sim",
            backend,
            "--profile",
            profile,
        ]
    cmd += ["--cfg", "job", "--resolve"]
    raw = subprocess.check_output(cmd, cwd=ROOT)
    (OUT / f"{owner}.yaml").write_bytes(raw)
    return yaml.safe_load(raw), cmd


def owner_chain(owner):
    """Record actual task defaults chains without importing or constructing backends."""
    path = CONF / "task/g1_flip_tracking" / f"{owner}.yaml"
    result = []

    def visit(current):
        data = yaml.safe_load(current.read_text())
        defaults = data.get("defaults", [])
        has_self = False
        for item in defaults:
            if item == "_self_":
                result.append(current)
                has_self = True
            elif isinstance(item, str) and item.startswith("/task/"):
                visit(CONF / (item.lstrip("/") + ".yaml"))
            else:
                raise ValueError(f"Unrecognized task default in {current}: {item}")
        if not has_self:
            result.append(current)

    visit(path)
    return result


def provenance(owner, cfg):
    files = [CONF / "config.yaml", *owner_chain(owner)]
    definitions = []
    for path in files:
        declarations = (yaml.safe_load(path.read_text()).get("env") or {}).get("events", {})
        for name, declaration in (declarations or {}).items():
            definitions.append(
                {"event": name, "owner": str(path.relative_to(ROOT)), "declaration": declaration}
            )
    events = cfg["env"].get("events", {})
    assert isinstance(events, dict), (owner, events)
    if not definitions:
        assert not events, (owner, "events without a task-owner declaration", events)
    return {
        "env_events_present_in_hydra": "events" in cfg["env"],
        "events": events,
        "task_defaults_chain": [str(path.relative_to(ROOT)) for path in files],
        "event_declarations_in_chain": definitions,
        "empty_mapping_source": (
            "Hydra owner 链未声明 env.events；ManagerBasedRlEnvCfg.events 通过 "
            "_manager_terms_field(default_factory=dict) 默认空字典。MotionCommand.reset "
            "负责原有参考状态 reset，不是 env.events 中的 reset 事件。"
            if not events
            else None
        ),
    }


def validate_mimic(owner, cfg):
    params = cfg["env"]["commands"]["motion"]["params"]
    expected = {
        "pose_range": ZERO_RANGES,
        "velocity_range": ZERO_RANGES,
        "joint_position_range": [-0.1, 0.1],
        "sampling_mode": "start",
        "motion_file": "motions/g1/flip_360_001__A304.npz",
    }
    for key, value in expected.items():
        assert params.get(key) == value, (owner, key, params.get(key), value)
    assert "joint_velocity_range" not in params, (owner, "unexpected joint_velocity_range")
    assert cfg["env"]["events"]["push_robot"] == PUSH, (owner, "push differs from section 8")
    actor = cfg["env"]["observations"]["actor"]
    assert actor["enable_corruption"] is False
    assert all(term.get("noise") is None for term in actor["terms"].values() if term)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shared_owner = CONF / "task/g1_flip_tracking/unidr_mimic.yaml"
    shared_owner_sha = hashlib.sha256(shared_owner.read_bytes()).hexdigest()
    summary = {
        "observed_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "shared_owner": {
            "path": str(shared_owner.relative_to(ROOT)),
            "sha256": shared_owner_sha,
            "has_uncommitted_changes": subprocess.call(
                ["git", "diff", "--quiet", "HEAD", "--", str(shared_owner.relative_to(ROOT))],
                cwd=ROOT,
            )
            != 0,
        },
        "new_allowed_roots": list(NEW_ALLOWED_ROOTS),
        "pairs": {},
        "source_owners": {},
    }
    events_report = {}
    commands = []
    for base in PAIRS:
        configs = {}
        for profile in ("g157", "mimic"):
            name = f"{base}_{profile}"
            cfg, cmd = resolve(name, backend=None if base.startswith("unidr") else base)
            configs[profile] = cfg
            commands.append(cmd)
            events_report[name] = provenance(name, cfg)
            write_json(f"{name}.events.json", events_report[name])
            print(
                f"{name} env.events = {json.dumps(cfg['env'].get('events', {}), ensure_ascii=False)}"
            )
        diffs = list(differences(configs["g157"], configs["mimic"]))
        unexpected = [d for d in diffs if not allowed(d)]
        write_json(f"{base}.diff.json", diffs)
        assert not unexpected, (base, unexpected)
        validate_mimic(f"{base}_mimic", configs["mimic"])
        for field in ("pose_range", "velocity_range"):
            previous = configs["g157"]["env"]["commands"]["motion"]["params"][field]
            current = configs["mimic"]["env"]["commands"]["motion"]["params"][field]
            assert previous == current == ZERO_RANGES, (base, field, previous, current)
        previous_events = configs["g157"]["env"].get("events", {})
        events = configs["mimic"]["env"]["events"]
        assert set(events) == set(previous_events) | {"push_robot"}, (base, events)
        assert all(events[name] == value for name, value in previous_events.items())
        summary["pairs"][base] = {
            "differences": len(diffs),
            "unexpected": unexpected,
            "full_diff_file": f"{base}.diff.json",
            "non_actor_difference_keys": [
                d["key"] for d in diffs if not belongs(d["key"], "env.observations.actor")
            ],
            "g157_events": previous_events,
            "mimic_events": events,
            "validated_motion_params": {
                key: configs["mimic"]["env"]["commands"]["motion"]["params"][key]
                for key in (
                    "pose_range",
                    "velocity_range",
                    "joint_position_range",
                    "sampling_mode",
                    "motion_file",
                )
            },
            "joint_velocity_range_absent": True,
            "root_pose_velocity_match_g157_zero_ranges": True,
        }
    for backend in ("isaacsim", "isaacgym", "genesis", "motrix"):
        owner = f"unidr_{backend}_mimic"
        cfg, cmd = resolve(owner)
        commands.append(cmd)
        validate_mimic(owner, cfg)
        assert set(cfg["env"]["events"]) == {"push_robot"}, (owner, cfg["env"]["events"])
        events_report[owner] = provenance(owner, cfg)
        write_json(f"{owner}.events.json", events_report[owner])
        summary["source_owners"][owner] = {"push_enabled": True, "events": cfg["env"]["events"]}
    summary["baseline_byte_identical"] = {}
    for name in ("unidr_single_gpu_g157", "genesis_g157"):
        previous = (BASELINE / f"{name}.yaml").read_bytes()
        current = (OUT / f"{name}.yaml").read_bytes()
        assert previous == current, name
        summary["baseline_byte_identical"][name] = {
            "identical": True,
            "bytes": len(current),
            "sha256": hashlib.sha256(current).hexdigest(),
        }
    assert hashlib.sha256(shared_owner.read_bytes()).hexdigest() == shared_owner_sha, (
        "Owner changed during collection"
    )
    write_json("summary.json", summary)
    write_json("commands.json", commands)
    write_json("events-provenance.json", events_report)
    lines = [
        "# 第 8 节 owner 与 events 核对",
        "",
        "按第 8.4 节收窄，5 对 owner 的结构化 diff 均只包含原允许项及新增 2 个路径；所有期望数值逐项严格验证。",
        "新增允许路径：",
        "",
        *[f"- `{path}`" for path in NEW_ALLOWED_ROOTS],
        "",
        "两个旧 owner 与 baseline 逐字节一致；四个四源子 owner 的 push 均启用。",
        "pose_range、velocity_range 与 g157 逐项相同且六轴范围均为零；未添加 joint_velocity_range。",
        "",
        "## g157 原有 events 与来源",
        "",
    ]
    for base in PAIRS:
        name = f"{base}_g157"
        entry = events_report[name]
        lines.extend(
            [
                f"### {name}",
                "",
                f"完整 env.events：`{json.dumps(entry['events'], ensure_ascii=False)}`。",
                entry["empty_mapping_source"] or "事件声明按下面 owner 链追踪。",
                "",
                "任务 defaults 链：",
                "",
                *[f"- `{path}`" for path in entry["task_defaults_chain"]],
                "",
            ]
        )
        for declaration in entry["event_declarations_in_chain"]:
            lines.append(f"- `{declaration['event']}` 来源 `{declaration['owner']}`。")
    lines.extend(
        [
            "## mimic 新增事件",
            "",
            "唯一新增项 push_robot 来自 `src/unilab/conf/ppo/task/g1_flip_tracking/unidr_mimic.yaml`。",
            "所有解析后的完整字典及声明位置见 `*.events.json` 与 `events-provenance.json`；",
            "逐条非 actor 差异见 `summary.json`，全部差异见五份 `*.diff.json`。",
            "",
        ]
    )
    (OUT / "events-provenance.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
