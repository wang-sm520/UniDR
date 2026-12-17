"""Live Unitree SDK2 runner for G1 29-DoF (Walk + Dance + Flip).

Modes:
  --live     Real G1 hardware (domain 0, eth0): verifies rt/lowstate, releases
             factory MotionSwitcher service after confirmation, verifies no
             other rt/lowcmd writer, then publishes 500 Hz LowCmd starting in
             PASSIVE damping.
  --dry-run  Read-only on G1 (domain 0, eth0): subscribes rt/lowstate, never
             releases factory mode, never opens rt/lowcmd. Shows physical
             handset buttons live and measures exact on-board loop timing.
  --sim      DDS MuJoCo bridge (domain 1, lo): publishes rt/lowcmd directly
             without MotionSwitcherClient.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from g1_live_controller import (
    DEFAULT_LAYOUT,
    G1LiveController,
    load_layout,
)
from g1_live_io import (
    G1_29DOF_MODE_MACHINE,
    FastG1LowLevel,
    check_motion_mode,
    init_dds,
    lowcmd_in_use,
    release_motion_mode,
)
from unidr_g1_deploy.g1 import RemoteState

KEYBOARD_MAP = {
    "s": "stand",
    "w": "loco",
    "d": "dance",
    "f": "flip",
    "p": "passive",
}

UDP_MAGIC = b"G1T1"
UDP_FRAME_STRUCT = struct.Struct("<4scQQdiIff174f4f3f4f3f4f3f")  # 825 bytes (fits in single MTU)


class UdpTelemetrySender:
    """Zero-disk, non-blocking UDP telemetry mirror so flight logs survive NVMe stalls or power cuts."""

    def __init__(self, target: str | None) -> None:
        self.addr: tuple[str, int] | None = None
        self._sock: socket.socket | None = None
        self.run_id: int = int(time.time() * 1000) & 0xFFFFFFFFFFFFFFFF
        self.seq: int = 0
        self.sent_packets: int = 0
        if target:
            text = target.strip()
            if text:
                host, _, port_s = text.rpartition(":")
                if not host:
                    host, port = text, 55123
                else:
                    port = int(port_s)
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setblocking(False)
                self._sock = sock
                self.addr = (host, port)

    def _send_raw(self, payload: bytes) -> None:
        if self._sock is None or self.addr is None:
            return
        try:
            self._sock.sendto(payload, self.addr)
            self.sent_packets += 1
        except OSError:
            pass

    def send_json(self, kind: bytes, obj: dict[str, Any]) -> None:
        if self._sock is None:
            return
        body = json.dumps({"run_id": self.run_id, **obj}, ensure_ascii=False).encode("utf-8")
        self._send_raw(UDP_MAGIC + kind + body)

    def send_frame(
        self,
        *,
        t_val: float,
        frame: int,
        hw_tick: int,
        state_age: float,
        inference_ms: float,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        target: np.ndarray,
        action: np.ndarray,
        motor_tau_est: np.ndarray,
        motor_temperature: np.ndarray,
        pelvis_quat: np.ndarray,
        gyro: np.ndarray,
        pelvis_imu_quat: np.ndarray,
        pelvis_imu_gyro: np.ndarray,
        torso_imu_quat: np.ndarray,
        torso_imu_gyro: np.ndarray,
    ) -> None:
        if self._sock is None:
            return
        self.seq += 1
        joints_flat = np.concatenate(
            (
                np.asarray(joint_pos, dtype=np.float32),
                np.asarray(joint_vel, dtype=np.float32),
                np.asarray(target, dtype=np.float32),
                np.asarray(action, dtype=np.float32),
                np.asarray(motor_tau_est, dtype=np.float32),
                np.asarray(motor_temperature, dtype=np.float32),
            )
        )
        payload = UDP_FRAME_STRUCT.pack(
            UDP_MAGIC,
            b"F",
            self.run_id,
            self.seq,
            float(t_val),
            int(frame),
            int(hw_tick) & 0xFFFFFFFF,
            float(state_age),
            float(inference_ms),
            *joints_flat.tolist(),
            *np.asarray(pelvis_quat, dtype=np.float32).tolist(),
            *np.asarray(gyro, dtype=np.float32).tolist(),
            *np.asarray(pelvis_imu_quat, dtype=np.float32).tolist(),
            *np.asarray(pelvis_imu_gyro, dtype=np.float32).tolist(),
            *np.asarray(torso_imu_quat, dtype=np.float32).tolist(),
            *np.asarray(torso_imu_gyro, dtype=np.float32).tolist(),
        )
        self._send_raw(payload)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


class PeriodicClock:
    """Drift-free monotonic periodic timer (Linux timerfd, macOS monotonic fallback)."""

    def __init__(self, dt: float) -> None:
        self.dt = float(dt)
        self.overruns = 0
        self.using_timerfd = False
        self._tfd: int | None = None
        self._next_tick: float | None = None

        if sys.platform.startswith("linux"):
            try:
                from unitree_sdk2py.utils.timerfd import (
                    itimerspec,
                    timerfd_create,
                    timerfd_settime,
                )

                tfd = timerfd_create(1, 0)  # CLOCK_MONOTONIC = 1
                if tfd >= 0:
                    self._tfd = tfd
                    self._itimerspec = itimerspec
                    self._timerfd_settime = timerfd_settime
                    self.using_timerfd = True
            except Exception:
                self._tfd = None
                self.using_timerfd = False

    def start(self) -> float:
        now = time.monotonic()
        self._next_tick = now
        if self._tfd is not None:
            spec = self._itimerspec.from_seconds(self.dt, self.dt)
            if self._timerfd_settime(self._tfd, 0, ctypes.byref(spec), None) != 0:
                os.close(self._tfd)
                self._tfd = None
                self.using_timerfd = False
        return now

    def wait(self) -> None:
        if self._tfd is not None:
            while True:
                try:
                    buf = os.read(self._tfd, 8)
                    expiries = struct.unpack("Q", buf)[0]
                    if expiries > 1:
                        self.overruns += int(expiries - 1)
                    return
                except InterruptedError:
                    return
                except OSError as exc:
                    if exc.errno == errno.EINTR:
                        return
                    raise
        assert self._next_tick is not None
        self._next_tick += self.dt
        now = time.monotonic()
        rem = self._next_tick - now
        if rem > 0.0:
            if rem > 0.0005:
                time.sleep(rem - 0.0003)
            while time.monotonic() < self._next_tick:
                pass
        else:
            late = -rem
            if late > self.dt:
                self.overruns += int(late / self.dt)
            if late > 10.0 * self.dt:
                self._next_tick = time.monotonic()

    def close(self) -> None:
        if self._tfd is not None:
            try:
                os.close(self._tfd)
            finally:
                self._tfd = None


def resolve_site_bundles(
    site: Path | None,
    walk_arg: Path | None,
    dance_arg: Path | None,
    flip_arg: Path | None,
    flip_name: str,
) -> tuple[Path, Path, Path]:
    if site is not None:
        kit = site / "g1-field-20261130"
        walk = walk_arg or (kit / "loco-v0")
        dance = dance_arg or (site / "dance-154" / "bundle")
        flip_map = {
            "v2-exp3-unidr": site / "flip-v2" / "v2-exp3-unidr-9999",
            "v2-exp3-isaacsim": site / "flip-v2" / "v2-exp3-isaacsim-9999",
            "v2-exp2-unidr": site / "flip-v2" / "v2-exp2-unidr-9999",
            "v2-exp2-isaacsim": site / "flip-v2" / "v2-exp2-isaacsim-9999",
            "v2-exp1-unidr": site / "flip-v2" / "v2-exp1-unidr-9999",
            "v2-exp1-isaacsim": site / "flip-v2" / "v2-exp1-isaacsim-9999",
            "isaacsim-c5-s2": site / "finals" / "D-isaacsim-c5-s2" / "bundle",
            "isaacsim-c5-s1": site / "finals" / "D-isaacsim-c5-s1" / "bundle",
            "four-c5-s1": kit / "policies" / "four-c5-s1",
            "isaacgym-c5-s3": kit / "policies" / "isaacgym-c5-s3",
            "genesis-d-s2": kit / "policies" / "genesis-d-s2",
            "motrix-d-s3": kit / "policies" / "motrix-d-s3",
        }
        if flip_arg is not None:
            flip = flip_arg
        elif flip_name in flip_map:
            flip = flip_map[flip_name]
        else:
            flip = Path(flip_name)
        return walk, dance, flip

    if walk_arg is None or dance_arg is None or flip_arg is None:
        raise SystemExit("Provide either --site OR all of --walk, --dance, --flip-bundle")
    return walk_arg, dance_arg, flip_arg


def synthetic_remote(elapsed: float, layout: dict[str, list[str]]) -> RemoteState:
    schedule = (
        (0.5, ("L2", "up")),
        (4.0, ("L1", "up")),
        (6.0, tuple(layout["dance"])),
        (25.5, tuple(layout["flip"])),
    )
    for start, chord in schedule:
        if start <= elapsed < start + 0.15:
            return RemoteState.decode(RemoteState.encode(set(chord)))
    return RemoteState.decode(RemoteState.encode(set()))


def parse_script(spec: str | None) -> list[tuple[float, str]]:
    if not spec:
        return []
    out = []
    for item in spec.split(","):
        at, ev = item.split(":")
        ev = ev.strip()
        if ev not in ("stand", "loco", "dance", "flip", "passive", "quit"):
            raise ValueError(f"Unknown scripted event {ev!r}")
        out.append((float(at), ev))
    return sorted(out, key=lambda x: x[0])


def _stats_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64) * 1e3
    return {
        "count": int(arr.size),
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Real G1 motor control (domain 0)")
    mode.add_argument("--dry-run", action="store_true", help="Read-only G1 sensor/handset check")
    mode.add_argument("--sim", action="store_true", help="DDS MuJoCo sim bridge (domain 1)")

    p.add_argument("--site", type=Path, default=None, help="On-board site dir (auto-resolves policies)")
    p.add_argument("--walk", type=Path, default=None)
    p.add_argument("--dance", type=Path, default=None)
    p.add_argument("--flip-bundle", type=Path, default=None)
    p.add_argument(
        "--flip",
        default="v2-exp3-unidr",
        help=(
            "Named flip policy on --site "
            "(v2-exp3-unidr|v2-exp3-isaacsim|v2-exp2-unidr|v2-exp2-isaacsim|"
            "v2-exp1-unidr|v2-exp1-isaacsim|isaacsim-c5-s2|isaacsim-c5-s1|"
            "four-c5-s1|isaacgym-c5-s3|genesis-d-s2|motrix-d-s3)"
        ),
    )
    p.add_argument("--domain", type=int, default=None, help="DDS domain (default: 0 live/dry-run, 1 sim)")
    p.add_argument("--interface", default=None, help="NIC name (default: eth0 live/dry-run, lo sim)")
    p.add_argument("--layout", type=Path, default=None, help="JSON handset layout file")
    p.add_argument("--dance-keys", default=None, help="Override dance chord, e.g. 'F1+A' or 'L2+right'")
    p.add_argument("--flip-keys", default=None, help="Override flip chord, e.g. 'F1+X' or 'L2+left'")
    p.add_argument("--max-tilt", type=float, default=1.0, help="Tilt guard rad for LOCO/DANCE (<=0 disables)")
    p.add_argument("--strict-flip-tilt", action="store_true", help="Do NOT disable tilt guard during flip")
    p.add_argument(
        "--flip-stand-only",
        action="store_true",
        help="Replace flip reference with a pure upright standing clip (holds --flip-stand-frame, keeps tilt guard ON, NO jump)",
    )
    p.add_argument(
        "--flip-stand-seconds",
        type=float,
        default=5.0,
        help="Duration (s) for --flip-stand-only (default 5.0)",
    )
    p.add_argument(
        "--flip-stand-frame",
        type=int,
        default=200,
        help="Reference frame held for --flip-stand-only (default 200 = post-flip upright stand)",
    )
    p.add_argument(
        "--flip-start-frame",
        type=int,
        default=0,
        help="Start frame for flip clip (default 0; e.g. 175 for post-flip stand segment)",
    )
    p.add_argument(
        "--flip-end-frame",
        type=int,
        default=None,
        help="End frame for flip clip before auto-returning to LOCO (default clip end; e.g. 162 for early post-landing LOCO handoff)",
    )
    p.add_argument(
        "--use-torso-imu",
        action="store_true",
        help="Reconstruct pelvis quat/gyro from ±2000 deg/s rt/secondary_imu + waist encoders (avoids ±500 deg/s pelvis IMU saturation during backflip)",
    )
    p.add_argument("--fixstand-duration", type=float, default=3.0)
    p.add_argument("--tick-dt", type=float, default=0.010, help="Control loop period s (default 0.010 = 100 Hz; policy always 50 Hz)")
    p.add_argument("--seconds", type=float, default=None, help="Optional auto-stop duration in seconds")
    p.add_argument("--synthetic-keys", action="store_true", help="Drive built-in walk->dance->flip test sequence")
    p.add_argument("--script", default=None, help="Timed events '0.5:stand,4:loco,6:dance,26:flip,32:quit'")
    p.add_argument("--no-keyboard", action="store_true", help="Disable terminal keyboard shortcuts")
    p.add_argument("--yes", action="store_true", help="Skip interactive confirmation before ReleaseMode (--live)")
    p.add_argument("--skip-release", action="store_true", help="Skip MotionSwitcherClient.ReleaseMode (robot already in debug mode)")
    p.add_argument("--log-dir", type=Path, default=Path("deploy_logs"))
    p.add_argument("--no-save-log", action="store_true", help="Do not write NPZ log on exit")
    p.add_argument(
        "--telemetry-host",
        default=None,
        help="Optional non-blocking UDP telemetry mirror 'HOST:PORT' (zero disk I/O; survives NVMe stalls / power cuts)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    domain = args.domain if args.domain is not None else (1 if args.sim else 0)
    default_lo = "lo0" if sys.platform == "darwin" else "lo"
    interface = args.interface if args.interface is not None else (default_lo if args.sim else "eth0")

    if args.live and domain != 0:
        raise SystemExit("--live requires domain 0")
    if args.live and args.synthetic_keys:
        raise SystemExit("Refusing --synthetic-keys with --live motor control")

    walk_dir, dance_dir, flip_dir = resolve_site_bundles(
        args.site, args.walk, args.dance, args.flip_bundle, args.flip
    )
    layout = load_layout(args.layout, args.dance_keys, args.flip_keys)
    max_tilt = args.max_tilt if args.max_tilt > 0 else None

    print("[g1-live] Loading & warming up policies...", flush=True)
    ctrl = G1LiveController(
        walk_dir,
        dance_dir,
        flip_dir,
        layout=layout,
        max_tilt=max_tilt,
        allow_flip_inversion=not args.strict_flip_tilt,
        fixstand_duration=args.fixstand_duration,
        tick_dt=args.tick_dt,
        flip_start_frame=args.flip_start_frame,
        flip_end_frame=args.flip_end_frame,
        flip_stand_only_s=args.flip_stand_seconds if args.flip_stand_only else None,
        flip_stand_frame=args.flip_stand_frame,
    )
    info = ctrl.summary_info()
    print(f"[g1-live] Policies ready: {json.dumps(info, ensure_ascii=False)}", flush=True)

    requires_torso_imu = (
        info["flip"].get("imu_frame") == "torso" or info["dance"].get("imu_frame") == "torso"
    )
    use_torso_imu = bool(args.use_torso_imu or requires_torso_imu)
    if requires_torso_imu and not args.use_torso_imu:
        print(
            "[g1-live] Auto-enabling rt/secondary_imu (policy manifest requires imu_frame='torso').",
            flush=True,
        )

    print(f"[g1-live] Initializing Unitree DDS (domain={domain}, interface={interface})...", flush=True)
    init_dds(domain, interface)

    io = FastG1LowLevel(publish=False, use_torso_imu=use_torso_imu)
    udp = UdpTelemetrySender(args.telemetry_host)
    clock = PeriodicClock(ctrl.ctrl.config.tick_dt)
    stop = threading.Event()
    publishing = False

    def _on_signal(signum, _frame):
        print(f"\n[g1-live] Received signal {signum}; entering PASSIVE damping and stopping...", flush=True)
        stop.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _on_signal)

    release_info: dict[str, Any] | None = None
    startup_imu_align_deg: float | None = None
    transitions: list[dict[str, Any]] = []
    seen_chords: Counter[str] = Counter()
    policy_intervals: dict[str, list[float]] = {"loco": [], "dance": [], "flip": []}
    policy_work_s: list[float] = []
    hold_work_max_s = 0.0
    state_age_max_s = 0.0
    state_ages_50hz: list[float] = []
    hw_tick_lags_50hz: list[float] = []
    mimic_hw_ticks: list[int] = []
    mimic_pelvis_imu_quat: list[np.ndarray] = []
    mimic_pelvis_imu_gyro: list[np.ndarray] = []
    mimic_torso_imu_gyro: list[np.ndarray] = []
    mimic_torso_imu_quat: list[np.ndarray] = []
    mimic_frames = {"dance": 0, "flip": 0}
    last_policy_at: dict[str, float | None] = {"loco": None, "dance": None, "flip": None}
    last_printed_buttons: frozenset[str] = frozenset()
    obs_seen = 0
    auto_saved_obs = 0
    auto_saved_confirmed_obs = [0]
    save_threads: list[threading.Thread] = []

    def _build_summary() -> dict[str, Any]:
        return {
            "mode": "live" if args.live else ("sim" if args.sim else "dry-run"),
            "interface": interface,
            "domain": domain,
            "imu_source": (
                "torso_direct"
                if requires_torso_imu
                else ("torso_ik" if use_torso_imu else "pelvis")
            ),
            "startup_imu_alignment_deg": round(startup_imu_align_deg, 3) if startup_imu_align_deg is not None else None,
            "telemetry_host": args.telemetry_host,
            "udp_telemetry_packets": udp.sent_packets,
            "lowcmd_writer": publishing,
            "clock": "timerfd" if clock.using_timerfd else "monotonic",
            "mode_machine": io.mode_machine,
            "dds_states": io.state_count,
            "secondary_imu_states": io.secondary_imu_count,
            "dds_cmds": io.cmd_count,
            "timer_overruns": clock.overruns,
            "release_info": release_info,
            "transitions": list(transitions),
            "mimic_frames": dict(mimic_frames),
            "state_age": {**_stats_ms(state_ages_50hz), "max_all_ticks_ms": round(state_age_max_s * 1e3, 3)},
            "hw_tick_lag": {**_stats_ms(hw_tick_lags_50hz), "max_all_ticks_ms": round(io.max_hw_tick_lag_ms, 3)},
            "policy_work": _stats_ms(policy_work_s),
            "hold_work_max_ms": round(hold_work_max_s * 1e3, 3),
            "policy_interval": {k: _stats_ms(v) for k, v in policy_intervals.items()},
            "physical_chords": dict(seen_chords),
        }

    def _fsync_dir(path: Path) -> None:
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    def _write_log_files(
        summary_snap: dict[str, Any],
        rows_snap: dict[str, list[Any]],
        events_snap: list[Any],
        hw_ticks_snap: list[int],
        pelvis_q_snap: list[np.ndarray],
        pelvis_g_snap: list[np.ndarray],
        torso_g_snap: list[np.ndarray],
        torso_q_snap: list[np.ndarray],
        *,
        suffix: str = "",
        prefix_label: str = "Logs saved",
        confirm_counter: list[int] | None = None,
    ) -> None:
        try:
            args.log_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            stem = f"g1-live-{stamp}{suffix}"
            json_path = args.log_dir / f"{stem}.json"
            json_bytes = (json.dumps(summary_snap, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            with open(json_path, "wb") as fh:
                fh.write(json_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            n_rows = len(rows_snap.get("time", []))
            if n_rows > 0:
                arrays: dict[str, Any] = {}
                for key, vals in rows_snap.items():
                    if not vals:
                        continue
                    vals_n = vals[:n_rows]
                    shapes = {np.asarray(v).shape for v in vals_n}
                    if len(shapes) == 1:
                        arrays[key] = np.stack(vals_n)
                    elif key == "obs":
                        arrays["obs_dim"] = np.array([np.asarray(v).shape[-1] for v in vals_n], dtype=np.int32)
                if len(hw_ticks_snap) >= n_rows:
                    arrays["hw_tick"] = np.array(hw_ticks_snap[:n_rows], dtype=np.uint32)
                if len(pelvis_q_snap) >= n_rows:
                    arrays["pelvis_imu_quat"] = np.stack(pelvis_q_snap[:n_rows])
                if len(pelvis_g_snap) >= n_rows:
                    arrays["pelvis_imu_gyro"] = np.stack(pelvis_g_snap[:n_rows])
                if len(torso_g_snap) >= n_rows:
                    arrays["torso_imu_gyro"] = np.stack(torso_g_snap[:n_rows])
                    arrays["torso_imu_quat"] = np.stack(torso_q_snap[:n_rows])
                npz_path = args.log_dir / f"{stem}.npz"
                tmp_npz_path = args.log_dir / f".{stem}.npz.tmp"
                with open(tmp_npz_path, "wb") as fh:
                    np.savez_compressed(
                        fh,
                        meta=json.dumps({"summary": summary_snap, "events": events_snap}),
                        **arrays,
                    )
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_npz_path, npz_path)
                _fsync_dir(args.log_dir)
                if confirm_counter is not None and n_rows > confirm_counter[0]:
                    confirm_counter[0] = n_rows
                print(f"[g1-live] {prefix_label}: {json_path}, {npz_path}", flush=True)
            else:
                _fsync_dir(args.log_dir)
                print(f"[g1-live] Summary saved: {json_path}", flush=True)
        except Exception as exc:
            print(f"[g1-live] WARNING: local log save failed ({type(exc).__name__}: {exc})", flush=True)

    try:
        wait_label = "rt/lowstate + rt/secondary_imu" if use_torso_imu else "rt/lowstate"
        print(f"[g1-live] Waiting for {wait_label}...", flush=True)
        io.wait_for_state(timeout=8.0)
        startup_imu_align_deg = io.imu_alignment_deg()
        sec_info = (
            f", secondary_imu_count={io.secondary_imu_count}, imu_gravity_diff={startup_imu_align_deg:.2f}deg"
            if use_torso_imu and startup_imu_align_deg is not None
            else ""
        )
        print(
            f"[g1-live] Connected to {wait_label}: mode_machine={io.mode_machine} "
            f"(state_count={io.state_count}{sec_info}, clock={'timerfd' if clock.using_timerfd else 'monotonic'})",
            flush=True,
        )
        if use_torso_imu and startup_imu_align_deg is not None and startup_imu_align_deg > 10.0:
            raise SystemExit(
                f"Refusing torso IMU mode: torso->pelvis gravity mismatch {startup_imu_align_deg:.2f} deg > 10.0 deg! "
                "Check waist encoders and IMU orientation before enabling motors."
            )
        if io.mode_machine != G1_29DOF_MODE_MACHINE:
            raise SystemExit(
                f"Expected G1 29-DoF mode_machine={G1_29DOF_MODE_MACHINE}, got {io.mode_machine}"
            )

        udp.send_json(
            b"H",
            {
                "mode": "live" if args.live else ("sim" if args.sim else "dry-run"),
                "imu_source": (
                    "torso_direct"
                    if requires_torso_imu
                    else ("torso_ik" if use_torso_imu else "pelvis")
                ),
                "startup_imu_alignment_deg": round(startup_imu_align_deg, 3) if startup_imu_align_deg is not None else None,
                "flip_name": args.flip,
                "policy_info": info,
            },
        )

        if args.live:
            if not args.skip_release:
                code, cur_mode = check_motion_mode(timeout=3.0)
                print(f"[g1-live] MotionSwitcher CheckMode: code={code}, result={cur_mode}", flush=True)
                if code != 0:
                    raise SystemExit(
                        f"MotionSwitcher CheckMode failed (code={code}). "
                        "If robot is already in debug mode (L2+R2), retry with --skip-release."
                    )
            else:
                cur_mode = None

            dance_keys_str = "+".join(layout["dance"])
            flip_keys_str = "+".join(layout["flip"])
            imu_label = (
                f"{'torso_direct' if requires_torso_imu else 'torso_ik'} (rt/secondary_imu ±2000 deg/s, align={startup_imu_align_deg:.2f}deg)"
                if use_torso_imu and startup_imu_align_deg is not None
                else "pelvis (rt/lowstate ±500 deg/s)"
            )
            telemetry_label = f"udp://{udp.addr[0]}:{udp.addr[1]} (real-time, zero-disk)" if udp.addr else "local disk only"
            flip_desc = (
                f"839-D STAND-ONLY ({info['flip']['duration_s']:.2f}s, hold f={info['flip']['stand_frame']}, tilt guard ON, NO jump!)"
                if info["flip"].get("stand_only")
                else f"839-D backflip ({info['flip']['duration_s']:.2f}s, f={info['flip']['start_frame']}..{info['flip']['end_frame']}, {'inversion allowed' if info['allow_flip_inversion'] else 'tilt guard ON'})"
            )
            print(
                "\n================ G1 LIVE MOTOR CONTROL ================\n"
                f"  Interface : {interface} (domain {domain})\n"
                f"  IMU       : {imu_label}\n"
                f"  Telemetry : {telemetry_label}\n"
                f"  Active OS : {cur_mode}\n"
                f"  PASSIVE   : L2 + B      (or terminal 'p') — immediate damping\n"
                f"  FIXSTAND  : L2 + up     (or terminal 's') — 3s official upright stand\n"
                f"  LOCO      : L1 + up     (or terminal 'w') — walk / balance (also aborts dance/flip)\n"
                f"  DANCE     : {dance_keys_str:<11s} (or terminal 'd') — 154-D dance ({info['dance']['duration_s']:.2f}s)\n"
                f"  FLIP      : {flip_keys_str:<11s} (or terminal 'f') — {flip_desc}\n"
                f"  QUIT      : Ctrl-C      (or terminal 'q') — 0.8s damping then exit\n"
                "=======================================================\n",
                flush=True,
            )

            if not args.yes:
                answer = input(
                    "Confirm robot is safely supported/hoisted, area clear, and E-stop ready. "
                    "Type 'yes' to take over motors: "
                )
                if answer.strip().lower() != "yes":
                    print("[g1-live] Aborted by operator; motors untouched.", flush=True)
                    return 1

            if not args.skip_release:
                print("[g1-live] Calling Unitree MotionSwitcherClient.ReleaseMode()...", flush=True)
                release_info = release_motion_mode(timeout=5.0)
                print(f"[g1-live] MotionSwitcher released: {release_info}", flush=True)

            if lowcmd_in_use(0.5):
                raise SystemExit(
                    "Another process is STILL publishing rt/lowcmd! Refusing to fight motors."
                )
            io.enable_publish()
            publishing = True
            print("[g1-live] MOTOR CONTROL ACTIVE in PASSIVE damping (kp=0, kd=3).", flush=True)

        elif args.sim:
            if lowcmd_in_use(0.2):
                raise SystemExit("Another process already publishes rt/lowcmd on sim domain")
            io.enable_publish()
            publishing = True
            print("[g1-live] SIM MOTOR CONTROL ACTIVE in PASSIVE damping.", flush=True)
        else:
            code, cur_mode = check_motion_mode(timeout=2.0)
            print(
                f"[g1-live] DRY-RUN (read-only, NO motor commands). "
                f"MotionSwitcher CheckMode=({code}, {cur_mode})",
                flush=True,
            )

        # Optional terminal keyboard thread.
        if not args.no_keyboard and sys.stdin.isatty():
            def _keyboard_worker() -> None:
                for line in sys.stdin:
                    key = line.strip().lower()
                    if key == "q":
                        stop.set()
                        return
                    if key in KEYBOARD_MAP:
                        ctrl.request_keyboard(KEYBOARD_MAP[key])
            threading.Thread(target=_keyboard_worker, daemon=True).start()

        script = parse_script(args.script)
        io.reset_lag_monitor()
        start = clock.start()
        obs_seen = 0

        while not stop.is_set():
            raw_msg, raw_stamp, actual_remote, pelvis_quat = io.latest_remote_and_quat()
            t0 = time.monotonic()
            elapsed = t0 - start
            if args.seconds is not None and elapsed >= args.seconds:
                break

            while script and elapsed >= script[0][0]:
                _, ev = script.pop(0)
                if ev == "quit":
                    stop.set()
                else:
                    ctrl.request_keyboard(ev)
            if stop.is_set():
                break

            if raw_msg is not None:
                age = t0 - raw_stamp
                if age > state_age_max_s:
                    state_age_max_s = age
            if actual_remote is not None and actual_remote.buttons:
                chord_str = "+".join(sorted(actual_remote.buttons))
                seen_chords[chord_str] += 1
                if actual_remote.buttons != last_printed_buttons and (args.dry_run or ctrl.mode == "passive"):
                    print(f"[{elapsed:7.3f}s] [REMOTE] buttons={sorted(actual_remote.buttons)}", flush=True)
                    last_printed_buttons = actual_remote.buttons
            elif actual_remote is not None and last_printed_buttons:
                last_printed_buttons = frozenset()

            remote = synthetic_remote(elapsed, layout) if args.synthetic_keys else actual_remote

            def _get_full_state():
                if raw_msg is None:
                    return None
                st, _ = io.decode_full(raw_msg, raw_stamp)
                return st

            before_mode = ctrl.mode
            cmd, event_note, ran_policy = ctrl.step(
                t0, raw_stamp, remote, pelvis_quat, _get_full_state
            )

            if publishing:
                io.publish(cmd)

            after_mode = ctrl.mode
            if after_mode != before_mode:
                reason = event_note or ctrl.ctrl.reason
                print(f"[{elapsed:7.3f}s] {before_mode} -> {after_mode}: {reason}", flush=True)
                tr = {"t": round(elapsed, 4), "from": before_mode, "to": after_mode, "reason": str(reason)}
                transitions.append(tr)
                udp.send_json(b"E", tr)
                for k in last_policy_at:
                    last_policy_at[k] = None
            elif event_note and event_note.startswith("ignored"):
                print(f"[{elapsed:7.3f}s] {event_note}", flush=True)

            cur_obs = len(ctrl.ctrl.log.rows["obs"])
            if cur_obs > obs_seen:
                mimic_frames[ctrl.skill] += cur_obs - obs_seen
                mimic_hw_ticks.append(io.last_hw_tick)
                raw_pelvis = io.latest_raw_pelvis_imu()
                if raw_pelvis is not None:
                    p_raw_q, p_raw_g = raw_pelvis
                    mimic_pelvis_imu_quat.append(p_raw_q)
                else:
                    p_raw_q = np.full(4, np.nan, dtype=np.float64)
                    p_raw_g = np.full(3, np.nan, dtype=np.float64)
                if use_torso_imu:
                    snap = io.latest_secondary_imu_snapshot()
                    if snap is not None:
                        p_raw_g, t_raw_g, t_raw_q = snap
                        mimic_pelvis_imu_gyro.append(p_raw_g)
                        mimic_torso_imu_gyro.append(t_raw_g)
                        mimic_torso_imu_quat.append(t_raw_q)
                    else:
                        t_raw_g = np.full(3, np.nan, dtype=np.float64)
                        t_raw_q = np.full(4, np.nan, dtype=np.float64)
                else:
                    mimic_pelvis_imu_gyro.append(p_raw_g)
                    t_raw_g = np.full(3, np.nan, dtype=np.float64)
                    t_raw_q = np.full(4, np.nan, dtype=np.float64)
                rows = ctrl.ctrl.log.rows
                udp.send_frame(
                    t_val=rows["time"][-1],
                    frame=rows["frame"][-1],
                    hw_tick=io.last_hw_tick,
                    state_age=rows["state_age"][-1],
                    inference_ms=rows["inference_ms"][-1],
                    joint_pos=rows["joint_pos"][-1],
                    joint_vel=rows["joint_vel"][-1],
                    target=rows["target"][-1],
                    action=rows["action"][-1],
                    motor_tau_est=rows["motor_tau_est"][-1],
                    motor_temperature=rows["motor_temperature"][-1],
                    pelvis_quat=rows["pelvis_quat"][-1],
                    gyro=rows["gyro"][-1],
                    pelvis_imu_quat=p_raw_q,
                    pelvis_imu_gyro=p_raw_g,
                    torso_imu_quat=t_raw_q,
                    torso_imu_gyro=t_raw_g,
                )
                obs_seen = cur_obs

            exited_mimic = before_mode in ("dance", "flip") and after_mode != before_mode
            if (after_mode == "passive" or exited_mimic) and not args.no_save_log and (args.live or args.sim) and obs_seen > auto_saved_obs:
                auto_saved_obs = obs_seen
                summary_snap = _build_summary()
                rows_snap = {k: list(v) for k, v in ctrl.ctrl.log.rows.items()}
                events_snap = list(ctrl.ctrl.log.events)
                hw_snap = list(mimic_hw_ticks)
                pq_snap = list(mimic_pelvis_imu_quat)
                pg_snap = list(mimic_pelvis_imu_gyro)
                tg_snap = list(mimic_torso_imu_gyro)
                tq_snap = list(mimic_torso_imu_quat)
                t_save = threading.Thread(
                    target=_write_log_files,
                    args=(summary_snap, rows_snap, events_snap, hw_snap, pq_snap, pg_snap, tg_snap, tq_snap),
                    kwargs={
                        "suffix": "-autosave",
                        "prefix_label": "Auto-saved log (fsynced)",
                        "confirm_counter": auto_saved_confirmed_obs,
                    },
                    daemon=True,
                )
                t_save.start()
                save_threads.append(t_save)

            work = time.monotonic() - t0
            if ran_policy:
                policy_work_s.append(work)
                if raw_msg is not None:
                    state_ages_50hz.append(t0 - raw_stamp)
                    hw_tick_lags_50hz.append(io.hw_tick_lag_ms / 1e3)
                if after_mode in policy_intervals:
                    prev = last_policy_at[after_mode]
                    if prev is not None:
                        policy_intervals[after_mode].append(t0 - prev)
                    last_policy_at[after_mode] = t0
            elif work > hold_work_max_s:
                hold_work_max_s = work

            clock.wait()

    except KeyboardInterrupt:
        pass
    finally:
        ctrl.restore_gc()
        if publishing:
            print("[g1-live] Sending 0.8s PASSIVE damping before exit...", flush=True)
            ctrl.request_keyboard("passive")
            end_damp = time.monotonic() + 0.8
            while time.monotonic() < end_damp:
                raw_msg, raw_stamp, actual_remote, pelvis_quat = io.latest_remote_and_quat()
                now = time.monotonic()
                cmd, _, _ = ctrl.step(
                    now,
                    raw_stamp,
                    actual_remote,
                    pelvis_quat,
                    lambda: io.decode_full(raw_msg, raw_stamp)[0] if raw_msg is not None else None,
                )
                try:
                    io.publish(cmd)
                except Exception:
                    break
                time.sleep(ctrl.ctrl.config.tick_dt)
        clock.close()
        io.close()

        for t_save in save_threads:
            if t_save.is_alive():
                print("[g1-live] Waiting for background autosave log to finish...", flush=True)
            t_save.join(timeout=20.0)

        summary = _build_summary()
        udp.send_json(b"S", {"summary": summary})
        udp.close()
        print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)

        if not args.no_save_log and (args.live or args.sim):
            if obs_seen > auto_saved_confirmed_obs[0] or auto_saved_confirmed_obs[0] == 0:
                _write_log_files(
                    summary,
                    {k: list(v) for k, v in ctrl.ctrl.log.rows.items()},
                    list(ctrl.ctrl.log.events),
                    list(mimic_hw_ticks),
                    list(mimic_pelvis_imu_quat),
                    list(mimic_pelvis_imu_gyro),
                    list(mimic_torso_imu_gyro),
                    list(mimic_torso_imu_quat),
                )
            else:
                # Already confirmed auto-saved all mimic frames in PASSIVE; just persist final exit summary JSON.
                _write_log_files(summary, {"time": []}, [], [], [], [], [], [])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
