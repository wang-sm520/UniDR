"""Run a UniDR motion policy on the G1 (hardware or the DDS MuJoCo bridge).

Operator inputs (wireless remote, unitree_rl_lab convention; keyboard in brackets):
  L2 + up   [s]  PASSIVE/END -> FIXSTAND: interpolate to the clip's start pose
  L1 + up   [w]  FIXSTAND/END -> LOCO: locomotion policy stands in place (--loco-policy)
  R1 + X    [g]  FIXSTAND/LOCO -> MIMIC: start the clip
  L2 + B    [p]  any -> PASSIVE (damping); also on stale state, tilt, errors
                 [q]  damping for 1 s, save the log and quit
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .bundle import OnnxPolicy, load_bundle
from .controller import ControllerConfig, MotionController
from .sdk_io import G1LowLevel, init_channels, lowcmd_in_use, release_motion_mode

REMOTE_BINDINGS = (
    (("L2", "B"), "passive"),
    (("L2", "up"), "stand"),
    (("L1", "up"), "loco"),
    (("R1", "X"), "start"),
)
KEYS = {"s": "stand", "w": "loco", "g": "start", "p": "passive"}


def parse_script(text: str | None) -> list[tuple[float, str]]:
    """'0.5:stand,5:start' -> [(0.5, 'stand'), (5.0, 'start')] (headless simulation runs)."""
    if not text:
        return []
    items = []
    for part in text.split(","):
        at, event = part.split(":")
        if event not in ("stand", "loco", "start", "passive", "quit"):
            raise ValueError(f"Unknown scripted event {event!r}")
        items.append((float(at), event))
    return sorted(items)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--domain", type=int, default=0, help="0 = robot, 1 = bridge.py")
    p.add_argument("--interface", default=None, help="robot NIC (e.g. enp3s0); 'lo' for sim")
    p.add_argument(
        "--hardware", action="store_true", help="real robot: release motion mode, confirm"
    )
    p.add_argument("--log-dir", type=Path, default=Path("deploy_logs"))
    p.add_argument("--tick-dt", type=float, default=0.002)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--end-frame", type=int, default=None)
    p.add_argument("--end-mode", choices=("stand", "passive", "loco"), default="stand")
    p.add_argument(
        "--loco-policy",
        type=Path,
        default=None,
        help="unitree_rl_lab velocity policy dir (params/deploy.yaml, exported/policy.onnx)",
    )
    p.add_argument("--fixstand-duration", type=float, default=3.0)
    p.add_argument(
        "--settle",
        type=float,
        nargs=2,
        metavar=("BLEND_S", "HOLD_S"),
        default=None,
        help="append a synthetic return to the frame-0 stance after the clip",
    )
    p.add_argument("--no-align-heading", action="store_true")
    p.add_argument("--hold", type=float, default=None, help="append S s of the last frame")
    p.add_argument(
        "--prehold",
        type=float,
        default=None,
        help="prepend S s of frame 0: start MIMIC on the gantry, lower it while the policy "
        "holds the start pose, then the clip begins (needed for the flip start pose)",
    )
    p.add_argument(
        "--max-tilt",
        type=float,
        default=1.0,
        help="rad; <= 0 disables (only with a gantry, e.g. flips)",
    )
    p.add_argument("--script", default=None, help="timed events, e.g. '0.5:stand,5:start,30:quit'")
    p.add_argument("--no-keyboard", action="store_true")
    args = p.parse_args(argv)

    bundle = load_bundle(
        args.bundle,
        settle=tuple(args.settle) if args.settle else None,
        hold=args.hold,
        prehold=args.prehold,
    )
    config = ControllerConfig(
        tick_dt=args.tick_dt,
        fixstand_duration=args.fixstand_duration,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        end_mode=args.end_mode,
        align_heading=not args.no_align_heading,
        max_tilt=args.max_tilt if args.max_tilt > 0 else None,
    )
    locomotion = None
    if args.loco_policy is not None:
        from .locomotion import LocomotionPolicy  # noqa: PLC0415

        locomotion = LocomotionPolicy(args.loco_policy)
    controller = MotionController(bundle, OnnxPolicy(bundle), config, locomotion=locomotion)
    print(
        f"policy {bundle.checkpoint_sha256[:12]}  clip {bundle.reference.num_frames} frames "
        f"({bundle.reference.duration:.2f} s)  frames {config.start_frame}->{controller.end_frame}"
    )

    init_channels(args.domain, args.interface)
    if args.hardware:
        if args.domain != 0:
            raise SystemExit("--hardware requires domain 0")
        answer = input("Robot on gantry, area clear, E-stop in hand? type 'yes': ")
        if answer.strip() != "yes":
            return 1
        release_motion_mode()
    if lowcmd_in_use():
        raise SystemExit("Another process publishes rt/lowcmd; stop it first")
    io = G1LowLevel()
    io.wait_for_state()
    print(f"connected, mode_machine={io.mode_machine}")

    stop = threading.Event()
    if not args.no_keyboard and sys.stdin.isatty():

        def keyboard() -> None:
            for line in sys.stdin:
                key = line.strip().lower()
                if key == "q":
                    stop.set()
                    return
                if key in KEYS:
                    controller.request(KEYS[key])

        threading.Thread(target=keyboard, daemon=True).start()

    script = parse_script(args.script)
    held: set[str] = set()
    overruns, worst_late = 0, 0.0
    start = time.monotonic()
    next_tick = start
    last_mode = controller.mode
    try:
        while not stop.is_set():
            now = time.monotonic()
            while script and now - start >= script[0][0]:
                _, event = script.pop(0)
                if event == "quit":
                    stop.set()
                else:
                    controller.request(event)
            state, remote = io.latest()
            if remote is not None:
                for buttons, event in REMOTE_BINDINGS:
                    active = remote.pressed(*buttons)
                    if active and event not in held:
                        controller.request(event)
                    if active:
                        held.add(event)
                    else:
                        held.discard(event)
            io.publish(controller.tick(state, now))
            if controller.mode is not last_mode:
                print(
                    f"[{now - start:7.3f}] {last_mode.value} -> {controller.mode.value}: {controller.reason}"
                )
                last_mode = controller.mode
            next_tick += args.tick_dt
            late = time.monotonic() - next_tick
            if late > 0:
                overruns += late > args.tick_dt
                worst_late = max(worst_late, late)
                if late > 10 * args.tick_dt:
                    next_tick = time.monotonic()
            else:
                time.sleep(-late)
    except KeyboardInterrupt:
        pass
    finally:
        controller.request("passive")
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            state, _ = io.latest()
            io.publish(controller.tick(state, time.monotonic()))
            time.sleep(args.tick_dt)
        path = save_log(args, controller, overruns, worst_late)
        io.close()
        print(f"log: {path}")
    return 0


def save_log(args, controller: MotionController, overruns: int, worst_late: float) -> Path:
    args.log_dir.mkdir(parents=True, exist_ok=True)
    path = args.log_dir / f"run-{datetime.now():%Y%m%d-%H%M%S}.npz"
    meta = {
        "argv": sys.argv,
        "checkpoint_sha256": controller.bundle.checkpoint_sha256,
        "bundle": str(controller.bundle.root),
        "start_frame": controller.config.start_frame,
        "end_frame": controller.end_frame,
        "end_mode": controller.config.end_mode,
        "completed": controller.completed,
        "final_mode": controller.mode.value,
        "events": controller.log.events,
        "tick_overruns": overruns,
        "worst_tick_lateness_s": worst_late,
        "heading_align_quat": controller.builder.align.tolist(),
    }
    np.savez_compressed(path, meta=json.dumps(meta), **controller.log.arrays())
    return path


if __name__ == "__main__":
    raise SystemExit(main())
