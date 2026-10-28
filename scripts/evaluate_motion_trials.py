"""Run ten paired initial-state trials of an audited dance policy on one backend."""

import argparse
from pathlib import Path

from unilab.visualization.motion_trials import evaluate_trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument(
        "--backend", choices=("mujoco", "isaacsim", "isaacgym", "genesis", "motrix"), required=True
    )
    args = parser.parse_args()
    evaluate_trials(
        args.checkpoint,
        args.output,
        args.samples,
        root=Path(__file__).resolve().parents[1],
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
