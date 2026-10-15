"""Export a saved PPO motion policy with its verified inference contract."""

import argparse
from pathlib import Path

from unilab.training.motion_export import export_motion_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--observations", type=Path, help="Recorded NPZ containing float32 obs[N,D]"
    )
    parser.add_argument(
        "--steps", type=int, default=64, help="Real CPU rollout samples when no NPZ is supplied"
    )
    args = parser.parse_args()
    manifest = export_motion_policy(
        args.checkpoint,
        args.output,
        root=args.root,
        observations=args.observations,
        steps=args.steps,
    )
    print(f"Verified {manifest['input']['shape'][1]}-input policy: {args.output.resolve()}")


if __name__ == "__main__":
    main()
