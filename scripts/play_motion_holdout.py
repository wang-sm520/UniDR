"""Evaluate the final deployment dance policy in nominal MuJoCo and record video."""

import argparse
from pathlib import Path

from unilab.visualization.motion_holdout import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, root=Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    main()
