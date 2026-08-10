#!/usr/bin/env python
"""Train a single-channel DMGR global or local diffusion branch."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401
from dmgr_medical.training import load_training_config, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", help="Override config device, e.g. cuda:0")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_training_config(args.config)
    if args.device is not None:
        config["device"] = args.device
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    if args.resume is not None:
        config["resume"] = str(args.resume)
    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["training"]["num_workers"] = args.num_workers
    checkpoint = train(config)
    print(f"Final checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
