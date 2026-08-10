#!/usr/bin/env python
"""Generate reproducible grayscale medical-image samples from EMA weights."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--ddim-steps", type=int, default=100)
    parser.add_argument(
        "--sampler", choices=("ddim", "ddpm"), default="ddim"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from dmgr_medical.sampling import sample_checkpoint

    metadata = sample_checkpoint(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        ddim_steps=args.ddim_steps,
        seed=args.seed,
        device=args.device,
        overwrite=args.overwrite,
        sampler=args.sampler,
    )
    print(f"Saved {metadata['num_samples']} samples to {args.output_dir}")


if __name__ == "__main__":
    main()
