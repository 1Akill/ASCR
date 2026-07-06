#!/usr/bin/env python
"""Evaluate composed Global-Local synthetic samples."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.composites import evaluate_composites


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--reference-kind", default="global")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--tissue-threshold", type=int, default=5)
    parser.add_argument("--boundary-width", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_composites(
        manifest=args.manifest,
        output_dir=args.output_dir,
        reference_manifest=args.reference_manifest,
        reference_kind=args.reference_kind,
        train_split=args.train_split,
        val_split=args.val_split,
        tissue_threshold=args.tissue_threshold,
        boundary_width=args.boundary_width,
    )
    print(f"Saved composite quality report for {result['mode']} to {args.output_dir}")


if __name__ == "__main__":
    main()
