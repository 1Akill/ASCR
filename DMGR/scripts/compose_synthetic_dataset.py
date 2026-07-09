#!/usr/bin/env python
"""Compose Global backgrounds and Local lesions into synthetic patches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.composition import (
    SUPPORTED_COMPOSITION_MODES,
    compose_dataset,
    generated_source_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=tuple(sorted(SUPPORTED_COMPOSITION_MODES)),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--background-dir", type=Path)
    parser.add_argument("--background-manifest", type=Path)
    parser.add_argument("--background-kind", default="global")
    parser.add_argument("--background-split", default="train")
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--local-manifest", type=Path)
    parser.add_argument("--local-kind", default="local")
    parser.add_argument("--local-split", default="train")
    parser.add_argument("--tissue-threshold", type=int, default=5)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.70)
    parser.add_argument("--max-location-attempts", type=int, default=500)
    parser.add_argument("--alpha-dilate", type=int, default=4)
    parser.add_argument("--alpha-blur-sigma", type=float, default=2.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    background_records = generated_source_records(
        directory=args.background_dir,
        manifest=args.background_manifest,
        kind=args.background_kind,
        split=args.background_split,
    )
    local_records = generated_source_records(
        directory=args.local_dir,
        manifest=args.local_manifest,
        kind=args.local_kind,
        split=args.local_split,
    )
    metadata = compose_dataset(
        mode=args.mode,
        output_dir=args.output_dir,
        count=args.count,
        seed=args.seed,
        background_records=background_records,
        local_records=local_records,
        overwrite=args.overwrite,
        tissue_threshold=args.tissue_threshold,
        min_tissue_fraction=args.min_tissue_fraction,
        max_location_attempts=args.max_location_attempts,
        alpha_dilate=args.alpha_dilate,
        alpha_blur_sigma=args.alpha_blur_sigma,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
