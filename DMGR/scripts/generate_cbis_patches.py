#!/usr/bin/env python
"""Generate raw grayscale global anatomy and local lesion training patches."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401
from dmgr_medical.data.patches import PatchConfig, generate_training_patches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--global-size", type=int, default=256)
    parser.add_argument("--local-size", type=int, default=96)
    parser.add_argument("--global-per-image", type=int, default=4)
    parser.add_argument("--local-per-lesion", type=int, default=2)
    parser.add_argument("--lesion-margin", type=int, default=16)
    parser.add_argument("--mask-threshold", type=int, default=127)
    parser.add_argument("--tissue-threshold", type=int, default=5)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.7)
    parser.add_argument("--max-sampling-attempts", type=int, default=500)
    parser.add_argument(
        "--local-min-bright-components",
        type=int,
        default=0,
        help="Require at least this many small bright components in each Local patch; 0 disables filtering.",
    )
    parser.add_argument(
        "--local-min-peak-contrast",
        type=float,
        default=0.0,
        help="Minimum local peak-vs-background contrast in grayscale levels for Local bright components.",
    )
    parser.add_argument(
        "--local-max-component-area",
        type=int,
        default=256,
        help="Maximum area in pixels for a Local bright component.",
    )
    parser.add_argument(
        "--local-max-center-offset",
        type=int,
        help="Maximum distance in pixels from patch center to an accepted Local bright component.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PatchConfig(
        global_size=args.global_size,
        local_size=args.local_size,
        global_per_image=args.global_per_image,
        local_per_lesion=args.local_per_lesion,
        lesion_margin=args.lesion_margin,
        mask_threshold=args.mask_threshold,
        tissue_threshold=args.tissue_threshold,
        min_tissue_fraction=args.min_tissue_fraction,
        max_sampling_attempts=args.max_sampling_attempts,
        local_min_bright_components=args.local_min_bright_components,
        local_min_peak_contrast=args.local_min_peak_contrast,
        local_max_component_area=args.local_max_component_area,
        local_max_center_offset=args.local_max_center_offset,
        seed=args.seed,
    )
    patches = generate_training_patches(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        splits=args.splits,
        config=config,
    )
    print(f"Patch manifest: {args.output_dir / 'patch_manifest.csv'}")
    print(f"Patches: {len(patches)}")
    if len(patches):
        print(patches.groupby(["split", "kind"]).size().to_string())


if __name__ == "__main__":
    main()
