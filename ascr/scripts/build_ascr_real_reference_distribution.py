#!/usr/bin/env python
"""Build the frozen balanced real-reference ASCR v3 distribution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.real_reference import (
    balanced_conditional_strengths,
    build_real_reference,
    carrier_residual_features,
    project_carrier_residual,
    read_gray,
    solve_real_reference_strength,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=32)
    parser.add_argument("--reference-quantile", type=float, default=0.25)
    parser.add_argument("--inpaint-radius", type=int, default=5)
    parser.add_argument("--alpha-dilate", type=int, default=4)
    parser.add_argument("--alpha-blur-sigma", type=float, default=2.0)
    parser.add_argument("--min-strength", type=float, default=0.05)
    parser.add_argument("--max-strength", type=float, default=1.0)
    parser.add_argument("--grid-step", type=float, default=0.005)
    parser.add_argument("--distribution-offset", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference = build_real_reference(
        args.real_manifest,
        inpaint_radius=args.inpaint_radius,
        alpha_dilate=args.alpha_dilate,
        alpha_blur_sigma=args.alpha_blur_sigma,
    )
    source = pd.read_csv(args.source_manifest)
    prepared = []
    reference_strengths = []
    for row in source.itertuples():
        image = read_gray(row.image_path, base=args.source_manifest.parent)
        carrier = read_gray(row.background_path, base=args.source_manifest.parent)
        lesion = read_gray(row.mask_path, base=args.source_manifest.parent) > 0
        support = read_gray(
            row.support_mask_path, base=args.source_manifest.parent
        ) > 0
        audit = solve_real_reference_strength(
            image,
            carrier,
            lesion,
            support,
            reference["core_signal"].to_numpy(),
            reference["support_mae"].to_numpy(),
            neighbors=args.neighbors,
            quantile=args.reference_quantile,
            min_strength=args.min_strength,
            max_strength=args.max_strength,
            grid_step=args.grid_step,
        )
        reference_strengths.append(audit["strength"])
        prepared.append((row, image, carrier, lesion, support, audit))

    strengths, components = balanced_conditional_strengths(
        np.asarray(reference_strengths), offset=args.distribution_offset
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    images_dir = args.output_dir / "images"
    images_dir.mkdir()
    rows = []
    outside_max = 0
    for position, (row, image, carrier, lesion, support, audit) in enumerate(
        prepared
    ):
        strength = float(strengths[position])
        projected = project_carrier_residual(image, carrier, support, strength)
        core_signal, support_mae = carrier_residual_features(
            projected, carrier, lesion, support
        )
        outside = ~support
        outside_max = max(
            outside_max,
            int(
                np.abs(
                    projected[outside].astype(np.int16)
                    - image[outside].astype(np.int16)
                ).max(initial=0)
            ),
        )
        destination = images_dir / f"{row.sample_id}.png"
        Image.fromarray(projected).save(destination)
        rows.append(
            {
                "sample_id": str(row.sample_id),
                "image_path": str(destination.resolve()),
                "background_path": str(row.background_path),
                "mask_path": str(row.mask_path),
                "support_mask_path": str(row.support_mask_path),
                "top": int(row.top),
                "left": int(row.left),
                "patch_size": int(row.patch_size),
                "ascr_carrier_residual_strength": strength,
                "ascr_carrier_projection": "real_reference_conditional_distribution_v3",
                "conditional_component": int(components[position]),
                "conditional_reference_strength": float(audit["strength"]),
                "conditional_projected_core_signal": core_signal,
                "conditional_projected_support_mae": support_mae,
                "conditional_reference_target_mae": float(
                    audit["reference_target_mae"]
                ),
                "conditional_reference_relative_error": float(
                    audit["relative_target_error"]
                ),
            }
        )

    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "manifest.csv", index=False)
    reference.to_csv(args.output_dir / "cbis_train_real_reference.csv", index=False)
    component_counts = result["conditional_component"].value_counts().sort_index()
    audit = {
        "source_manifest": str(args.source_manifest.resolve()),
        "real_manifest": str(args.real_manifest.resolve()),
        "selection_scope": "CBIS train reference only",
        "count": len(result),
        "reference_count": len(reference),
        "fixed_components": [0.05, 0.10, 0.25, 0.50],
        "adaptive_component": "conditional real-reference strength",
        "component_counts": {
            str(key): int(value) for key, value in component_counts.items()
        },
        "outside_support_max_abs_uint8": outside_max,
        "neighbors": args.neighbors,
        "reference_quantile": args.reference_quantile,
        "grid_step": args.grid_step,
    }
    (args.output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
