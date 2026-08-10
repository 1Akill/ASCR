#!/usr/bin/env python3
"""Build a balanced real-reference conditional strength distribution for ASCR."""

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

from dmgr_medical.signal_calibration import (
    carrier_residual_features,
    conditional_reference_distribution_strengths,
    project_carrier_residual,
    solve_real_reference_strength,
)
from scripts.build_ascr_real_reference_adaptive import (
    _read,
    _sha256,
    build_real_reference,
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
    parser.add_argument(
        "--component-phase",
        type=int,
        help="Start the fixed five-component cycle at this component index.",
    )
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
    required = {
        "sample_id", "image_path", "background_path", "mask_path",
        "support_mask_path", "top", "left", "patch_size",
    }
    if missing := required - set(source.columns):
        raise ValueError(f"ASCR source manifest missing columns: {sorted(missing)}")
    if source.empty or source["sample_id"].duplicated().any():
        raise ValueError("ASCR source manifest must contain unique non-empty samples")

    prepared: list[tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = []
    reference_strengths: list[float] = []
    for _, row in source.iterrows():
        image = _read(row.image_path)
        carrier = _read(row.background_path)
        lesion = _read(row.mask_path) > 0
        support = _read(row.support_mask_path) > 0
        _, audit = solve_real_reference_strength(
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

    selected_strengths, components = conditional_reference_distribution_strengths(
        np.asarray(reference_strengths),
        offset=args.distribution_offset,
        phase=args.component_phase,
    )
    images_dir = args.output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    outside_max = 0
    for position, (row, image, carrier, lesion, support, reference_audit) in enumerate(prepared):
        strength = float(selected_strengths[position])
        projected = project_carrier_residual(image, carrier, support, strength)
        core_signal, support_mae = carrier_residual_features(
            projected, carrier, lesion, support
        )
        outside = ~support
        outside_max = max(
            outside_max,
            int(np.abs(projected[outside].astype(np.int16) - image[outside].astype(np.int16)).max(initial=0)),
        )
        destination = images_dir / f"{row.sample_id}.png"
        Image.fromarray(projected).save(destination)
        values = row.to_dict()
        values.update(
            {
                "image_path": str(destination.resolve()),
                "image_sha256": _sha256(destination),
                "ascr_carrier_residual_strength": strength,
                "ascr_carrier_projection": "real_reference_conditional_distribution_v1",
                "conditional_component": int(components[position]),
                "conditional_reference_strength": float(reference_audit["strength"]),
                "conditional_projected_core_signal": core_signal,
                "conditional_projected_support_mae": support_mae,
                "conditional_reference_target_mae": float(reference_audit["reference_target_mae"]),
                "conditional_reference_relative_error": float(reference_audit["relative_target_error"]),
            }
        )
        rows.append(values)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "manifest.csv", index=False)
    reference.to_csv(args.output_dir / "cbis_train_real_reference.csv", index=False)
    selected = result["ascr_carrier_residual_strength"].astype(float)
    adaptive = result["conditional_reference_strength"].astype(float)
    component_counts = result["conditional_component"].value_counts().sort_index()
    audit = {
        "source_manifest": str(args.source_manifest.resolve()),
        "source_manifest_sha256": _sha256(args.source_manifest),
        "real_manifest": str(args.real_manifest.resolve()),
        "real_manifest_sha256": _sha256(args.real_manifest),
        "selection_scope": "CBIS train reference only",
        "count": len(result),
        "reference_count": len(reference),
        "fixed_components": [0.05, 0.10, 0.25, 0.50],
        "adaptive_component": "conditional real-reference strength",
        "distribution_offset": args.distribution_offset,
        "component_phase": args.component_phase,
        "component_counts": {str(k): int(v) for k, v in component_counts.items()},
        "selected_strength_min": float(selected.min()),
        "selected_strength_mean": float(selected.mean()),
        "selected_strength_median": float(selected.median()),
        "selected_strength_max": float(selected.max()),
        "reference_strength_mean": float(adaptive.mean()),
        "reference_strength_median": float(adaptive.median()),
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
