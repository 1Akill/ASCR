#!/usr/bin/env python3
"""Build real-reference, pair-adaptive carrier strengths for ASCR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.composition import lesion_mask, soft_alpha
from dmgr_medical.signal_calibration import (
    carrier_residual_features,
    carrier_residual_morphology,
    solve_real_reference_strength,
)


def _read(path: object) -> np.ndarray:
    with Image.open(Path(str(path))) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_real_reference(
    manifest: Path,
    *,
    inpaint_radius: int,
    alpha_dilate: int,
    alpha_blur_sigma: float,
) -> pd.DataFrame:
    frame = pd.read_csv(manifest)
    required = {"patch_id", "kind", "split", "image_path", "mask_path"}
    if missing := required - set(frame.columns):
        raise ValueError(f"real manifest missing columns: {sorted(missing)}")
    selected = frame[frame["kind"].eq("local") & frame["split"].eq("train")]
    if selected.empty:
        raise ValueError("real manifest has no local/train records")
    rows: list[dict[str, object]] = []
    for row in selected.itertuples():
        image = _read(row.image_path)
        annotation = _read(row.mask_path) > 0
        derived_lesion = lesion_mask(image)
        constrained_lesion = derived_lesion & annotation
        lesion = constrained_lesion if constrained_lesion.any() else derived_lesion
        support = soft_alpha(
            lesion, dilate=alpha_dilate, blur_sigma=alpha_blur_sigma
        ) > 0.01
        carrier = cv2.inpaint(
            image,
            (support.astype(np.uint8) * 255),
            float(inpaint_radius),
            cv2.INPAINT_TELEA,
        )
        core_signal, support_mae = carrier_residual_features(
            image, carrier, lesion, support
        )
        morphology = carrier_residual_morphology(
            image, carrier, lesion, support
        )
        rows.append(
            {
                "patch_id": str(row.patch_id),
                "core_signal": core_signal,
                "support_mae": support_mae,
                **morphology,
                "support_pixels": int(support.sum()),
                "annotation_constrained": int(constrained_lesion.any()),
                "subtlety": getattr(row, "subtlety", None),
            }
        )
    return pd.DataFrame(rows)


def build_adaptive_manifest(args: argparse.Namespace) -> pd.DataFrame:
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
    images_dir = args.output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=False)
    result_rows: list[dict[str, object]] = []
    outside_max = 0
    for row in source.itertuples():
        image = _read(row.image_path)
        carrier = _read(row.background_path)
        lesion = _read(row.mask_path) > 0
        support = _read(row.support_mask_path) > 0
        projected, audit = solve_real_reference_strength(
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
        values = source.loc[source["sample_id"].eq(row.sample_id)].iloc[0].to_dict()
        values.update(
            {
                "image_path": str(destination.resolve()),
                "image_sha256": _sha256(destination),
                "ascr_carrier_residual_strength": audit["strength"],
                "ascr_carrier_projection": "real_reference_conditional_q25_v1",
                **{f"adaptive_{key}": value for key, value in audit.items()},
            }
        )
        result_rows.append(values)
    result = pd.DataFrame(result_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "manifest.csv", index=False)
    reference.to_csv(args.output_dir / "cbis_train_real_reference.csv", index=False)
    strength = result["ascr_carrier_residual_strength"].astype(float)
    audit_payload = {
        "source_manifest": str(args.source_manifest.resolve()),
        "source_manifest_sha256": _sha256(args.source_manifest),
        "real_manifest": str(args.real_manifest.resolve()),
        "real_manifest_sha256": _sha256(args.real_manifest),
        "selection_scope": "CBIS train reference only",
        "count": len(result),
        "reference_count": len(reference),
        "neighbors": args.neighbors,
        "reference_quantile": args.reference_quantile,
        "inpaint_radius": args.inpaint_radius,
        "alpha_dilate": args.alpha_dilate,
        "alpha_blur_sigma": args.alpha_blur_sigma,
        "strength_bounds": [args.min_strength, args.max_strength],
        "grid_step": args.grid_step,
        "strength_min": float(strength.min()),
        "strength_mean": float(strength.mean()),
        "strength_median": float(strength.median()),
        "strength_max": float(strength.max()),
        "minimum_saturation_count": int(
            np.isclose(strength, args.min_strength).sum()
        ),
        "maximum_saturation_count": int(
            np.isclose(strength, args.max_strength).sum()
        ),
        "outside_support_max_abs_uint8": outside_max,
    }
    (args.output_dir / "audit.json").write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True) + "\n"
    )
    return result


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_adaptive_manifest(args)
    columns = [
        "ascr_carrier_residual_strength",
        "adaptive_projected_core_signal",
        "adaptive_projected_support_mae",
        "adaptive_reference_target_mae",
        "adaptive_relative_target_error",
    ]
    print(result[columns].describe().to_string())
    print(f"Wrote {len(result)} adaptive ASCR samples to {args.output_dir}")


if __name__ == "__main__":
    main()
