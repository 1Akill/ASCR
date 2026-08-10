#!/usr/bin/env python3
"""Apply the fixed ASCR transition-state operator to an existing manifest."""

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

from dmgr_medical.composition import file_sha256, save_gray
from dmgr_medical.residual_transport import apply_margin_repaired_residual_envelope


def _read(path: object) -> np.ndarray:
    with Image.open(Path(str(path))) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def build(source_manifest: Path, output_dir: Path) -> dict[str, object]:
    frame = pd.read_csv(source_manifest)
    required = {
        "sample_id", "image_path", "background_path", "mask_path", "support_mask_path"
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"source manifest missing columns: {sorted(missing)}")
    if frame.empty or frame["sample_id"].duplicated().any():
        raise ValueError("source manifest must contain unique non-empty samples")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_dir}")
    image_dir = output_dir / "images"
    support_dir = output_dir / "support_masks"
    envelope_dir = output_dir / "residual_transition_envelopes"
    for directory in (image_dir, support_dir, envelope_dir):
        directory.mkdir(parents=True, exist_ok=False)

    rows: list[dict[str, object]] = []
    total_added = 0
    core_max_abs = 0
    outside_max_abs = 0
    for _, row in frame.iterrows():
        sample_id = str(row["sample_id"])
        image = _read(row["image_path"])
        carrier = _read(row["background_path"])
        lesion = _read(row["mask_path"])
        support = _read(row["support_mask_path"])
        projected, envelope, repaired_support = apply_margin_repaired_residual_envelope(
            image, carrier, lesion, support, required_margin=3.0
        )
        original_support = support > 0
        lesion_pixels = lesion > 0
        outside = ~repaired_support
        added = int(np.count_nonzero(repaired_support & ~original_support))
        total_added += added
        core_max_abs = max(
            core_max_abs,
            int(
                np.abs(
                    projected[lesion_pixels].astype(np.int16)
                    - image[lesion_pixels].astype(np.int16)
                ).max(initial=0)
            ),
        )
        outside_max_abs = max(
            outside_max_abs,
            int(
                np.abs(
                    projected[outside].astype(np.int16)
                    - carrier[outside].astype(np.int16)
                ).max(initial=0)
            ),
        )
        image_path = image_dir / f"{sample_id}.png"
        support_path = support_dir / f"{sample_id}.png"
        envelope_path = envelope_dir / f"{sample_id}.png"
        save_gray(image_path, projected)
        save_gray(support_path, repaired_support.astype(np.uint8) * 255)
        save_gray(envelope_path, np.rint(envelope * 255.0).astype(np.uint8))
        values = row.to_dict()
        values.update(
            {
                "image_path": str(image_path.resolve()),
                "support_mask_path": str(support_path.resolve()),
                "residual_transition_envelope_path": str(envelope_path.resolve()),
                "image_sha256": file_sha256(image_path),
                "support_mask_sha256": file_sha256(support_path),
                "residual_transition_envelope_sha256": file_sha256(envelope_path),
                "ascr_residual_transition_mode": "margin_repaired_smootherstep_v1",
                "ascr_residual_transition_margin": 3.0,
                "ascr_residual_transition_added_pixels": added,
                "transition_source_manifest": str(source_manifest.resolve()),
            }
        )
        rows.append(values)

    manifest = output_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    audit: dict[str, object] = {
        "source_manifest": str(source_manifest.resolve()),
        "source_manifest_sha256": file_sha256(source_manifest),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": file_sha256(manifest),
        "count": len(rows),
        "mode": "margin_repaired_smootherstep_v1",
        "margin_pixels": 3.0,
        "total_added_support_pixels": total_added,
        "lesion_core_max_abs_uint8": core_max_abs,
        "outside_repaired_support_max_abs_uint8": outside_max_abs,
        "selection_scope": "none; deterministic terminal operator",
        "external_data_used": False,
    }
    (output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(build(args.source_manifest, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
