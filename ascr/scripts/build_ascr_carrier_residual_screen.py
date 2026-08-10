#!/usr/bin/env python3
"""Build fixed ASCR carrier-residual strength manifests for CBIS-only screening."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.signal_calibration import project_carrier_residual


def _read(path: object) -> np.ndarray:
    with Image.open(Path(str(path))) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_variant(frame: pd.DataFrame, destination: Path, strengths: np.ndarray) -> Path:
    if len(frame) != len(strengths):
        raise ValueError("one residual strength is required per manifest row")
    images = destination / "images"
    images.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    outside_max = 0
    for position, (_, row) in enumerate(frame.iterrows()):
        image = _read(row.image_path)
        carrier = _read(row.background_path)
        support = _read(row.support_mask_path)
        projected = project_carrier_residual(
            image, carrier, support, float(strengths[position])
        )
        outside = support == 0
        outside_max = max(
            outside_max,
            int(np.max(np.abs(projected[outside].astype(int) - image[outside].astype(int)))),
        )
        image_path = images / f"{row.sample_id}.png"
        Image.fromarray(projected).save(image_path)
        values = row.to_dict()
        values.update(
            {
                "image_path": str(image_path.resolve()),
                "image_sha256": _sha256(image_path),
                "ascr_carrier_residual_strength": float(strengths[position]),
                "ascr_carrier_projection": "support_locked_linear_v1",
            }
        )
        rows.append(values)
    manifest = destination / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    (destination / "projection_audit.json").write_text(
        json.dumps(
            {
                "count": len(rows),
                "outside_support_max_abs_uint8": outside_max,
                "strength_min": float(np.min(strengths)),
                "strength_max": float(np.max(strengths)),
                "strength_mean": float(np.mean(strengths)),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return manifest


def curriculum_strengths(count: int, offset: int) -> np.ndarray:
    """Return the locked five-level schedule at one predeclared cyclic offset."""
    if count <= 0:
        raise ValueError("curriculum count must be positive")
    levels = np.asarray([0.05, 0.10, 0.25, 0.50, 1.00], dtype=float)
    base = levels[np.arange(count) % len(levels)]
    # Roll the finite locked vector rather than changing its phase.  This keeps
    # the exact strength multiset unchanged when count is not divisible by five.
    return np.roll(base, -(int(offset) % count))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--strength",
        type=float,
        action="append",
        default=[],
        help="Constant residual strength; repeat to build several candidates.",
    )
    parser.add_argument(
        "--include-log-curriculum",
        action="store_true",
        help="Also assign [0.05, 0.1, 0.25, 0.5, 1.0] cyclically by locked pair.",
    )
    parser.add_argument(
        "--curriculum-offset",
        type=int,
        action="append",
        default=[],
        help=(
            "Build a fixed five-level curriculum at this cyclic offset; repeat "
            "for sensitivity analysis."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.strength and not args.include_log_curriculum and not args.curriculum_offset:
        raise ValueError("request at least one constant strength or curriculum")
    frame = pd.read_csv(args.source_manifest)
    required = {
        "sample_id", "image_path", "background_path", "support_mask_path",
        "top", "left", "patch_size",
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"source manifest missing columns: {sorted(missing)}")
    if frame["sample_id"].duplicated().any():
        raise ValueError("source manifest sample IDs must be unique")
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, str] = {}
    for strength in args.strength:
        name = f"strength_{int(round(strength * 100)):03d}"
        manifest = build_variant(
            frame, args.output_root / name, np.full(len(frame), strength, dtype=float)
        )
        manifests[name] = str(manifest.resolve())
    if args.include_log_curriculum:
        strengths = curriculum_strengths(len(frame), 0)
        manifest = build_variant(frame, args.output_root / "log_curriculum", strengths)
        manifests["log_curriculum"] = str(manifest.resolve())
    normalized_offsets = [int(offset) % len(frame) for offset in args.curriculum_offset]
    if len(normalized_offsets) != len(set(normalized_offsets)):
        raise ValueError("curriculum offsets must be distinct modulo row count")
    for offset in normalized_offsets:
        name = f"log_curriculum_offset_{offset:02d}"
        strengths = curriculum_strengths(len(frame), offset)
        manifest = build_variant(frame, args.output_root / name, strengths)
        manifests[name] = str(manifest.resolve())
    (args.output_root / "manifests.json").write_text(
        json.dumps(
            {
                "source_manifest": str(args.source_manifest.resolve()),
                "selection_scope": "CBIS validation only",
                "manifests": manifests,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(manifests, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
