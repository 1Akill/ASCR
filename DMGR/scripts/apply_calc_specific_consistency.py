#!/usr/bin/env python
"""Materialize calc-specific consistency variants from an A0 manifest."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from scripts.compose_synthetic_dataset import (
    _lesion_mask,
    _match_local_intensity,
    _read_gray,
    _save_gray,
    _sha256,
)
from scripts.sample_global_local_rectified import _calc_specific_cleanup_patch


_AUXILIARY_PATH_COLUMNS = [
    ("mask_path", "masks"),
    ("support_mask_path", "support_masks"),
    ("alpha_mask_path", "alpha_masks"),
    ("ring_mask_path", "ring_masks"),
    ("posterior_ring_mask_path", "posterior_ring_masks"),
    ("injection_ring_mask_path", "injection_ring_masks"),
    ("anatomy_rho_map_path", "anatomy_rho_maps"),
]


def _copy_auxiliary(row: pd.Series, output_dir: Path, filename: str) -> dict[str, str]:
    paths: dict[str, str] = {}
    for column, directory_name in _AUXILIARY_PATH_COLUMNS:
        value = str(row.get(column, "") or "")
        if not value:
            paths[column] = ""
            continue
        source = Path(value)
        destination_dir = output_dir / directory_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / filename
        shutil.copy2(source, destination)
        paths[column] = str(destination.resolve())
    return paths


def _write_grid(paths: list[Path], destination: Path) -> None:
    from PIL import Image
    import math

    if not paths:
        return
    with Image.open(paths[0]) as first:
        width, height = first.size
    side = math.ceil(math.sqrt(len(paths)))
    grid = Image.new("L", (side * width, side * height))
    for index, path in enumerate(paths):
        with Image.open(path).convert("L") as image:
            grid.paste(image, ((index % side) * width, (index // side) * height))
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid.save(destination)


def materialize(args: argparse.Namespace) -> dict[str, Any]:
    source_manifest = Path(args.source_manifest)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    if output_dir.exists():
        for path in sorted(output_dir.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(source_manifest)
    manifest_rows: list[dict[str, Any]] = []
    image_paths: list[Path] = []
    for _, row in frame.iterrows():
        filename = f"{row['sample_id']}.png"
        image = _read_gray(Path(str(row["image_path"])))
        background = _read_gray(Path(str(row["background_path"])))
        local = _read_gray(Path(str(row["local_path"])))
        top = int(row["top"])
        left = int(row["left"])
        size = int(row["patch_size"])
        lesion = _lesion_mask(local)
        region = background[top : top + size, left : left + size]
        reference = _match_local_intensity(local, region, lesion).clip(0, 255).astype(np.uint8)
        mask_path = Path(str(row["mask_path"]))
        support_path = Path(str(row["support_mask_path"]))
        lesion_mask = _read_gray(mask_path) > 0
        support_mask = _read_gray(support_path) > 0
        lesion_crop = lesion_mask[top : top + size, left : left + size]
        support_crop = support_mask[top : top + size, left : left + size]
        patch = image[top : top + size, left : left + size]
        restored_patch, calc_metrics = _calc_specific_cleanup_patch(
            patch,
            reference,
            region,
            lesion_crop,
            support_crop,
            mode=args.calc_specific_mode,
            topk_fraction=args.calc_topk_fraction,
            topk_min_pixels=args.calc_topk_min_pixels,
            topk_max_pixels=args.calc_topk_max_pixels,
            sigma=args.calc_response_sigma,
            max_delta=args.calc_restore_max_delta,
            ring_width=args.calc_ring_width,
            ring_cleanup_weight=args.calc_ring_cleanup_weight,
        )
        restored = image.copy()
        restored[top : top + size, left : left + size] = restored_patch
        image_path = images_dir / filename
        _save_gray(image_path, restored)
        copied = _copy_auxiliary(row, output_dir, filename)
        manifest_row = row.to_dict()
        manifest_row.update(copied)
        manifest_row.update(
            {
                "mode": f"calc_specific_{args.calc_specific_mode}",
                "image_path": str(image_path.resolve()),
                "image_sha256": _sha256(image_path),
                "calc_specific_mode": args.calc_specific_mode,
                "calc_topk_fraction": args.calc_topk_fraction,
                "calc_topk_min_pixels": args.calc_topk_min_pixels,
                "calc_topk_max_pixels": args.calc_topk_max_pixels,
                "calc_response_sigma": args.calc_response_sigma,
                "calc_restore_max_delta": args.calc_restore_max_delta,
                "calc_ring_width": args.calc_ring_width,
                "calc_ring_cleanup_weight": args.calc_ring_cleanup_weight,
                **calc_metrics,
            }
        )
        manifest_rows.append(manifest_row)
        image_paths.append(image_path)

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    _write_grid(image_paths, output_dir / "grid.png")
    source_metadata_path = source_manifest.parent / "metadata.json"
    source_metadata = (
        json.loads(source_metadata_path.read_text(encoding="utf-8"))
        if source_metadata_path.is_file()
        else {}
    )
    metadata = {
        **source_metadata,
        "mode": f"calc_specific_{args.calc_specific_mode}",
        "source_manifest": str(source_manifest.resolve()),
        "manifest": str(manifest_path.resolve()),
        "count": len(manifest_rows),
        "calc_specific_mode": args.calc_specific_mode,
        "calc_topk_fraction": args.calc_topk_fraction,
        "calc_topk_min_pixels": args.calc_topk_min_pixels,
        "calc_topk_max_pixels": args.calc_topk_max_pixels,
        "calc_response_sigma": args.calc_response_sigma,
        "calc_restore_max_delta": args.calc_restore_max_delta,
        "calc_ring_width": args.calc_ring_width,
        "calc_ring_cleanup_weight": args.calc_ring_cleanup_weight,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--calc-specific-mode",
        choices=("freq_weight", "topk_calc", "topk_hf_contrast"),
        required=True,
    )
    parser.add_argument("--calc-topk-fraction", type=float, default=0.05)
    parser.add_argument("--calc-topk-min-pixels", type=int, default=8)
    parser.add_argument("--calc-topk-max-pixels", type=int, default=64)
    parser.add_argument("--calc-response-sigma", type=float, default=1.2)
    parser.add_argument("--calc-restore-max-delta", type=float, default=0.08)
    parser.add_argument("--calc-ring-width", type=int, default=5)
    parser.add_argument("--calc-ring-cleanup-weight", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    metadata = materialize(parse_args())
    print(f"Saved {metadata['count']} calc-specific samples to {metadata['manifest']}")


if __name__ == "__main__":
    main()
