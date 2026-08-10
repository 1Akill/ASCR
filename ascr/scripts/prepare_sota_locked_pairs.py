#!/usr/bin/env python
"""Prepare the locked 66 ASCR pairs as GCDM and LeFusion inference inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.composition import lesion_mask
from scripts.prepare_sota_cbis_data import (
    GCDM_FEATURES,
    _lefusion_volume,
    _radiomics,
    _radiomics_extractor,
)


def _read(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _normalize_feature_row(
    row: dict[str, float], stats: dict[str, dict[str, float]]
) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for name in GCDM_FEATURES:
        value = float(row.get(name, stats[name]["median"]))
        if not np.isfinite(value):
            value = float(stats[name]["median"])
        minimum, maximum = float(stats[name]["min"]), float(stats[name]["max"])
        normalized[name] = (
            float(np.clip((value - minimum) / (maximum - minimum), 0.0, 1.0))
            if maximum > minimum
            else 0.0
        )
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--gcdm-root", type=Path, required=True)
    parser.add_argument("--lefusion-root", type=Path, required=True)
    parser.add_argument("--lefusion-clusters", type=Path, required=True)
    parser.add_argument("--gcdm-train-stats", type=Path, required=True)
    parser.add_argument("--count", type=int, default=66)
    args = parser.parse_args()

    pairs = pd.read_csv(args.pair_manifest).copy()
    if len(pairs) != args.count:
        raise ValueError(
            f"locked pair manifest must contain exactly {args.count} rows; got {len(pairs)}"
        )
    if pairs["sample_id"].astype(str).duplicated().any():
        raise ValueError("locked pair manifest contains duplicate sample_id values")
    stats = json.loads(args.gcdm_train_stats.read_text(encoding="utf-8"))
    cluster_payload = json.loads(args.lefusion_clusters.read_text(encoding="utf-8"))
    cluster_centers = np.asarray(cluster_payload[0]["centers"], dtype=np.float64)
    if cluster_centers.ndim != 2 or cluster_centers.shape[1] != 16:
        raise ValueError(f"expected LeFusion cluster centers shaped (K, 16); got {cluster_centers.shape}")
    extractor = _radiomics_extractor()
    gcdm_images = args.gcdm_root / "images" / "test"
    gcdm_masks = args.gcdm_root / "masks" / "test"
    lef_images = args.lefusion_root / "Normal" / "Image"
    lef_masks = args.lefusion_root / "Normal" / "Mask"
    for path in (gcdm_images, gcdm_masks, lef_images, lef_masks):
        path.mkdir(parents=True, exist_ok=True)

    feature_rows: list[dict[str, object]] = []
    mapping_rows: list[dict[str, object]] = []
    for row in pairs.to_dict("records"):
        sample_id = str(row["sample_id"])
        filename = f"{sample_id}.png"
        background_path = Path(str(row["background_path"]))
        background = _read(background_path)
        intended = _read(row["mask_path"]) > 0
        tissue = background > 5
        gcdm_label = tissue.astype(np.uint8)
        gcdm_label[intended] = 2
        image_link = gcdm_images / filename
        if not image_link.exists():
            os.symlink(background_path.resolve(), image_link)
        Image.fromarray(gcdm_label).save(gcdm_masks / filename)

        local = _read(row["local_path"])
        local_mask = lesion_mask(local)
        raw_features = _radiomics(extractor, local, local_mask)
        feature_rows.append(
            {"ID": filename, **_normalize_feature_row(raw_features, stats)}
        )
        lesion_values = local[local_mask].astype(np.float32) / 127.5 - 1.0
        histogram, _ = np.histogram(lesion_values, bins=16, range=(-1.0, 1.0))
        histogram = histogram.astype(np.float64) / max(int(histogram.sum()), 1)
        lefusion_type = int(np.argmin(np.linalg.norm(cluster_centers - histogram, axis=1)))

        top, left, size = int(row["top"]), int(row["left"]), int(row["patch_size"])
        background_crop = background[top : top + size, left : left + size]
        mask_crop = intended[top : top + size, left : left + size]
        resized_image = cv2.resize(background_crop, (64, 64), interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(
            mask_crop.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST
        )
        if not resized_mask.any():
            y, x = np.argwhere(mask_crop).mean(axis=0)
            resized_mask[
                min(int(round(y * 64 / size)), 63),
                min(int(round(x * 64 / size)), 63),
            ] = 1
        pseudo_hu = resized_image.astype(np.float32) / 255.0 * 1400.0 - 1000.0
        image_volume = _lefusion_volume(pseudo_hu, 32)
        mask_volume = _lefusion_volume(resized_mask, 32).astype(np.uint8)
        volume_name = f"Vol_{sample_id}.nii.gz"
        mask_name = f"Mask_{sample_id}.nii.gz"
        sitk.WriteImage(sitk.GetImageFromArray(image_volume), str(lef_images / volume_name))
        sitk.WriteImage(sitk.GetImageFromArray(mask_volume), str(lef_masks / mask_name))
        mapping_rows.append(
            {
                **row,
                "gcdm_input_name": filename,
                "lefusion_input_name": volume_name,
                "lefusion_type": lefusion_type,
            }
        )

    files = args.gcdm_root / "files"
    files.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feature_rows, columns=("ID", *GCDM_FEATURES)).to_csv(
        files / "testset_normalized.csv", index=False
    )
    (args.lefusion_root / "Normal" / "test.txt").write_text("", encoding="utf-8")
    mapping = args.gcdm_root.parent / "locked_pair_mapping.csv"
    mapping_frame = pd.DataFrame(mapping_rows)
    mapping_frame.to_csv(mapping, index=False)
    mapping_frame[["lefusion_input_name", "lefusion_type"]].to_csv(
        args.lefusion_root / "Normal" / "type_mapping.csv", index=False
    )
    print(f"prepared {len(mapping_rows)} locked pairs: {mapping}")


if __name__ == "__main__":
    main()
