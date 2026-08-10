#!/usr/bin/env python
"""Prepare patient-locked external generation pairs for Table 2 metrics."""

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

from dmgr_medical.ascr import _soft_ring
from dmgr_medical.composition import lesion_mask, soft_alpha, valid_insert_locations


DEFAULTS = {
    "inbreast": {
        "positive": Path("/root/autodl-tmp/dmgr-data/external/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv"),
        "normal": Path("/root/autodl-tmp/dmgr-data/external/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv"),
    },
    "vindr": {
        "positive": Path("/root/autodl-tmp/dmgr-data/external/vindr-mammo-v1/processed/patch256_frozen_v1/positive_manifest.csv"),
        "normal": Path("/root/autodl-tmp/dmgr-data/external/vindr-mammo-v1/processed/patch256_frozen_v1/normal_manifest.csv"),
    },
}


def read_gray(path: object) -> np.ndarray:
    with Image.open(Path(str(path))) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def centered_crop(image: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    coords = np.argwhere(mask)
    if not len(coords):
        center_y, center_x = np.asarray(image.shape) // 2
    else:
        center_y, center_x = np.rint(coords.mean(axis=0)).astype(int)
    top = int(np.clip(center_y - size // 2, 0, image.shape[0] - size))
    left = int(np.clip(center_x - size // 2, 0, image.shape[1] - size))
    crop = image[top : top + size, left : left + size]
    if crop.shape != (size, size):
        raise ValueError(f"cannot extract {size}x{size} local crop from {image.shape}")
    return crop


def select_positive(frame: pd.DataFrame, *, count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _, group in frame.groupby(frame.patient_id.astype(str), sort=True):
        rows.append(group.iloc[int(rng.integers(0, len(group)))])
    selected = pd.DataFrame(rows)
    if len(selected) < count:
        raise ValueError(f"only {len(selected)} unique positive patients; requested {count}")
    return selected.sample(n=count, random_state=seed).sort_values("patient_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DEFAULTS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=54)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--local-size", type=int, default=80)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"output directory exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    positive = pd.read_csv(DEFAULTS[args.dataset]["positive"])
    normal = pd.read_csv(DEFAULTS[args.dataset]["normal"])
    positive = select_positive(positive, count=args.count, seed=args.seed)
    normal = normal.sample(n=args.count, replace=False, random_state=args.seed).reset_index(drop=True)
    rng = np.random.default_rng(args.seed)

    local_dir = args.output_dir / "local_sources"
    mask_dir = args.output_dir / "masks"
    support_dir = args.output_dir / "support_masks"
    alpha_dir = args.output_dir / "alpha_masks"
    ring_dir = args.output_dir / "injection_ring_masks"
    for path in (local_dir, mask_dir, support_dir, alpha_dir, ring_dir):
        path.mkdir()

    pair_rows = []
    reference_rows = []
    for index, (pos, neg) in enumerate(zip(positive.to_dict("records"), normal.to_dict("records"))):
        sample_id = f"{args.dataset}_{index:05d}"
        positive_image = read_gray(pos["image_path"])
        annotation = read_gray(pos["mask_path"]) > 0
        local = centered_crop(positive_image, annotation, args.local_size)
        intended_local = lesion_mask(local)
        alpha_local = soft_alpha(intended_local, dilate=4, blur_sigma=2.0)
        support_local = alpha_local > 0.01
        ring_local = _soft_ring(intended_local, support_local, 0)

        background = read_gray(neg["image_path"])
        top, left = valid_insert_locations(
            background, args.local_size, rng,
            tissue_threshold=5, min_tissue_fraction=0.7, attempts=500,
        )
        canvases = {
            "mask": np.zeros(background.shape, dtype=np.uint8),
            "support": np.zeros(background.shape, dtype=np.uint8),
            "alpha": np.zeros(background.shape, dtype=np.uint8),
            "ring": np.zeros(background.shape, dtype=np.uint8),
        }
        canvases["mask"][top:top + args.local_size, left:left + args.local_size] = intended_local * 255
        canvases["support"][top:top + args.local_size, left:left + args.local_size] = support_local * 255
        canvases["alpha"][top:top + args.local_size, left:left + args.local_size] = np.rint(alpha_local * 255).astype(np.uint8)
        canvases["ring"][top:top + args.local_size, left:left + args.local_size] = np.rint(ring_local * 255).astype(np.uint8)

        local_path = local_dir / f"{sample_id}.png"
        paths = {
            "mask_path": mask_dir / f"{sample_id}.png",
            "support_mask_path": support_dir / f"{sample_id}.png",
            "alpha_mask_path": alpha_dir / f"{sample_id}.png",
            "injection_ring_mask_path": ring_dir / f"{sample_id}.png",
        }
        canvas_for_path = {
            "mask_path": "mask",
            "support_mask_path": "support",
            "alpha_mask_path": "alpha",
            "injection_ring_mask_path": "ring",
        }
        Image.fromarray(local).save(local_path)
        for key, path in paths.items():
            Image.fromarray(canvases[canvas_for_path[key]]).save(path)

        pair_rows.append({
            "sample_id": sample_id,
            "dataset": args.dataset,
            "background_path": str(Path(str(neg["image_path"])).resolve()),
            "local_path": str(local_path.resolve()),
            **{key: str(path.resolve()) for key, path in paths.items()},
            "top": top, "left": left, "patch_size": args.local_size,
            "positive_source_id": str(pos["sample_id"]),
            "positive_patient_id": str(pos["patient_id"]),
            "background_source_id": str(neg.get("sample_id", neg.get("patch_id", ""))),
            "background_patient_id": str(neg["patient_id"]),
            "mask_type": "pixel_annotation_source" if args.dataset == "inbreast" else "official_box_source_with_locked_highpass_local_prior",
        })
        reference_rows.append({
            "patch_id": sample_id, "sample_id": sample_id, "patient_id": str(pos["patient_id"]),
            "kind": "local", "split": "train", "image_path": str(local_path.resolve()),
        })

    pair_manifest = args.output_dir / "pair_manifest.csv"
    reference_manifest = args.output_dir / "real_local_manifest.csv"
    pd.DataFrame(pair_rows).to_csv(pair_manifest, index=False)
    pd.DataFrame(reference_rows).to_csv(reference_manifest, index=False)
    (args.output_dir / "lock.json").write_text(json.dumps({
        "dataset": args.dataset, "count": args.count, "seed": args.seed,
        "local_size": args.local_size, "pair_manifest_sha256": sha256(pair_manifest),
        "real_local_manifest_sha256": sha256(reference_manifest),
        "position_metric_target": "locked high-pass local-prior components translated to a normal external background",
        "source_annotation_role": "selects the real external lesion-centred reference crop",
    }, indent=2, sort_keys=True) + "\n")
    print(f"prepared {args.count} {args.dataset} locked pairs: {pair_manifest}")


if __name__ == "__main__":
    main()
