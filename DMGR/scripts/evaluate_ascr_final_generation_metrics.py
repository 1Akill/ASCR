#!/usr/bin/env python
"""Compute FRD, compatibility FID and lesion-position control for ASCR groups."""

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

from dmgr_medical.evaluation.final_metrics import (
    lesion_location_metrics,
    summarize_location_rows,
)


PAIR_COLUMNS = ("sample_id", "background_path", "local_path", "top", "left", "patch_size")


def _read(path: object) -> np.ndarray:
    with Image.open(Path(str(path))) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _parse_manifest(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError("generated manifests must use NAME=PATH")
    name, raw_path = value.split("=", 1)
    path = Path(raw_path)
    if not name or not path.is_file():
        raise ValueError(f"invalid generated manifest: {value}")
    return name, path


def _stage_real_crops(
    manifest: Path,
    destination: Path,
    *,
    count: int,
    seed: int,
) -> pd.DataFrame:
    frame = pd.read_csv(manifest)
    selected = frame[frame["kind"].eq("local") & frame["split"].eq("train")].copy()
    if len(selected) < count:
        raise ValueError(f"real Local reference contains only {len(selected)} rows")
    selected = selected.sample(n=count, replace=False, random_state=seed).sort_index()
    destination.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    for output_index, (_, row) in enumerate(selected.iterrows()):
        image = _read(row["image_path"])
        output = destination / f"real_{output_index:04d}.png"
        Image.fromarray(image).save(output)
        rows.append(
            {
                "output_path": str(output),
                "source_image_path": str(row["image_path"]),
                "source_sample_id": str(row.get("patch_id", output_index)),
                "patient_id": str(row.get("patient_id", "")),
            }
        )
    return pd.DataFrame(rows)


def _stage_generated_crops_and_location(
    manifests: dict[str, Path],
    destination: Path,
    *,
    count: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    signatures: list[tuple[str, ...]] | None = None
    crop_rows: list[dict[str, object]] = []
    location_rows: list[dict[str, object]] = []
    for group, manifest in manifests.items():
        frame = pd.read_csv(manifest).head(count)
        if len(frame) != count:
            raise ValueError(f"{group} has {len(frame)} rows, expected {count}")
        signature = [
            tuple(str(row[column]) for column in PAIR_COLUMNS)
            for _, row in frame.iterrows()
        ]
        if signatures is None:
            signatures = signature
        elif signature != signatures:
            raise ValueError(f"paired source lock failed for {group}")
        group_dir = destination / group
        group_dir.mkdir(parents=True, exist_ok=False)
        for output_index, (_, row) in enumerate(frame.iterrows()):
            image = _read(row["image_path"])
            lesion = _read(row["mask_path"]) > 0
            support = _read(row["support_mask_path"]) > 0
            top, left, size = int(row["top"]), int(row["left"]), int(row["patch_size"])
            crop = image[top : top + size, left : left + size]
            if crop.shape != (size, size):
                raise ValueError(f"invalid crop for {group}/{row['sample_id']}")
            output = group_dir / f"generated_{output_index:04d}.png"
            Image.fromarray(crop).save(output)
            crop_rows.append(
                {
                    "group": group,
                    "sample_id": str(row["sample_id"]),
                    "output_path": str(output),
                    "source_image_path": str(row["image_path"]),
                }
            )
            location_rows.append(
                {
                    "group": group,
                    "sample_id": str(row["sample_id"]),
                    **lesion_location_metrics(image, lesion, support),
                }
            )
    return pd.DataFrame(crop_rows), pd.DataFrame(location_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-local-manifest", type=Path, required=True)
    parser.add_argument("--generated-manifest", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=66)
    parser.add_argument("--reference-seed", type=int, default=20260716)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    manifests = dict(_parse_manifest(value) for value in args.generated_manifest)
    staging = args.output_dir / "staged_lesion_crops"
    real_rows = _stage_real_crops(
        args.real_local_manifest,
        staging / "real",
        count=args.count,
        seed=args.reference_seed,
    )
    crop_rows, location_rows = _stage_generated_crops_and_location(
        manifests,
        staging,
        count=args.count,
    )
    real_rows.to_csv(args.output_dir / "real_reference_lock.csv", index=False)
    crop_rows.to_csv(args.output_dir / "generated_crop_registry.csv", index=False)
    location_rows.to_csv(args.output_dir / "lesion_location_rows.csv", index=False)
    location_summary = summarize_location_rows(location_rows)
    location_summary.to_csv(args.output_dir / "lesion_location_summary.csv", index=False)

    from cleanfid import fid
    from frd_score import compute_frd

    quality_rows: list[dict[str, object]] = []
    for group in manifests:
        group_dir = staging / group
        frd_value = compute_frd(
            [str(staging / "real"), str(group_dir)],
            frd_version="v1",
            norm_ref="d1",
            num_workers=args.num_workers,
            use_paper_log=False,
            verbose=False,
        )
        fid_value = fid.compute_fid(
            str(staging / "real"),
            str(group_dir),
            mode="clean",
            device=args.device,
            num_workers=args.num_workers,
        )
        quality_rows.append(
            {
                "group": group,
                "frd_v1": float(frd_value),
                "fid_clean": float(fid_value),
                "real_count": args.count,
                "generated_count": args.count,
                "crop_size": 80,
            }
        )
        print(f"evaluated quality group={group}", flush=True)
    quality = pd.DataFrame(quality_rows)
    quality.to_csv(args.output_dir / "distribution_quality.csv", index=False)

    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "real_local_manifest": str(args.real_local_manifest),
                "generated_manifests": {
                    name: str(path) for name, path in manifests.items()
                },
                "count_per_distribution": args.count,
                "reference_seed": args.reference_seed,
                "frd": {
                    "implementation": "frd-score 1.0.1",
                    "version": "v1",
                    "norm_ref": "d1",
                    "use_paper_log": False,
                    "scope": "80x80 lesion-centred crops",
                },
                "fid": {
                    "implementation": "clean-fid 0.1.35",
                    "mode": "clean",
                    "scope": "80x80 lesion-centred crops",
                    "role": "compatibility metric",
                    "limitation": (
                        "descriptive only at n=66; covariance may be singular "
                        "and no significance claim is authorized"
                    ),
                },
                "position_control": {
                    "candidate_extraction": "locked mechanism-audit high-pass rule",
                    "metrics": [
                        "lesion_iou",
                        "component_recall",
                        "mask_spill_ratio",
                    ],
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
