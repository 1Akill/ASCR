#!/usr/bin/env python
"""Build evaluation-only INbreast lesion and normal 256x256 patches."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.data.inbreast import (
    cluster_calcifications,
    eligible_clusters,
    extract_centered_patch,
    normalize_mammogram,
    parse_inbreast_plist,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_gray(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)


def _load_dicom(path: Path, *, lower_percentile: float, upper_percentile: float) -> tuple[np.ndarray, dict[str, object]]:
    dataset = pydicom.dcmread(path)
    pixels = dataset.pixel_array.astype(np.float32)
    pixels = pixels * float(getattr(dataset, "RescaleSlope", 1.0)) + float(getattr(dataset, "RescaleIntercept", 0.0))
    photometric = str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2"))
    image = normalize_mammogram(
        pixels,
        photometric=photometric,
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
    )
    spacing = getattr(dataset, "PixelSpacing", getattr(dataset, "ImagerPixelSpacing", None))
    return image, {
        "rows": int(image.shape[0]),
        "columns": int(image.shape[1]),
        "photometric": photometric,
        "pixel_spacing": "" if spacing is None else "\\".join(str(float(value)) for value in spacing),
        "bits_stored": int(getattr(dataset, "BitsStored", 0)),
    }


def _roi_mask(shape: tuple[int, int], rois: list[np.ndarray], indices: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for index in indices:
        points = np.rint(rois[int(index)]).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, shape[1] - 1)
        points[:, 1] = np.clip(points[:, 1], 0, shape[0] - 1)
        if len(points) >= 3:
            cv2.fillPoly(mask, [points.reshape(-1, 1, 2)], 255)
        elif len(points) == 2:
            cv2.line(mask, tuple(points[0]), tuple(points[1]), 255, 2)
        else:
            cv2.circle(mask, tuple(points[0]), 2, 255, -1)
    return mask


def _normal_patch(image: np.ndarray, *, size: int) -> tuple[np.ndarray, int, int, float]:
    if image.shape[0] < size or image.shape[1] < size:
        patch, _, top, left = extract_centered_patch(
            image,
            np.zeros_like(image),
            center_y=image.shape[0] / 2,
            center_x=image.shape[1] / 2,
            size=size,
        )
        return patch, top, left, float((patch > 5).mean())
    best: tuple[float, int, int] | None = None
    for top in range(0, image.shape[0] - size + 1, max(1, size // 2)):
        for left in range(0, image.shape[1] - size + 1, max(1, size // 2)):
            fraction = float((image[top : top + size, left : left + size] > 5).mean())
            candidate = (fraction, -top, -left)
            if best is None or candidate > best:
                best = candidate
    assert best is not None
    fraction, neg_top, neg_left = best
    top, left = -neg_top, -neg_left
    return image[top : top + size, left : left + size].copy(), top, left, fraction


def build_external_patches(args: argparse.Namespace) -> dict[str, object]:
    release = args.release_dir
    dicom_dir = release / "AllDICOMs"
    xml_dir = release / "AllXML"
    table = pd.read_csv(release / "INbreast.csv", sep=";", dtype=str).fillna("")
    table["file_id"] = table["File Name"].astype(str).str.strip()
    metadata_by_id = {row["file_id"]: row for _, row in table.iterrows()}
    dicoms = {path.name.split("_", 1)[0]: path for path in sorted(dicom_dir.glob("*.dcm"))}
    if len(dicoms) != 410:
        raise ValueError(f"Expected 410 INbreast DICOMs, found {len(dicoms)}")
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory exists: {args.output_dir}")
        shutil.rmtree(args.output_dir)

    positive_rows: list[dict[str, object]] = []
    normal_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    for file_id, dicom_path in dicoms.items():
        row = metadata_by_id.get(file_id, {})
        patient_hash = dicom_path.name.split("_")[1]
        try:
            image, dicom_meta = _load_dicom(
                dicom_path,
                lower_percentile=args.lower_percentile,
                upper_percentile=args.upper_percentile,
            )
            xml_path = xml_dir / f"{file_id}.xml"
            rois = parse_inbreast_plist(xml_path) if xml_path.is_file() else []
            centers = np.asarray([points.mean(axis=0) for points in rois], dtype=np.float64)
            all_clusters = cluster_calcifications(centers, max_distance=args.cluster_distance) if len(centers) else []
            clusters = eligible_clusters(all_clusters, min_rois=args.min_cluster_rois)

            for cluster_index, indices in enumerate(clusters):
                full_mask = _roi_mask(image.shape, rois, indices)
                ys, xs = np.where(full_mask > 0)
                if not len(xs):
                    continue
                center_x, center_y = float(xs.mean()), float(ys.mean())
                image_patch, mask_patch, top, left = extract_centered_patch(
                    image,
                    full_mask,
                    center_y=center_y,
                    center_x=center_x,
                    size=args.patch_size,
                )
                sample_id = f"inbreast_{file_id}_calc_{cluster_index:03d}"
                image_path = args.output_dir / "positive" / "images" / f"{sample_id}.png"
                mask_path = args.output_dir / "positive" / "masks" / f"{sample_id}.png"
                _save_gray(image_path, image_patch)
                _save_gray(mask_path, mask_patch)
                positive_rows.append(
                    {
                        "sample_id": sample_id,
                        "patient_id": patient_hash,
                        "case_id": file_id,
                        "image_path": str(image_path.resolve()),
                        "mask_path": str(mask_path.resolve()),
                        "pathology": "UNKNOWN",
                        "assessment": str(row.get("Bi-Rads", "")),
                        "breast_density": str(row.get("ACR", "")),
                        "laterality": str(row.get("Laterality", "")),
                        "view": str(row.get("View", "")),
                        "cluster_index": cluster_index,
                        "calcification_roi_count": int(len(indices)),
                        "foreground_pixels": int((mask_patch > 0).sum()),
                        "top": top,
                        "left": left,
                        "source_dicom_path": str(dicom_path.resolve()),
                        "source_xml_path": str(xml_path.resolve()),
                        **dicom_meta,
                        "image_sha256": _sha256(image_path),
                        "mask_sha256": _sha256(mask_path),
                    }
                )

            if not rois:
                patch, top, left, tissue_fraction = _normal_patch(image, size=args.patch_size)
                sample_id = f"inbreast_{file_id}_normal"
                image_path = args.output_dir / "normal" / "images" / f"{sample_id}.png"
                mask_path = args.output_dir / "normal" / "masks" / f"{sample_id}.png"
                _save_gray(image_path, patch)
                _save_gray(mask_path, np.zeros_like(patch, dtype=np.uint8))
                normal_rows.append(
                    {
                        "sample_id": sample_id,
                        "patient_id": patient_hash,
                        "case_id": file_id,
                        "image_path": str(image_path.resolve()),
                        "mask_path": str(mask_path.resolve()),
                        "top": top,
                        "left": left,
                        "tissue_fraction": tissue_fraction,
                        "assessment": str(row.get("Bi-Rads", "")),
                        "breast_density": str(row.get("ACR", "")),
                        "laterality": str(row.get("Laterality", "")),
                        "view": str(row.get("View", "")),
                        "source_dicom_path": str(dicom_path.resolve()),
                        **dicom_meta,
                        "image_sha256": _sha256(image_path),
                    }
                )
            audit_rows.append(
                {
                    "file_id": file_id,
                    "status": "ok",
                    "calcification_rois": len(rois),
                    "raw_clusters": len(all_clusters),
                    "eligible_clusters": len(clusters),
                }
            )
        except Exception as error:  # preserve an explicit audit instead of silently dropping files
            audit_rows.append({"file_id": file_id, "status": "error", "error": f"{type(error).__name__}: {error}"})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(positive_rows).to_csv(args.output_dir / "positive_manifest.csv", index=False)
    pd.DataFrame(normal_rows).to_csv(args.output_dir / "normal_manifest.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(args.output_dir / "audit.csv", index=False)
    errors = sum(row["status"] == "error" for row in audit_rows)
    result = {
        "dicom_count": len(dicoms),
        "positive_patches": len(positive_rows),
        "positive_patients": len({row["patient_id"] for row in positive_rows}),
        "normal_patches": len(normal_rows),
        "normal_patients": len({row["patient_id"] for row in normal_rows}),
        "errors": errors,
        "patch_size": args.patch_size,
        "cluster_distance": args.cluster_distance,
        "min_cluster_rois": args.min_cluster_rois,
        "lower_percentile": args.lower_percentile,
        "upper_percentile": args.upper_percentile,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--cluster-distance", type=float, default=140.0)
    parser.add_argument("--min-cluster-rois", type=int, default=3)
    parser.add_argument("--lower-percentile", type=float, default=0.5)
    parser.add_argument("--upper-percentile", type=float, default=99.5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    result = build_external_patches(parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
