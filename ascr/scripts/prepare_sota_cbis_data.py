#!/usr/bin/env python
"""Prepare leak-safe CBIS patch data for GCDM and LeFusion adaptations."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image
from radiomics import featureextractor
from sklearn.cluster import KMeans

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.composition import lesion_mask
from dmgr_medical.evaluation.final_metrics import calcification_candidate_mask


GCDM_FEATURES = (
    "Shape_Elongation", "Shape_MajorAxisLength", "Shape_MaximumDiameter",
    "Shape_MeshSurface", "Shape_MinorAxisLength", "Shape_Perimeter",
    "Shape_PerimeterSurfaceRatio", "Shape_PixelSurface", "Shape_Sphericity",
    "Hist_10Percentile", "Hist_90Percentile", "Hist_Energy", "Hist_Entropy",
    "Hist_InterquartileRange", "Hist_Kurtosis", "Hist_Maximum",
    "Hist_MeanAbsoluteDeviation", "Hist_Mean", "Hist_Median", "Hist_Minimum",
    "Hist_Range", "Hist_RobustMeanAbsoluteDeviation", "Hist_RootMeanSquared",
    "Hist_Skewness", "Hist_TotalEnergy", "Hist_Uniformity", "Hist_Variance",
    "GLCM_Autocorrelation", "GLCM_ClusterProminence", "GLCM_ClusterShade",
    "GLCM_ClusterTendency", "GLCM_Contrast", "GLCM_Correlation",
    "GLCM_DifferenceAverage", "GLCM_DifferenceEntropy", "GLCM_DifferenceVariance",
    "GLCM_Id", "GLCM_Idm", "GLCM_Idmn", "GLCM_Idn", "GLCM_Imc1", "GLCM_Imc2",
    "GLCM_InverseVariance", "GLCM_JointAverage", "GLCM_JointEnergy",
    "GLCM_JointEntropy", "GLCM_MCC", "GLCM_MaximumProbability", "GLCM_SumAverage",
    "GLCM_SumEntropy", "GLCM_SumSquares", "GLSZM_GrayLevelNonUniformity",
    "GLSZM_GrayLevelNonUniformityNormalized", "GLSZM_GrayLevelVariance",
    "GLSZM_HighGrayLevelZoneEmphasis", "GLSZM_LargeAreaEmphasis",
    "GLSZM_LargeAreaHighGrayLevelEmphasis", "GLSZM_LargeAreaLowGrayLevelEmphasis",
    "GLSZM_LowGrayLevelZoneEmphasis", "GLSZM_SizeZoneNonUniformity",
    "GLSZM_SizeZoneNonUniformityNormalized", "GLSZM_SmallAreaEmphasis",
    "GLSZM_SmallAreaHighGrayLevelEmphasis", "GLSZM_SmallAreaLowGrayLevelEmphasis",
    "GLSZM_ZoneEntropy", "GLSZM_ZonePercentage", "GLSZM_ZoneVariance",
)


def _read(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _lefusion_volume(array_2d: np.ndarray, depth: int = 32) -> np.ndarray:
    """Lay out a 2D image so TorchIO reads it as (C, depth, H, W).

    SimpleITK treats NumPy axes as (z, y, x), whereas TorchIO exposes them as
    (C, x, y, z).  Repeating on the last NumPy axis therefore produces the
    depth-first tensor expected by LeFusion without a destructive CropOrPad.
    """
    if array_2d.ndim != 2:
        raise ValueError(f"expected a 2D LeFusion slice; got {array_2d.shape}")
    return np.repeat(array_2d[..., None], depth, axis=2)


def _candidate_mask(image: np.ndarray, roi: np.ndarray) -> np.ndarray:
    candidate = calcification_candidate_mask(image, roi > 0)
    if not candidate.any():
        candidate = lesion_mask(image) & (roi > 0)
    if not candidate.any():
        raise ValueError("no calcification candidate could be extracted")
    return candidate


def _radiomics_extractor() -> featureextractor.RadiomicsFeatureExtractor:
    logging.getLogger("radiomics").setLevel(logging.CRITICAL)
    extractor = featureextractor.RadiomicsFeatureExtractor(
        binWidth=16,
        force2D=True,
        force2Ddimension=0,
        correctMask=True,
    )
    extractor.disableAllFeatures()
    grouped: dict[str, list[str]] = {
        "shape2D": [], "firstorder": [], "glcm": [], "glszm": []
    }
    family = {"Shape": "shape2D", "Hist": "firstorder", "GLCM": "glcm", "GLSZM": "glszm"}
    for name in GCDM_FEATURES:
        prefix, feature = name.split("_", 1)
        grouped[family[prefix]].append(feature)
    extractor.enableFeaturesByName(**grouped)
    return extractor


def _feature_key(name: str) -> str:
    prefix, feature = name.split("_", 1)
    family = {"Shape": "shape2D", "Hist": "firstorder", "GLCM": "glcm", "GLSZM": "glszm"}[prefix]
    return f"original_{family}_{feature}"


def _radiomics(
    extractor: featureextractor.RadiomicsFeatureExtractor,
    image: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    feature_mask = mask.astype(np.uint8)
    if int(feature_mask.sum()) < 4:
        feature_mask = cv2.dilate(feature_mask, np.ones((3, 3), np.uint8))
    result = extractor.execute(
        sitk.GetImageFromArray(image.astype(np.float32)),
        sitk.GetImageFromArray(feature_mask),
        label=1,
    )
    values: dict[str, float] = {}
    for name in GCDM_FEATURES:
        value = float(result.get(_feature_key(name), 0.0))
        values[name] = value if math.isfinite(value) else float("nan")
    return values


def prepare_split(
    *, manifest: Path, output_root: Path, split: str
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = pd.read_csv(manifest)
    image_dir = output_root / "images" / split
    mask_dir = output_root / "masks" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    extractor = _radiomics_extractor()
    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for record in frame.to_dict("records"):
        sample_id = str(record["sample_id"])
        filename = f"{sample_id}.png"
        source_image = Path(str(record["image_path"]))
        source_mask = Path(str(record["mask_path"]))
        try:
            image = _read(source_image)
            roi = _read(source_mask)
            candidate = _candidate_mask(image, roi)
            label = (image > 5).astype(np.uint8)
            label[candidate] = 2
            image_link = image_dir / filename
            if not image_link.exists():
                os.symlink(source_image.resolve(), image_link)
            Image.fromarray(label).save(mask_dir / filename)
            rows.append({"ID": filename, **_radiomics(extractor, image, candidate)})
        except Exception as exc:  # retain an auditable failure list
            failures.append({"sample_id": sample_id, "error": str(exc)})
    result = pd.DataFrame(rows, columns=("ID", *GCDM_FEATURES))
    metadata = {
        "split": split,
        "source_manifest": str(manifest.resolve()),
        "source_rows": int(len(frame)),
        "prepared_rows": int(len(result)),
        "failed_rows": int(len(failures)),
        "failures": failures,
    }
    return result, metadata


def prepare_lefusion_split(
    *, manifest: Path, output_root: Path, split: str, size: int = 64, depth: int = 32
) -> dict[str, object]:
    """Create repeated-depth NIfTI volumes for the official LeFusion 3D core."""
    frame = pd.read_csv(manifest)
    image_dir = output_root / "Pathological" / split / "Image"
    mask_dir = output_root / "Pathological" / split / "Mask"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []
    histograms: list[np.ndarray] = []
    written = 0
    for record in frame.to_dict("records"):
        sample_id = str(record["sample_id"])
        try:
            image = _read(record["image_path"])
            roi = _read(record["mask_path"])
            candidate = _candidate_mask(image, roi)
            lesion_values = image[candidate].astype(np.float32) / 127.5 - 1.0
            histogram, _ = np.histogram(lesion_values, bins=16, range=(-1.0, 1.0))
            histograms.append(histogram.astype(np.float64) / max(histogram.sum(), 1))
            resized_image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            resized_mask = cv2.resize(
                candidate.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST
            )
            if not resized_mask.any():
                y, x = np.argwhere(candidate).mean(axis=0)
                resized_mask[
                    min(int(round(y * size / image.shape[0])), size - 1),
                    min(int(round(x * size / image.shape[1])), size - 1),
                ] = 1
            # LeFusion's LIDC preprocessing expects HU in [-1000, 400].
            pseudo_hu = resized_image.astype(np.float32) / 255.0 * 1400.0 - 1000.0
            image_volume = _lefusion_volume(pseudo_hu, depth)
            mask_volume = _lefusion_volume(resized_mask, depth).astype(np.uint8)
            image_name = f"Vol_{sample_id}.nii.gz"
            mask_name = f"Mask_{sample_id}.nii.gz"
            sitk.WriteImage(sitk.GetImageFromArray(image_volume), str(image_dir / image_name))
            sitk.WriteImage(sitk.GetImageFromArray(mask_volume), str(mask_dir / mask_name))
            written += 1
        except Exception as exc:
            failures.append({"sample_id": sample_id, "error": str(exc)})
    test_list = output_root / "Pathological" / split / "test.txt"
    test_list.write_text("", encoding="utf-8")
    if split == "train" and len(histograms) >= 3:
        centers = KMeans(n_clusters=3, random_state=9101, n_init=20).fit(
            np.stack(histograms)
        ).cluster_centers_
        (output_root / "cbis_hist_clusters.json").write_text(
            json.dumps([{"n_class": 3, "centers": centers.tolist()}], indent=2) + "\n",
            encoding="utf-8",
        )
    return {
        "split": split,
        "source_manifest": str(manifest.resolve()),
        "source_rows": int(len(frame)),
        "prepared_rows": written,
        "failed_rows": len(failures),
        "size": size,
        "depth": depth,
        "failures": failures,
    }


def normalize_features(
    frames: dict[str, pd.DataFrame], output_root: Path
) -> dict[str, dict[str, float]]:
    train = frames["train"]
    stats: dict[str, dict[str, float]] = {}
    for name in GCDM_FEATURES:
        values = pd.to_numeric(train[name], errors="coerce")
        median = float(values.median()) if values.notna().any() else 0.0
        filled = values.fillna(median)
        minimum, maximum = float(filled.min()), float(filled.max())
        stats[name] = {"min": minimum, "max": maximum, "median": median}
        for split, frame in frames.items():
            current = pd.to_numeric(frame[name], errors="coerce").fillna(median)
            denominator = maximum - minimum
            frame[name] = (
                ((current - minimum) / denominator).clip(0.0, 1.0)
                if denominator > 0
                else 0.0
            )
    files = output_root / "files"
    files.mkdir(parents=True, exist_ok=True)
    for split, frame in frames.items():
        frame.to_csv(files / f"{split}set_normalized.csv", index=False)
    (files / "cbis_train_minmax.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--lefusion-root", type=Path)
    args = parser.parse_args()
    manifests = {"train": args.train_manifest, "val": args.val_manifest}
    frames: dict[str, pd.DataFrame] = {}
    metadata: dict[str, object] = {}
    for split, manifest in manifests.items():
        frames[split], metadata[split] = prepare_split(
            manifest=manifest, output_root=args.output_root, split=split
        )
    normalize_features(frames, args.output_root)
    if args.lefusion_root is not None:
        metadata["lefusion_train"] = prepare_lefusion_split(
            manifest=args.train_manifest,
            output_root=args.lefusion_root,
            split="train",
        )
    (args.output_root / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
