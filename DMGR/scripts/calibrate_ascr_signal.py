#!/usr/bin/env python
"""Map ASCR sparse lesion strength to the CBIS local-training distribution."""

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

from dmgr_medical.signal_calibration import (
    calibrate_signal,
    empirical_targets,
    positive_high_frequency_score,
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


def _reference_scores(path: Path) -> np.ndarray:
    frame = pd.read_csv(path)
    required = {"kind", "split", "image_path", "mask_path"}
    if missing := required - set(frame.columns):
        raise ValueError(f"real manifest missing columns: {sorted(missing)}")
    frame = frame[frame["kind"].eq("local") & frame["split"].eq("train")]
    if frame.empty:
        raise ValueError("real manifest has no local/train rows")
    return np.asarray(
        [positive_high_frequency_score(_read(row.image_path), _read(row.mask_path)) for _, row in frame.iterrows()]
    )


def calibrate_manifest(real_manifest: Path, ascr_manifest: Path, output_dir: Path) -> pd.DataFrame:
    reference = _reference_scores(real_manifest)
    frame = pd.read_csv(ascr_manifest)
    required = {"sample_id", "image_path", "mask_path", "alpha_mask_path", "top", "left", "patch_size"}
    if missing := required - set(frame.columns):
        raise ValueError(f"ASCR manifest missing columns: {sorted(missing)}")
    original_scores = []
    for _, row in frame.iterrows():
        image = _read(row.image_path)
        mask = _read(row.mask_path)
        top, left, size = int(row.top), int(row.left), int(row.patch_size)
        original_scores.append(
            positive_high_frequency_score(
                image[top : top + size, left : left + size],
                mask[top : top + size, left : left + size],
            )
        )
    original_scores = np.asarray(original_scores)
    targets = empirical_targets(original_scores, reference)
    order = np.argsort(np.argsort(original_scores, kind="stable"), kind="stable")
    quantiles = (order + 0.5) / len(frame)
    strata = np.where(quantiles < 1 / 3, "low", np.where(quantiles < 2 / 3, "mid", "high"))
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for position, (_, row) in enumerate(frame.iterrows()):
        image = _read(row.image_path)
        mask = _read(row.mask_path)
        alpha = _read(row.alpha_mask_path)
        top, left, size = int(row.top), int(row.left), int(row.patch_size)
        crop = image[top : top + size, left : left + size]
        alpha_crop = alpha[top : top + size, left : left + size]
        calibrated_crop, gain = calibrate_signal(
            crop,
            alpha_crop,
            float(original_scores[position]),
            float(targets[position]),
        )
        calibrated = image.copy()
        calibrated[top : top + size, left : left + size] = calibrated_crop
        destination = images_dir / f"{row.sample_id}.png"
        Image.fromarray(calibrated).save(destination)
        calibrated_score = positive_high_frequency_score(
            calibrated_crop,
            mask[top : top + size, left : left + size],
        )
        values = row.to_dict()
        values.update(
            {
                "image_path": str(destination.resolve()),
                "image_sha256": _sha256(destination),
                "original_signal_score": float(original_scores[position]),
                "target_signal_score": float(targets[position]),
                "calibrated_signal_score": calibrated_score,
                "signal_stratum": str(strata[position]),
                "signal_gain": gain,
            }
        )
        rows.append(values)
    result = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "calibrated_manifest.csv", index=False)
    pd.DataFrame(
        {
            "distribution": ["cbis_train", "ascr_original", "ascr_calibrated"],
            "count": [len(reference), len(result), len(result)],
            "mean": [reference.mean(), result.original_signal_score.mean(), result.calibrated_signal_score.mean()],
            "std": [
                reference.std(ddof=1 if len(reference) > 1 else 0),
                result.original_signal_score.std(ddof=1 if len(result) > 1 else 0),
                result.calibrated_signal_score.std(ddof=1 if len(result) > 1 else 0),
            ],
            "p25": [np.quantile(reference, 0.25), result.original_signal_score.quantile(0.25), result.calibrated_signal_score.quantile(0.25)],
            "p50": [np.quantile(reference, 0.50), result.original_signal_score.quantile(0.50), result.calibrated_signal_score.quantile(0.50)],
            "p75": [np.quantile(reference, 0.75), result.original_signal_score.quantile(0.75), result.calibrated_signal_score.quantile(0.75)],
        }
    ).to_csv(output_dir / "signal_distribution_summary.csv", index=False)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "real_manifest": str(real_manifest),
                "ascr_manifest": str(ascr_manifest),
                "reference_rows": len(reference),
                "ascr_rows": len(result),
                "sigma": 1.2,
                "gain_bounds": [0.10, 2.00],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--ascr-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = calibrate_manifest(args.real_manifest, args.ascr_manifest, args.output_dir)
    print(result[["original_signal_score", "target_signal_score", "calibrated_signal_score", "signal_gain"]].describe().to_string())


if __name__ == "__main__":
    main()
