#!/usr/bin/env python
"""Evaluate composed Global-Local synthetic samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401
from dmgr_medical.diagnostics import extract_bright_components
from dmgr_medical.calc_metrics import calc_spot_metrics
from dmgr_medical.quality import screen_nearest_neighbors
from dmgr_medical.stratification import (
    aggregate_numeric_rows,
    clinical_metadata_from_row,
    stratified_numeric_rows,
)


_REQUIRED_COLUMNS = {
    "image_path",
    "mask_path",
    "support_mask_path",
    "background_path",
    "mode",
}
_REFERENCE_COLUMNS = {"kind", "split", "image_path"}


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError(f"Expected grayscale image: {path}")
    return array


def _manifest_paths(manifest: Path, kind: str, split: str) -> list[Path]:
    frame = pd.read_csv(manifest)
    missing = _REFERENCE_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Reference manifest missing columns: {sorted(missing)}")
    selected = frame.loc[
        (frame["kind"] == kind) & (frame["split"] == split),
        "image_path",
    ]
    if selected.empty:
        raise ValueError(f"Reference manifest has no {kind!r} rows for {split!r}")
    paths: list[Path] = []
    for value in selected:
        path = Path(str(value))
        if not path.is_absolute():
            path = manifest.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"Reference image does not exist: {path}")
        paths.append(path)
    return paths


def _ssim_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    values_a = a[mask].astype(np.float64) / 255.0
    values_b = b[mask].astype(np.float64) / 255.0
    if values_a.size < 2:
        return 1.0
    mean_a = float(np.mean(values_a))
    mean_b = float(np.mean(values_b))
    var_a = float(np.var(values_a))
    var_b = float(np.var(values_b))
    cov = float(np.mean((values_a - mean_a) * (values_b - mean_b)))
    c1 = 0.01**2
    c2 = 0.03**2
    return float(
        ((2 * mean_a * mean_b + c1) * (2 * cov + c2))
        / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2) + 1e-12)
    )


def _ring(mask: np.ndarray, width: int = 5) -> np.ndarray:
    kernel = np.ones((width * 2 + 1, width * 2 + 1), dtype=np.uint8)
    binary = mask.astype(np.uint8)
    dilated = cv2.dilate(binary, kernel) > 0
    eroded = cv2.erode(binary, kernel) > 0
    return dilated & ~eroded


def _component_area_summary(mask: np.ndarray) -> dict[str, float]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    areas = stats[1:count, cv2.CC_STAT_AREA].astype(np.float64)
    if areas.size == 0:
        return {"count": 0.0, "area_p50": 0.0, "area_p95": 0.0, "area_max": 0.0}
    return {
        "count": float(areas.size),
        "area_p50": float(np.percentile(areas, 50)),
        "area_p95": float(np.percentile(areas, 95)),
        "area_max": float(np.max(areas)),
    }


def _optional_float(row: pd.Series, name: str, default: float) -> float:
    value = row.get(name, default)
    if pd.isna(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _row_metrics(
    row: pd.Series,
    tissue_threshold: int,
    boundary_width: int,
) -> dict[str, Any]:
    image = _read_gray(Path(row["image_path"]))
    background = _read_gray(Path(row["background_path"]))
    lesion_mask = _read_gray(Path(row["mask_path"])) > 0
    support_mask = _read_gray(Path(row["support_mask_path"])) > 0
    if image.shape != background.shape or image.shape != lesion_mask.shape:
        raise ValueError(f"Shape mismatch for {row['image_path']}")

    outside = ~support_mask
    diff = np.abs(image.astype(np.float32) - background.astype(np.float32)) / 255.0
    outside_mae = float(np.mean(diff[outside])) if outside.any() else 0.0
    outside_p95 = float(np.percentile(diff[outside], 95)) if outside.any() else 0.0
    outside_ssim = _ssim_masked(image, background, outside)

    boundary = _ring(support_mask, width=boundary_width)
    lap_image = cv2.Laplacian(image.astype(np.float64) / 255.0, cv2.CV_64F)
    lap_background = cv2.Laplacian(
        background.astype(np.float64) / 255.0,
        cv2.CV_64F,
    )
    boundary_lap_shift = (
        float(np.mean(np.abs(lap_image[boundary] - lap_background[boundary])))
        if boundary.any()
        else 0.0
    )
    boundary_mae = float(np.mean(diff[boundary])) if boundary.any() else 0.0

    background_ring = boundary & ~lesion_mask
    lesion_values = image[lesion_mask].astype(np.float32) / 255.0
    background_values = image[background_ring].astype(np.float32) / 255.0
    if lesion_values.size and background_values.size:
        lesion_background_contrast = float(
            np.mean(lesion_values) - np.median(background_values)
        )
        lesion_peak_background_contrast = float(
            np.percentile(lesion_values, 99) - np.median(background_values)
        )
    else:
        lesion_background_contrast = 0.0
        lesion_peak_background_contrast = 0.0

    image_float = image.astype(np.float64) / 255.0
    lowpass = cv2.GaussianBlur(image_float, (0, 0), sigmaX=1.2, sigmaY=1.2)
    highpass = image_float - lowpass
    if lesion_mask.any():
        lesion_laplacian_abs_mean = float(np.mean(np.abs(lap_image[lesion_mask])))
        lesion_highpass_abs_mean = float(np.mean(np.abs(highpass[lesion_mask])))
        lesion_highpass_p95 = float(np.percentile(np.abs(highpass[lesion_mask]), 95))
    else:
        lesion_laplacian_abs_mean = 0.0
        lesion_highpass_abs_mean = 0.0
        lesion_highpass_p95 = 0.0

    pre_restore_contrast = lesion_background_contrast
    pre_restore_hf = lesion_highpass_abs_mean
    pre_restore_boundary_mae = boundary_mae
    pre_restore_boundary_lap = boundary_lap_shift
    post_restore_contrast = lesion_background_contrast
    post_restore_hf = lesion_highpass_abs_mean
    post_restore_boundary_mae = boundary_mae
    post_restore_boundary_lap = boundary_lap_shift
    restore_delta_mean = _optional_float(row, "restore_delta_mean", 0.0)
    restore_delta_max = _optional_float(row, "restore_delta_max", 0.0)
    pre_restore_path = str(row.get("pre_restore_image_path", "") or "")
    if pre_restore_path and Path(pre_restore_path).is_file():
        pre_restore = _read_gray(Path(pre_restore_path))
        if pre_restore.shape != image.shape:
            raise ValueError(f"Shape mismatch for pre-restore image: {pre_restore_path}")
        pre_diff = (
            np.abs(pre_restore.astype(np.float32) - background.astype(np.float32)) / 255.0
        )
        pre_lap = cv2.Laplacian(pre_restore.astype(np.float64) / 255.0, cv2.CV_64F)
        pre_restore_boundary_mae = (
            float(np.mean(pre_diff[boundary])) if boundary.any() else 0.0
        )
        pre_restore_boundary_lap = (
            float(np.mean(np.abs(pre_lap[boundary] - lap_background[boundary])))
            if boundary.any()
            else 0.0
        )
        pre_lesion_values = pre_restore[lesion_mask].astype(np.float32) / 255.0
        pre_background_values = pre_restore[background_ring].astype(np.float32) / 255.0
        if pre_lesion_values.size and pre_background_values.size:
            pre_restore_contrast = float(
                np.mean(pre_lesion_values) - np.median(pre_background_values)
            )
        else:
            pre_restore_contrast = 0.0
        pre_lowpass = cv2.GaussianBlur(
            pre_restore.astype(np.float64) / 255.0,
            (0, 0),
            sigmaX=1.2,
            sigmaY=1.2,
        )
        pre_highpass = pre_restore.astype(np.float64) / 255.0 - pre_lowpass
        pre_restore_hf = (
            float(np.mean(np.abs(pre_highpass[lesion_mask]))) if lesion_mask.any() else 0.0
        )
        restore_delta = (
            np.abs(image.astype(np.float32) - pre_restore.astype(np.float32)) / 255.0
        )
        changed = restore_delta > 0
        computed_mean = float(np.mean(restore_delta[changed])) if changed.any() else 0.0
        computed_max = float(np.max(restore_delta)) if restore_delta.size else 0.0
        restore_delta_mean = _optional_float(row, "restore_delta_mean", computed_mean)
        restore_delta_max = _optional_float(row, "restore_delta_max", computed_max)

    bright_components = extract_bright_components(image)
    bright_count_near_insert = 0
    for component in bright_components:
        left, top, width, height = component["bbox"]
        component_mask = np.zeros(image.shape, dtype=bool)
        component_mask[top : top + height, left : left + width] = True
        if np.logical_and(component_mask, support_mask).any():
            bright_count_near_insert += 1

    component_summary = _component_area_summary(lesion_mask)
    calc_metrics = calc_spot_metrics(
        image,
        background,
        lesion_mask,
        support_mask,
        boundary_width=boundary_width,
    )
    coords = np.argwhere(lesion_mask)
    if len(coords):
        top, left = coords.min(axis=0)
        bottom, right = coords.max(axis=0)
        border_touching = bool(
            top <= 0
            or left <= 0
            or bottom >= image.shape[0] - 1
            or right >= image.shape[1] - 1
        )
    else:
        border_touching = False

    tissue = background > tissue_threshold
    tissue_violation = (
        float(np.count_nonzero(support_mask & ~tissue) / np.count_nonzero(support_mask))
        if support_mask.any()
        else 0.0
    )
    if boundary_mae > 0.0045 or boundary_lap_shift > 0.0060 or outside_mae > 1e-8:
        sample_quality_status = "FAIL_BOUNDARY"
    elif lesion_highpass_abs_mean < 0.090:
        sample_quality_status = "FAIL_HF"
    elif lesion_background_contrast < 0.180:
        sample_quality_status = "LOW_CONTRAST_AFTER_RESTORE"
    else:
        sample_quality_status = "PASS_SAMPLE"

    return {
        "sample_id": row.get("sample_id", Path(row["image_path"]).stem),
        "mode": row["mode"],
        **clinical_metadata_from_row(row),
        "sample_quality_status": sample_quality_status,
        "manifest_sample_quality_status": str(
            row.get("sample_quality_status", sample_quality_status)
        ),
        "outside_mae": outside_mae,
        "outside_p95_abs_diff": outside_p95,
        "outside_ssim": outside_ssim,
        "boundary_mae": boundary_mae,
        "boundary_laplacian_abs_shift": boundary_lap_shift,
        "lesion_background_contrast": lesion_background_contrast,
        "lesion_peak_background_contrast": lesion_peak_background_contrast,
        "lesion_laplacian_abs_mean": lesion_laplacian_abs_mean,
        "lesion_highpass_abs_mean": lesion_highpass_abs_mean,
        "lesion_highpass_abs_p95": lesion_highpass_p95,
        "pre_restore_contrast": pre_restore_contrast,
        "post_restore_contrast": post_restore_contrast,
        "pre_restore_hf": pre_restore_hf,
        "post_restore_hf": post_restore_hf,
        "pre_restore_boundary_mae": pre_restore_boundary_mae,
        "post_restore_boundary_mae": post_restore_boundary_mae,
        "pre_restore_boundary_laplacian_abs_shift": pre_restore_boundary_lap,
        "post_restore_boundary_laplacian_abs_shift": post_restore_boundary_lap,
        "restore_delta_mean": restore_delta_mean,
        "restore_delta_max": restore_delta_max,
        "restore_iters": _optional_float(row, "restore_iters", 0.0),
        "restore_delta_total": _optional_float(row, "restore_delta_total", 0.0),
        "reached_target": _optional_float(row, "reached_target", 0.0),
        "reached_min_acceptable": _optional_float(row, "reached_min_acceptable", 0.0),
        "lesion_component_count": component_summary["count"],
        "lesion_component_area_p50": component_summary["area_p50"],
        "lesion_component_area_p95": component_summary["area_p95"],
        "lesion_component_area_max": component_summary["area_max"],
        "bright_component_count_near_insert": float(bright_count_near_insert),
        "topk_mean_intensity": calc_metrics["topk_mean_intensity"],
        "topk_response_sum": calc_metrics["topk_response_sum"],
        "bright_component_count": calc_metrics["bright_component_count"],
        "component_per_image": calc_metrics["component_per_image"],
        "border_touching": float(border_touching),
        "tissue_violation_fraction": tissue_violation,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return aggregate_numeric_rows(rows)


def _write_stratified_csv(strata: dict[str, dict[str, Any]], path: Path) -> None:
    records: list[dict[str, Any]] = []
    for label, payload in strata.items():
        for metric, stats in payload["metrics"].items():
            records.append(
                {
                    "stratum": label,
                    "count": payload["count"],
                    "metric": metric,
                    **stats,
                }
            )
    pd.DataFrame.from_records(records).to_csv(path, index=False)


def _nearest_neighbor_summary(
    generated_paths: list[Path],
    reference_manifest: Path | None,
    reference_kind: str,
    train_split: str,
    val_split: str,
) -> dict[str, Any] | None:
    if reference_manifest is None:
        return None
    training_paths = _manifest_paths(reference_manifest, reference_kind, train_split)
    validation_paths = _manifest_paths(reference_manifest, reference_kind, val_split)
    generated_images = [_read_gray(path) for path in generated_paths]
    training_images = [_read_gray(path) for path in training_paths]
    validation_images = [_read_gray(path) for path in validation_paths]
    screening = screen_nearest_neighbors(
        generated_images,
        validation_images,
        training_images,
        [str(path) for path in generated_paths],
        [str(path) for path in training_paths],
    )
    distances = np.array([match["distance"] for match in screening["matches"]], dtype=np.float64)
    return {
        "baseline_percentile_01": screening["baseline_percentile_01"],
        "distance_min": float(np.min(distances)),
        "distance_p01": float(np.percentile(distances, 1)),
        "distance_p05": float(np.percentile(distances, 5)),
        "distance_p50": float(np.percentile(distances, 50)),
        "memorization_count": int(
            sum(1 for match in screening["matches"] if match["suspicious"])
        ),
        "repetition_count": int(len(screening["duplicate_pairs"])),
    }


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        f"# Composite Quality: {result['mode']}",
        "",
        f"- Samples: {result['sample_count']}",
        f"- Boundary definition: support-mask morphological ring, width={result.get('boundary_width', 5)}",
        "",
    ]
    metadata = result.get("generation_metadata") or {}
    if metadata:
        lines.extend(["## Generation Metadata", ""])
        for key in (
            "injection_mode",
            "lambda_schedule",
            "lambda_min",
            "lambda_max",
            "ring_width",
            "ring_alpha",
            "soft_alpha_mode",
            "soft_alpha_sigma",
            "soft_alpha_power",
            "posterior_cleanup",
            "posterior_cleanup_mode",
            "posterior_ring_width",
            "posterior_ring_alpha",
            "posterior_blur_sigma",
            "posterior_cleanup_start_frac",
            "posterior_cleanup_end_frac",
            "posterior_smooth_iters",
            "final_cleanup",
            "final_boundary_width",
            "final_boundary_alpha",
            "final_blur_sigma",
            "final_smooth_iters",
            "final_contrast_restore",
            "final_hf_restore",
            "final_cleanup_strength",
            "core_contrast_restore",
            "core_contrast_mode",
            "core_contrast_target",
            "core_contrast_strength",
            "core_contrast_max_delta",
            "core_contrast_max_scale",
            "core_contrast_erode",
            "core_contrast_feather_sigma",
            "core_contrast_clip_percentile",
            "core_contrast_use_ring_mean",
            "core_contrast_min_acceptable",
            "core_contrast_step_delta",
            "core_contrast_max_iters",
            "core_contrast_eval_aligned",
            "sample_quality_reject",
            "sample_quality_max_retry",
            "calc_specific_mode",
            "calc_topk_fraction",
            "calc_topk_min_pixels",
            "calc_topk_max_pixels",
            "calc_response_sigma",
            "calc_restore_max_delta",
            "calc_ring_width",
            "calc_ring_cleanup_weight",
            "eval_boundary_width",
            "manifest",
            "pre_cleanup_manifest",
        ):
            if key in metadata:
                lines.append(f"- {key}: `{metadata[key]}`")
        lines.append("")
    lines.extend(
        [
            "## Metrics",
            "",
        ]
    )
    lines.extend(
        [
        "| Metric | Mean | P50 | P95 | Max |",
        "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, stats in result["metrics"].items():
        lines.append(
            f"| {name} | {stats['mean']:.6g} | {stats['p50']:.6g} | "
            f"{stats['p95']:.6g} | {stats['max']:.6g} |"
        )
    assessment_strata = (result.get("stratified_metrics") or {}).get("assessment") or {}
    if assessment_strata:
        lines.extend(
            [
                "",
                "## Assessment-Stratified Metrics",
                "",
                "| Assessment | Count | outside_mae | boundary_mae | boundary_laplacian_abs_shift | lesion_highpass_abs_mean | lesion_background_contrast |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, payload in assessment_strata.items():
            metrics = payload["metrics"]
            def mean(name: str) -> float:
                return float(metrics.get(name, {}).get("mean", 0.0))

            lines.append(
                f"| {label} | {payload['count']} | "
                f"{mean('outside_mae'):.6g} | "
                f"{mean('boundary_mae'):.6g} | "
                f"{mean('boundary_laplacian_abs_shift'):.6g} | "
                f"{mean('lesion_highpass_abs_mean'):.6g} | "
                f"{mean('lesion_background_contrast'):.6g} |"
            )
    if result.get("nearest_neighbor_screen") is not None:
        nn = result["nearest_neighbor_screen"]
        lines.extend(
            [
                "",
                "## Nearest Neighbor Screen",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| distance_min | {nn['distance_min']:.6g} |",
                f"| distance_p01 | {nn['distance_p01']:.6g} |",
                f"| distance_p05 | {nn['distance_p05']:.6g} |",
                f"| distance_p50 | {nn['distance_p50']:.6g} |",
                f"| repetition_count | {nn['repetition_count']} |",
                f"| memorization_count | {nn['memorization_count']} |",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_composites(
    *,
    manifest: Path,
    output_dir: Path,
    reference_manifest: Path | None,
    reference_kind: str,
    train_split: str,
    val_split: str,
    tissue_threshold: int,
    boundary_width: int,
) -> dict[str, Any]:
    frame = pd.read_csv(manifest)
    missing = _REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Composite manifest missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Composite manifest is empty")
    rows = [
        _row_metrics(row, tissue_threshold, boundary_width)
        for _, row in frame.iterrows()
    ]
    generated_paths = [Path(str(path)) for path in frame["image_path"]]
    metadata_path = manifest.parent / "metadata.json"
    generation_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    result = {
        "mode": str(frame.iloc[0]["mode"]),
        "sample_count": len(rows),
        "boundary_width": boundary_width,
        "metrics": _aggregate(rows),
        "stratified_metrics": {
            column: stratified_numeric_rows(rows, group_column=column)
            for column in ("assessment", "pathology", "breast_density")
        },
        "rows": rows,
        "generation_metadata": generation_metadata,
        "nearest_neighbor_screen": _nearest_neighbor_summary(
            generated_paths,
            reference_manifest,
            reference_kind,
            train_split,
            val_split,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(output_dir / "per_sample_metrics.csv", index=False)
    _write_stratified_csv(
        result["stratified_metrics"]["assessment"],
        output_dir / "metrics_by_assessment.csv",
    )
    _write_stratified_csv(
        result["stratified_metrics"]["breast_density"],
        output_dir / "metrics_by_breast_density.csv",
    )
    (output_dir / "report.md").write_text(_render_report(result), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--reference-kind", default="global")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--tissue-threshold", type=int, default=5)
    parser.add_argument("--boundary-width", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_composites(
        manifest=args.manifest,
        output_dir=args.output_dir,
        reference_manifest=args.reference_manifest,
        reference_kind=args.reference_kind,
        train_split=args.train_split,
        val_split=args.val_split,
        tissue_threshold=args.tissue_threshold,
        boundary_width=args.boundary_width,
    )
    print(f"Saved composite quality report for {result['mode']} to {args.output_dir}")


if __name__ == "__main__":
    main()
