"""Final generation-quality and patient-bootstrap metrics for repaired ASCR."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np
import pandas as pd


FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)


def calcification_candidate_mask(
    image: np.ndarray,
    support_mask: np.ndarray,
) -> np.ndarray:
    """Extract bright calcification candidates with the locked audit rule."""
    normalized = image.astype(np.float32) / 255.0
    lowpass = cv2.GaussianBlur(normalized, (0, 0), sigmaX=1.2, sigmaY=1.2)
    highpass = normalized - lowpass
    support = support_mask.astype(bool)
    kernel = np.ones((11, 11), dtype=np.uint8)
    ring = (cv2.dilate(support.astype(np.uint8), kernel) > 0) & ~support
    reference = highpass[ring]
    if not reference.size:
        reference = highpass[~support]
    median = float(np.median(reference)) if reference.size else 0.0
    mad = float(np.median(np.abs(reference - median))) if reference.size else 0.0
    threshold = max(median + 4.0 * 1.4826 * mad, 1.0 / 255.0)
    return (highpass > threshold) & support


def lesion_location_metrics(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> dict[str, float]:
    """Measure intended-mask adherence of extracted calcification components."""
    lesion = lesion_mask.astype(bool)
    support = support_mask.astype(bool)
    if image.shape != lesion.shape or image.shape != support.shape:
        raise ValueError("image, lesion mask and support mask must have identical shapes")
    if not lesion.any() or not support.any() or not np.all(lesion <= support):
        raise ValueError("lesion/support masks are empty or inconsistent")

    candidates = calcification_candidate_mask(image, support)
    intersection = int((candidates & lesion).sum())
    union = int((candidates | lesion).sum())
    candidate_count = int(candidates.sum())

    component_count, labels = cv2.connectedComponents(
        lesion.astype(np.uint8), connectivity=8
    )
    component_hits = [
        bool(candidates[labels == label].any())
        for label in range(1, component_count)
    ]
    return {
        "lesion_iou": float(intersection / max(union, 1)),
        "component_recall": float(np.mean(component_hits)) if component_hits else 0.0,
        "mask_spill_ratio": float((candidates & ~lesion).sum() / max(candidate_count, 1)),
        "candidate_pixels": float(candidate_count),
        "intended_mask_pixels": float(lesion.sum()),
    }


def paired_patient_bootstrap(
    details: pd.DataFrame,
    *,
    methods: tuple[str, ...],
    reference: str,
    comparisons: tuple[str, ...],
    replicates: int = 10_000,
    seed: int = 20_260_716,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bootstrap mean five-seed CPM by resampling patients as intact clusters."""
    required = {
        "method",
        "seed",
        "fp_target",
        "patient_id",
        "sample_id",
        "detected",
    }
    if missing := required - set(details.columns):
        raise ValueError(f"patient bootstrap input missing columns: {sorted(missing)}")
    selected = details[
        details["method"].isin(methods)
        & details["fp_target"].astype(float).isin(FP_TARGETS)
    ].copy()
    selected["seed"] = selected["seed"].astype(int)
    selected["fp_target"] = selected["fp_target"].astype(float)
    if set(selected["method"]) != set(methods):
        raise ValueError("patient bootstrap methods are incomplete")

    patients = sorted(selected["patient_id"].astype(str).unique())
    seeds = sorted(selected["seed"].unique())
    if len(seeds) != 5:
        raise ValueError(f"expected five seeds, found {seeds}")
    patient_index = {patient: index for index, patient in enumerate(patients)}
    seed_index = {value: index for index, value in enumerate(seeds)}
    target_index = {value: index for index, value in enumerate(FP_TARGETS)}

    detected_arrays: dict[str, np.ndarray] = {}
    count_arrays: dict[str, np.ndarray] = {}
    expected_samples: set[str] | None = None
    for method in methods:
        method_frame = selected[selected["method"].eq(method)]
        sample_keys = set(method_frame["sample_id"].astype(str))
        if expected_samples is None:
            expected_samples = sample_keys
        elif sample_keys != expected_samples:
            raise ValueError(f"{method} does not share the same frozen positive samples")
        detected = np.zeros((len(seeds), len(FP_TARGETS), len(patients)), dtype=np.float64)
        counts = np.zeros_like(detected)
        grouped = method_frame.groupby(
            ["seed", "fp_target", "patient_id"], sort=False
        )["detected"].agg(["sum", "count"])
        for (model_seed, target, patient), row in grouped.iterrows():
            index = (
                seed_index[int(model_seed)],
                target_index[float(target)],
                patient_index[str(patient)],
            )
            detected[index] = float(row["sum"])
            counts[index] = float(row["count"])
        if np.any(counts == 0):
            raise ValueError(f"{method} has missing seed/target/patient cells")
        detected_arrays[method] = detected
        count_arrays[method] = counts

    per_seed_rows: list[dict[str, float | int | str]] = []
    point_estimates: dict[str, float] = {}
    for method in methods:
        sensitivities = detected_arrays[method].sum(axis=2) / count_arrays[method].sum(axis=2)
        seed_cpm = sensitivities.mean(axis=1)
        point_estimates[method] = float(seed_cpm.mean())
        for model_seed, cpm in zip(seeds, seed_cpm):
            per_seed_rows.append(
                {"method": method, "seed": model_seed, "cpm": float(cpm)}
            )

    rng = np.random.default_rng(seed)
    bootstrap_values = {
        method: np.empty(replicates, dtype=np.float64) for method in methods
    }
    chunk_size = 500
    patient_count = len(patients)
    for start in range(0, replicates, chunk_size):
        stop = min(start + chunk_size, replicates)
        draws = rng.integers(0, patient_count, size=(stop - start, patient_count))
        weights = np.zeros((stop - start, patient_count), dtype=np.float64)
        rows = np.arange(stop - start)[:, None]
        np.add.at(weights, (rows, draws), 1.0)
        for method in methods:
            numerators = np.einsum("bp,stp->bst", weights, detected_arrays[method])
            denominators = np.einsum("bp,stp->bst", weights, count_arrays[method])
            bootstrap_values[method][start:stop] = (
                numerators / denominators
            ).mean(axis=(1, 2))

    method_rows: list[dict[str, float | int | str]] = []
    for method in methods:
        values = bootstrap_values[method]
        method_rows.append(
            {
                "method": method,
                "patients": patient_count,
                "point_cpm": point_estimates[method],
                "bootstrap_ci95_low": float(np.quantile(values, 0.025)),
                "bootstrap_ci95_high": float(np.quantile(values, 0.975)),
                "bootstrap_replicates": replicates,
            }
        )

    comparison_rows: list[dict[str, float | int | str]] = []
    for comparator in comparisons:
        difference = bootstrap_values[reference] - bootstrap_values[comparator]
        point_difference = point_estimates[reference] - point_estimates[comparator]
        comparison_rows.append(
            {
                "contrast": f"{reference}_minus_{comparator}",
                "point_delta_cpm": point_difference,
                "patient_bootstrap_ci95_low": float(np.quantile(difference, 0.025)),
                "patient_bootstrap_ci95_high": float(np.quantile(difference, 0.975)),
                "bootstrap_probability_delta_gt_0": float(np.mean(difference > 0)),
                "patients": patient_count,
                "bootstrap_replicates": replicates,
            }
        )
    return (
        pd.DataFrame(per_seed_rows),
        pd.DataFrame(method_rows),
        pd.DataFrame(comparison_rows),
    )


def summarize_location_rows(
    rows: pd.DataFrame,
    *,
    metrics: tuple[str, ...] = (
        "lesion_iou",
        "component_recall",
        "mask_spill_ratio",
    ),
) -> pd.DataFrame:
    """Return group mean, standard deviation and pair-bootstrap confidence intervals."""
    rng = np.random.default_rng(20_260_716)
    summary_rows: list[dict[str, float | int | str]] = []
    for group, subset in rows.groupby("group", sort=False):
        for metric in metrics:
            values = subset[metric].to_numpy(dtype=np.float64)
            draws = rng.integers(0, len(values), size=(10_000, len(values)))
            boot = values[draws].mean(axis=1)
            summary_rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "count": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "bootstrap_ci95_low": float(np.quantile(boot, 0.025)),
                    "bootstrap_ci95_high": float(np.quantile(boot, 0.975)),
                }
            )
    return pd.DataFrame(summary_rows)
