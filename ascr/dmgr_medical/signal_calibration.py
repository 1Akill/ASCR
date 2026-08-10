"""CBIS-train reference calibration for sparse ASCR lesion signals."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import frangi
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize


def positive_high_frequency_score(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    sigma: float = 1.2,
) -> float:
    if image.shape != mask.shape:
        raise ValueError("image and mask must have matching shapes")
    selected = mask > 0
    if not selected.any():
        raise ValueError("signal mask is empty")
    normalized = image.astype(np.float32) / 255.0
    lowpass = cv2.GaussianBlur(normalized, (0, 0), sigmaX=sigma, sigmaY=sigma)
    residual = np.maximum(normalized - lowpass, 0.0)[selected]
    count = min(len(residual), max(1, min(64, max(8, round(len(residual) * 0.01)))))
    return float(np.partition(residual, -count)[-count:].mean())


def empirical_targets(source_scores: np.ndarray, reference_scores: np.ndarray) -> np.ndarray:
    source = np.asarray(source_scores, dtype=np.float64)
    reference = np.asarray(reference_scores, dtype=np.float64)
    if source.ndim != 1 or reference.ndim != 1 or not len(source) or not len(reference):
        raise ValueError("source and reference scores must be non-empty one-dimensional arrays")
    if not np.isfinite(source).all() or not np.isfinite(reference).all():
        raise ValueError("signal scores must be finite")
    order = np.argsort(source, kind="stable")
    quantiles = (np.arange(len(source), dtype=np.float64) + 0.5) / len(source)
    ranked_targets = np.quantile(reference, quantiles)
    targets = np.empty_like(ranked_targets)
    targets[order] = ranked_targets
    return targets


def calibrate_signal(
    image: np.ndarray,
    alpha_mask: np.ndarray,
    original_score: float,
    target_score: float,
    *,
    sigma: float = 1.2,
    min_gain: float = 0.10,
    max_gain: float = 2.00,
) -> tuple[np.ndarray, float]:
    if image.shape != alpha_mask.shape:
        raise ValueError("image and alpha mask must have matching shapes")
    if original_score < 0 or target_score < 0:
        raise ValueError("signal scores must be non-negative")
    gain = max_gain if original_score <= 1e-8 else target_score / original_score
    gain = float(np.clip(gain, min_gain, max_gain))
    normalized = image.astype(np.float32) / 255.0
    lowpass = cv2.GaussianBlur(normalized, (0, 0), sigmaX=sigma, sigmaY=sigma)
    adjusted = np.clip(lowpass + gain * (normalized - lowpass), 0.0, 1.0)
    alpha = alpha_mask.astype(np.float32) / 255.0
    blended = normalized * (1.0 - alpha) + adjusted * alpha
    calibrated = np.rint(np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8)
    calibrated[alpha_mask == 0] = image[alpha_mask == 0]
    return calibrated, gain


def project_carrier_residual(
    image: np.ndarray,
    carrier: np.ndarray,
    support_mask: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Contract an ASCR residual toward its carrier inside the locked support.

    This is the final ASCR signal projection, not an operation on detector
    scores.  Pixels outside the support remain byte-identical to ``image`` so
    the locked-comparison identity guarantee is preserved.
    """
    if image.shape != carrier.shape or image.shape != support_mask.shape:
        raise ValueError("image, carrier, and support mask must have matching shapes")
    if not np.isfinite(strength) or not 0.0 <= float(strength) <= 1.0:
        raise ValueError("residual strength must be finite and in [0, 1]")
    selected = support_mask > 0
    if not selected.any():
        raise ValueError("support mask is empty")
    result = image.copy()
    blended = carrier.astype(np.float32) + float(strength) * (
        image.astype(np.float32) - carrier.astype(np.float32)
    )
    result[selected] = np.rint(np.clip(blended[selected], 0.0, 255.0)).astype(
        np.uint8
    )
    return result


def project_blob_isotropic_residual(
    image: np.ndarray,
    carrier: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
    *,
    anisotropy_weight: float = 0.5,
    sigma: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Suppress line-like positive residuals while retaining core evidence.

    The Hessian eigenvalue ratio distinguishes locally isotropic peaks from
    ridges.  Only the positive carrier residual inside the locked support is
    reweighted.  A deterministic gain then restores the lesion-core top-k
    mean, so the intervention changes residual geometry rather than its main
    detection signal.
    """
    if not (
        image.shape == carrier.shape == lesion_mask.shape == support_mask.shape
    ):
        raise ValueError("blob projection inputs must have matching shapes")
    if not 0.0 <= float(anisotropy_weight) <= 1.0:
        raise ValueError("anisotropy_weight must be in [0, 1]")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    lesion = lesion_mask > 0
    support = support_mask > 0
    if not lesion.any() or not support.any() or not np.all(lesion <= support):
        raise ValueError("lesion must be non-empty and contained in support")

    residual = (
        image.astype(np.float32) - carrier.astype(np.float32)
    ) / 255.0
    positive = np.maximum(residual, 0.0)
    positive[~support] = 0.0
    smooth = cv2.GaussianBlur(positive, (0, 0), sigmaX=sigma, sigmaY=sigma)
    dxx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3)
    delta = np.sqrt(np.maximum((dxx - dyy) ** 2 + 4.0 * dxy ** 2, 0.0))
    eigen_a = np.abs(0.5 * (dxx + dyy + delta))
    eigen_b = np.abs(0.5 * (dxx + dyy - delta))
    maximum = np.maximum(eigen_a, eigen_b)
    isotropy = np.ones_like(maximum, dtype=np.float32)
    curved = maximum > 1e-8
    isotropy[curved] = (
        np.minimum(eigen_a[curved], eigen_b[curved]) / maximum[curved]
    )
    weights = 1.0 - float(anisotropy_weight) * (1.0 - isotropy)
    adjusted_positive = positive * weights

    def core_score(values: np.ndarray) -> float:
        selected = values[lesion]
        count = min(
            len(selected),
            max(1, min(64, max(8, round(len(selected) * 0.01)))),
        )
        return float(np.partition(selected, -count)[-count:].mean())

    original_core = core_score(positive)
    adjusted_core = core_score(adjusted_positive)
    gain = 1.0 if adjusted_core <= 1e-8 else original_core / adjusted_core
    adjusted_positive *= float(gain)
    projected_residual = np.minimum(residual, 0.0) + adjusted_positive
    projected = image.copy()
    values = carrier.astype(np.float32) + 255.0 * projected_residual
    projected[support] = np.rint(
        np.clip(values[support], 0.0, 255.0)
    ).astype(np.uint8)
    final_positive = np.maximum(
        (projected.astype(np.float32) - carrier.astype(np.float32)) / 255.0,
        0.0,
    )
    return projected, {
        "anisotropy_weight": float(anisotropy_weight),
        "sigma": float(sigma),
        "core_signal_before": original_core,
        "core_signal_after": core_score(final_positive),
        "core_restore_gain": float(gain),
        "mean_isotropy_in_lesion": float(isotropy[lesion].mean()),
        "mean_weight_in_lesion": float(weights[lesion].mean()),
    }


def carrier_residual_features(
    image: np.ndarray,
    carrier: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[float, float]:
    """Measure sparse core evidence and total carrier residual burden."""
    if not (
        image.shape == carrier.shape == lesion_mask.shape == support_mask.shape
    ):
        raise ValueError("carrier residual inputs must have matching shapes")
    lesion = lesion_mask > 0
    support = support_mask > 0
    if not lesion.any() or not support.any():
        raise ValueError("lesion and support masks must be non-empty")
    if not np.all(lesion <= support):
        raise ValueError("lesion mask must be contained in support mask")
    residual = (
        image.astype(np.float32) - carrier.astype(np.float32)
    ) / 255.0
    positive_core = np.maximum(residual[lesion], 0.0)
    count = min(
        len(positive_core),
        max(1, min(64, max(8, round(len(positive_core) * 0.01)))),
    )
    core_signal = float(np.partition(positive_core, -count)[-count:].mean())
    support_mae = float(np.abs(residual[support]).mean())
    return core_signal, support_mae


def carrier_residual_morphology(
    image: np.ndarray,
    carrier: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> dict[str, float]:
    """Measure whether a positive carrier residual is blob-like or line-like."""
    if not (
        image.shape == carrier.shape == lesion_mask.shape == support_mask.shape
    ):
        raise ValueError("carrier residual inputs must have matching shapes")
    lesion = lesion_mask > 0
    support = support_mask > 0
    if not lesion.any() or not support.any():
        raise ValueError("lesion and support masks must be non-empty")
    if not np.all(lesion <= support):
        raise ValueError("lesion mask must be contained in support mask")

    residual = np.maximum(
        (image.astype(np.float32) - carrier.astype(np.float32)) / 255.0,
        0.0,
    )
    residual[~support] = 0.0
    blob = np.zeros_like(residual)
    for sigma in (1.0, 2.0, 3.0):
        blurred = cv2.GaussianBlur(residual, (0, 0), sigmaX=sigma, sigmaY=sigma)
        response = -cv2.Laplacian(blurred, cv2.CV_32F)
        blob = np.maximum(blob, np.maximum(response, 0.0))
    line_response = frangi(
        residual, sigmas=(1, 2, 3), black_ridges=False
    ).astype(np.float32)
    blob_p95 = float(np.quantile(blob[lesion], 0.95))
    line_p95 = float(np.quantile(line_response[lesion], 0.95))

    regions = regionprops(label(lesion, connectivity=2))
    areas = np.asarray([region.area for region in regions], dtype=np.float64)
    eccentricities = np.asarray(
        [region.eccentricity for region in regions], dtype=np.float64
    )
    extents = np.asarray([region.extent for region in regions], dtype=np.float64)
    skeleton_density = float(skeletonize(lesion).sum() / lesion.sum())
    return {
        "lesion_pixels": float(lesion.sum()),
        "component_count": float(len(regions)),
        "median_component_area": float(np.median(areas)),
        "max_component_eccentricity": float(eccentricities.max(initial=0.0)),
        "median_component_extent": float(np.median(extents)),
        "skeleton_density": skeleton_density,
        "blob_response_p95": blob_p95,
        "line_response_p95": line_p95,
        "blob_line_ratio": float((blob_p95 + 1e-6) / (line_p95 + 1e-6)),
    }


def real_morphology_gate(
    features: dict[str, float],
    reference: dict[str, np.ndarray],
    *,
    neighbors: int = 64,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    ratio_quantile: float = 0.10,
) -> tuple[bool, dict[str, float | int]]:
    """Gate adaptive weakening by an area-conditioned real-lesion envelope."""
    required = {
        "lesion_pixels",
        "component_count",
        "max_component_eccentricity",
        "skeleton_density",
        "line_response_p95",
        "blob_line_ratio",
    }
    if missing := required - set(features):
        raise ValueError(f"features missing morphology fields: {sorted(missing)}")
    if missing := required - set(reference):
        raise ValueError(f"reference missing morphology fields: {sorted(missing)}")
    size = np.asarray(reference["lesion_pixels"], dtype=np.float64)
    if neighbors <= 0 or neighbors > len(size):
        raise ValueError("neighbors must be in [1, reference count]")
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("morphology quantiles must be ordered in [0, 1]")
    if not 0.0 <= ratio_quantile <= 1.0:
        raise ValueError("ratio quantile must be in [0, 1]")
    distance = np.abs(
        np.log1p(size) - np.log1p(float(features["lesion_pixels"]))
    )
    indices = np.argsort(distance, kind="stable")[:neighbors]

    bounds: dict[str, tuple[float, float]] = {}
    for name in (
        "component_count",
        "max_component_eccentricity",
        "skeleton_density",
        "line_response_p95",
    ):
        values = np.asarray(reference[name], dtype=np.float64)[indices]
        bounds[name] = (
            float(np.quantile(values, lower_quantile)),
            float(np.quantile(values, upper_quantile)),
        )
    ratio_floor = float(
        np.quantile(
            np.asarray(reference["blob_line_ratio"], dtype=np.float64)[indices],
            ratio_quantile,
        )
    )
    checks = {
        "component_count_in_envelope": bounds["component_count"][0]
        <= float(features["component_count"])
        <= bounds["component_count"][1],
        "eccentricity_below_ceiling": float(
            features["max_component_eccentricity"]
        )
        <= bounds["max_component_eccentricity"][1],
        "skeleton_density_below_ceiling": float(features["skeleton_density"])
        <= bounds["skeleton_density"][1],
        "line_response_below_ceiling": float(features["line_response_p95"])
        <= bounds["line_response_p95"][1],
        "blob_line_ratio_above_floor": float(features["blob_line_ratio"])
        >= ratio_floor,
    }
    audit: dict[str, float | int] = {
        "gate_pass": int(all(checks.values())),
        "neighbor_count": neighbors,
        "ratio_floor": ratio_floor,
    }
    for name, passed in checks.items():
        audit[name] = int(passed)
    for name, (lower, upper) in bounds.items():
        audit[f"{name}_lower"] = lower
        audit[f"{name}_upper"] = upper
    return bool(audit["gate_pass"]), audit


def real_morphology_soft_score(
    features: dict[str, float],
    reference: dict[str, np.ndarray],
    *,
    neighbors: int = 64,
) -> tuple[float, dict[str, float | int]]:
    """Return an equal-weight real-morphology compatibility in [0, 1]."""
    required = {
        "lesion_pixels",
        "component_count",
        "max_component_eccentricity",
        "skeleton_density",
        "line_response_p95",
        "blob_line_ratio",
    }
    if missing := required - set(features):
        raise ValueError(f"features missing morphology fields: {sorted(missing)}")
    if missing := required - set(reference):
        raise ValueError(f"reference missing morphology fields: {sorted(missing)}")
    size = np.asarray(reference["lesion_pixels"], dtype=np.float64)
    if neighbors <= 0 or neighbors > len(size):
        raise ValueError("neighbors must be in [1, reference count]")
    distance = np.abs(
        np.log1p(size) - np.log1p(float(features["lesion_pixels"]))
    )
    indices = np.argsort(distance, kind="stable")[:neighbors]

    def percentile(name: str) -> float:
        values = np.asarray(reference[name], dtype=np.float64)[indices]
        value = float(features[name])
        return float(
            (np.count_nonzero(values < value) + 0.5 * np.count_nonzero(values == value))
            / len(values)
        )

    percentiles = {
        name: percentile(name)
        for name in (
            "component_count",
            "max_component_eccentricity",
            "skeleton_density",
            "line_response_p95",
            "blob_line_ratio",
        )
    }
    compatibility = {
        "component_count": max(
            0.0, 1.0 - 2.0 * abs(percentiles["component_count"] - 0.5)
        ),
        "max_component_eccentricity": min(
            1.0, 2.0 * (1.0 - percentiles["max_component_eccentricity"])
        ),
        "skeleton_density": min(
            1.0, 2.0 * (1.0 - percentiles["skeleton_density"])
        ),
        "line_response_p95": min(
            1.0, 2.0 * (1.0 - percentiles["line_response_p95"])
        ),
        "blob_line_ratio": min(1.0, 2.0 * percentiles["blob_line_ratio"]),
    }
    score = float(np.mean(list(compatibility.values())))
    audit: dict[str, float | int] = {
        "soft_score": score,
        "neighbor_count": neighbors,
    }
    for name, value in percentiles.items():
        audit[f"{name}_percentile"] = value
    for name, value in compatibility.items():
        audit[f"{name}_compatibility"] = value
    return score, audit


def conditional_reference_target(
    core_signal: float,
    reference_core: np.ndarray,
    reference_mae: np.ndarray,
    *,
    neighbors: int = 32,
    quantile: float = 0.25,
) -> float:
    """Return a local real-reference residual target at matched core signal."""
    core = np.asarray(reference_core, dtype=np.float64)
    mae = np.asarray(reference_mae, dtype=np.float64)
    if core.ndim != 1 or mae.ndim != 1 or len(core) != len(mae) or not len(core):
        raise ValueError("reference features must be equally sized non-empty vectors")
    if not np.isfinite(core).all() or not np.isfinite(mae).all():
        raise ValueError("reference features must be finite")
    if neighbors <= 0 or neighbors > len(core):
        raise ValueError("neighbors must be in [1, reference count]")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("reference quantile must be in [0, 1]")
    indices = np.argsort(np.abs(core - float(core_signal)), kind="stable")[:neighbors]
    return float(np.quantile(mae[indices], quantile))


def solve_real_reference_strength(
    image: np.ndarray,
    carrier: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
    reference_core: np.ndarray,
    reference_mae: np.ndarray,
    *,
    neighbors: int = 32,
    quantile: float = 0.25,
    min_strength: float = 0.05,
    max_strength: float = 1.0,
    grid_step: float = 0.005,
) -> tuple[np.ndarray, dict[str, float]]:
    """Find the least-error ASCR strength against a conditional real target."""
    if not 0.0 <= min_strength <= max_strength <= 1.0:
        raise ValueError("strength bounds must satisfy 0 <= min <= max <= 1")
    if grid_step <= 0.0:
        raise ValueError("grid step must be positive")
    steps = int(np.ceil((max_strength - min_strength) / grid_step))
    grid = np.linspace(min_strength, max_strength, steps + 1)
    original_core, original_mae = carrier_residual_features(
        image, carrier, lesion_mask, support_mask
    )
    best: tuple[float, float, np.ndarray, float, float, float] | None = None
    for strength in grid:
        projected = project_carrier_residual(
            image, carrier, support_mask, float(strength)
        )
        core_signal, support_mae = carrier_residual_features(
            projected, carrier, lesion_mask, support_mask
        )
        target = conditional_reference_target(
            core_signal,
            reference_core,
            reference_mae,
            neighbors=neighbors,
            quantile=quantile,
        )
        relative_error = abs(support_mae - target) / max(target, 1e-8)
        candidate = (
            relative_error,
            -float(strength),
            projected,
            core_signal,
            support_mae,
            target,
        )
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    assert best is not None
    relative_error, negative_strength, projected, core_signal, support_mae, target = best
    return projected, {
        "strength": -negative_strength,
        "original_core_signal": original_core,
        "original_support_mae": original_mae,
        "projected_core_signal": core_signal,
        "projected_support_mae": support_mae,
        "reference_target_mae": target,
        "relative_target_error": relative_error,
    }


def conditional_reference_distribution_strengths(
    reference_strengths: np.ndarray,
    *,
    offset: int = 0,
    phase: int | None = None,
    fixed_levels: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50),
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one balanced strength from a real-reference conditional mixture.

    Every sample defines a five-component distribution consisting of four
    locked low-strength anchors and its real-reference strength.  Positions
    are assigned cyclically so a finite manifest retains balanced coverage.
    The returned component index is useful for a complete generation audit.
    """
    reference = np.asarray(reference_strengths, dtype=np.float64)
    if reference.ndim != 1 or not len(reference):
        raise ValueError("reference strengths must be a non-empty vector")
    if not np.isfinite(reference).all() or ((reference < 0.0) | (reference > 1.0)).any():
        raise ValueError("reference strengths must be finite and in [0, 1]")
    anchors = np.asarray(fixed_levels, dtype=np.float64)
    if (
        anchors.ndim != 1
        or not len(anchors)
        or not np.isfinite(anchors).all()
        or ((anchors < 0.0) | (anchors > 1.0)).any()
        or np.any(np.diff(anchors) <= 0.0)
    ):
        raise ValueError("fixed levels must be strictly increasing in [0, 1]")
    component_count = len(anchors) + 1
    if phase is not None and int(offset) != 0:
        raise ValueError("phase and nonzero offset are mutually exclusive")
    component = np.arange(len(reference), dtype=np.int64) % component_count
    if phase is None:
        component = np.roll(component, -(int(offset) % len(reference)))
    else:
        component = (component + int(phase)) % component_count
    strengths = np.empty_like(reference)
    fixed = component < len(anchors)
    strengths[fixed] = anchors[component[fixed]]
    strengths[~fixed] = reference[~fixed]
    return strengths, component
