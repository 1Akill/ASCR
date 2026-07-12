"""CBIS-train reference calibration for sparse ASCR lesion signals."""

from __future__ import annotations

import cv2
import numpy as np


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
