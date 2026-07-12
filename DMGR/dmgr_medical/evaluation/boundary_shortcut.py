"""Deterministic interventions for diagnosing lesion-boundary shortcuts."""

from __future__ import annotations

import cv2
import numpy as np


def _binary(mask: np.ndarray) -> np.ndarray:
    result = (np.asarray(mask) > 0).astype(np.uint8)
    if result.ndim != 2 or not result.any():
        raise ValueError("lesion mask must be a non-empty 2D array")
    return result


def core_removed(image: np.ndarray, mask: np.ndarray, *, radius: int = 3) -> np.ndarray:
    """Inpaint the lesion core while preserving every non-core pixel exactly."""
    source = np.asarray(image, dtype=np.uint8)
    core = _binary(mask)
    changed = cv2.inpaint(source, core * 255, float(radius), cv2.INPAINT_TELEA)
    output = source.copy()
    output[core > 0] = changed[core > 0]
    return output


def ring_perturbed(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    ring_width: int = 4,
    blur_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Blur and intensity-match a lesion annulus while preserving the core."""
    if ring_width <= 0 or blur_sigma <= 0:
        raise ValueError("ring_width and blur_sigma must be positive")
    source = np.asarray(image, dtype=np.uint8)
    core = _binary(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1))
    dilated = cv2.dilate(core, kernel)
    ring = ((dilated > 0) & (core == 0)).astype(np.uint8)
    blurred = cv2.GaussianBlur(source.astype(np.float32), (0, 0), blur_sigma)
    if ring.any():
        source_values = source[ring > 0].astype(np.float32)
        blurred_values = blurred[ring > 0]
        source_mean, source_std = float(source_values.mean()), float(source_values.std())
        blurred_mean, blurred_std = float(blurred_values.mean()), float(blurred_values.std())
        if blurred_std > 1e-6:
            blurred = (blurred - blurred_mean) * (source_std / blurred_std) + source_mean
        else:
            blurred = blurred - blurred_mean + source_mean
    output = source.copy()
    output[ring > 0] = np.clip(np.rint(blurred[ring > 0]), 0, 255).astype(np.uint8)
    return output, ring * 255


def boundary_shortcut_metrics(
    *,
    original_probability: float,
    core_removed_probability: float,
    ring_perturbed_probability: float,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Return paired shortcut metrics for one sample and checkpoint."""
    return {
        "core_residual": float(core_removed_probability / max(original_probability, eps)),
        "ring_drop": float(original_probability - ring_perturbed_probability),
    }

