"""Calcification-specific primitive metrics for synthetic CBIS patches."""

from __future__ import annotations

import cv2
import numpy as np


def _as_unit_float(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.float32)
    if values.size and float(values.max()) > 1.0:
        values = values / 255.0
    return values


def bright_response_map(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    *,
    sigma: float = 1.2,
) -> np.ndarray:
    """Return positive local high-frequency bright response inside lesion_mask."""
    image_float = _as_unit_float(image)
    if sigma > 0:
        low = cv2.GaussianBlur(
            image_float,
            (0, 0),
            sigmaX=max(float(sigma), 1e-6),
            sigmaY=max(float(sigma), 1e-6),
        )
    else:
        low = image_float
    response = np.maximum(image_float - low, 0.0).astype(np.float32)
    response[~lesion_mask.astype(bool)] = 0.0
    return response


def topk_bright_mask(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    *,
    topk_fraction: float = 0.05,
    min_pixels: int = 8,
    max_pixels: int = 64,
    sigma: float = 1.2,
) -> np.ndarray:
    """Select top bright-response pixels inside the lesion core."""
    lesion = lesion_mask.astype(bool)
    mask = np.zeros(lesion.shape, dtype=bool)
    count = int(np.count_nonzero(lesion))
    if count == 0:
        return mask
    k = int(np.ceil(count * max(float(topk_fraction), 0.0)))
    k = max(int(min_pixels), k)
    k = min(int(max_pixels), k, count)
    if k <= 0:
        return mask
    response = bright_response_map(image, lesion, sigma=sigma)
    coords = np.flatnonzero(lesion.ravel())
    values = response.ravel()[coords]
    if values.size <= k:
        mask.ravel()[coords] = True
        return mask
    selected = np.argpartition(values, -k)[-k:]
    mask.ravel()[coords[selected]] = True
    return mask


def bright_component_count(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    *,
    sigma: float = 1.2,
    min_response: float = 0.02,
    min_area: int = 1,
    max_area: int = 128,
) -> int:
    """Count compact bright high-frequency components inside the lesion mask."""
    lesion = lesion_mask.astype(bool)
    if not lesion.any():
        return 0
    response = bright_response_map(image, lesion, sigma=sigma)
    values = response[lesion]
    if values.size == 0:
        return 0
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust = median + 3.5 * 1.4826 * mad
    percentile = float(np.percentile(values, 90))
    threshold = max(float(min_response), robust, percentile)
    binary = ((response >= threshold) & lesion).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    kept = 0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if int(min_area) <= area <= int(max_area):
            kept += 1
    return kept


def _boundary_ring(mask: np.ndarray, width: int = 5) -> np.ndarray:
    if width <= 0 or not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    kernel = np.ones((width * 2 + 1, width * 2 + 1), dtype=np.uint8)
    binary = mask.astype(np.uint8)
    dilated = cv2.dilate(binary, kernel) > 0
    eroded = cv2.erode(binary, kernel) > 0
    return dilated & ~eroded


def calc_spot_metrics(
    image: np.ndarray,
    background: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
    *,
    topk_fraction: float = 0.05,
    min_pixels: int = 8,
    max_pixels: int = 64,
    sigma: float = 1.2,
    boundary_width: int = 5,
) -> dict[str, float]:
    """Summarize sparse bright calcification primitives in a composed patch."""
    lesion = lesion_mask.astype(bool)
    support = support_mask.astype(bool)
    image_float = _as_unit_float(image)
    response = bright_response_map(image, lesion, sigma=sigma)
    topk = topk_bright_mask(
        image,
        lesion,
        topk_fraction=topk_fraction,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        sigma=sigma,
    )
    if topk.any():
        topk_mean = float(np.mean(image_float[topk]))
        topk_sum = float(np.sum(response[topk]))
    else:
        topk_mean = 0.0
        topk_sum = 0.0

    low = cv2.GaussianBlur(
        image_float,
        (0, 0),
        sigmaX=max(float(sigma), 1e-6),
        sigmaY=max(float(sigma), 1e-6),
    )
    hf = image_float - low
    lesion_hf = float(np.mean(np.abs(hf[lesion]))) if lesion.any() else 0.0

    ring = _boundary_ring(support, width=boundary_width) & ~lesion
    lesion_values = image_float[lesion]
    ring_values = image_float[ring]
    if lesion_values.size and ring_values.size:
        contrast = float(np.mean(lesion_values) - np.median(ring_values))
    else:
        contrast = 0.0

    component_count = bright_component_count(image, lesion, sigma=sigma)
    return {
        "topk_mean_intensity": topk_mean,
        "topk_response_sum": topk_sum,
        "bright_component_count": float(component_count),
        "component_per_image": float(component_count),
        "lesion_hf": lesion_hf,
        "lesion_background_contrast": contrast,
    }
