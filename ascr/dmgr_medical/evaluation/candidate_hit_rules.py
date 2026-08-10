"""Candidate hit rules for coarse calcification-cluster annotations."""

from __future__ import annotations

import numpy as np

from dmgr_medical.calc_metrics import bright_response_map, topk_bright_mask


def _integer_box(box: np.ndarray, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    if np.asarray(box).shape != (4,):
        raise ValueError("box must contain left, top, right, and bottom")
    height, width = shape
    left, top, right, bottom = np.asarray(box, dtype=np.float64)
    left_i = int(np.clip(np.floor(left), 0, width))
    top_i = int(np.clip(np.floor(top), 0, height))
    right_i = int(np.clip(np.ceil(right), left_i, width))
    bottom_i = int(np.clip(np.ceil(bottom), top_i, height))
    return left_i, top_i, right_i, bottom_i


def any_overlap_hit(box: np.ndarray, mask: np.ndarray) -> bool:
    """Return whether any mask pixel lies inside the candidate box."""
    left, top, right, bottom = _integer_box(box, mask.shape)
    return bool(mask[top:bottom, left:right].any())


def center_in_mask_hit(box: np.ndarray, mask: np.ndarray) -> bool:
    """Return whether the candidate center lies inside the mask."""
    left, top, right, bottom = _integer_box(box, mask.shape)
    if right <= left or bottom <= top:
        return False
    center_x = min(mask.shape[1] - 1, (left + right - 1) // 2)
    center_y = min(mask.shape[0] - 1, (top + bottom - 1) // 2)
    return bool(mask[center_y, center_x])


def central_region_hit(
    box: np.ndarray,
    mask: np.ndarray,
    *,
    central_size: int = 32,
) -> bool:
    """Return whether a centered subregion of a candidate contains mask evidence."""
    if central_size <= 0:
        raise ValueError("central_size must be positive")
    left, top, right, bottom = _integer_box(box, mask.shape)
    if right <= left or bottom <= top:
        return False
    center_x = (left + right) // 2
    center_y = (top + bottom) // 2
    half = central_size // 2
    region_left = max(left, center_x - half)
    region_top = max(top, center_y - half)
    region_right = min(right, region_left + central_size)
    region_bottom = min(bottom, region_top + central_size)
    region_left = max(left, region_right - central_size)
    region_top = max(top, region_bottom - central_size)
    return bool(mask[region_top:region_bottom, region_left:region_right].any())


def high_confidence_calcification_core(
    image: np.ndarray,
    roi_mask: np.ndarray,
    *,
    topk_fraction: float = 0.05,
    min_pixels: int = 8,
    max_pixels: int = 64,
    sigma: float = 1.2,
    min_response: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Select sparse, bright high-frequency evidence within a coarse ROI.

    The returned core is deliberately conservative: top-k pixels are retained
    only when their positive high-pass response reaches ``min_response``.
    """
    if image.shape != roi_mask.shape:
        raise ValueError("image and roi_mask must have matching shapes")
    if min_response < 0:
        raise ValueError("min_response must be non-negative")
    roi = roi_mask.astype(bool)
    response = bright_response_map(image, roi, sigma=sigma)
    core = topk_bright_mask(
        image,
        roi,
        topk_fraction=topk_fraction,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        sigma=sigma,
    )
    core &= response >= float(min_response)
    return core, response


def candidate_rule_labels(
    boxes: np.ndarray,
    roi_mask: np.ndarray,
    core_mask: np.ndarray,
    *,
    central_size: int = 32,
) -> dict[str, np.ndarray]:
    """Compute coarse-ROI and calcification-core labels for candidate boxes."""
    boxes_array = np.asarray(boxes)
    if boxes_array.ndim != 2 or boxes_array.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")
    if roi_mask.shape != core_mask.shape:
        raise ValueError("roi_mask and core_mask must have matching shapes")
    labels = {
        "any_overlap": np.asarray(
            [any_overlap_hit(box, roi_mask) for box in boxes_array], dtype=bool
        ),
        "center_in_roi": np.asarray(
            [center_in_mask_hit(box, roi_mask) for box in boxes_array], dtype=bool
        ),
        "core_in_box": np.asarray(
            [any_overlap_hit(box, core_mask) for box in boxes_array], dtype=bool
        ),
        "core_in_center": np.asarray(
            [
                central_region_hit(box, core_mask, central_size=central_size)
                for box in boxes_array
            ],
            dtype=bool,
        ),
    }
    return labels


def tri_state_training_labels(
    *,
    positive: np.ndarray,
    any_overlap: np.ndarray,
) -> np.ndarray:
    """Return 1 for confident positives, 0 for outside-ROI negatives, -1 to ignore."""
    positive_array = np.asarray(positive, dtype=bool)
    overlap_array = np.asarray(any_overlap, dtype=bool)
    if positive_array.shape != overlap_array.shape:
        raise ValueError("positive and any_overlap must have matching shapes")
    if np.any(positive_array & ~overlap_array):
        raise ValueError("confident positives must be contained in the coarse ROI")
    result = np.full(positive_array.shape, -1, dtype=np.int8)
    result[~overlap_array] = 0
    result[positive_array] = 1
    return result
