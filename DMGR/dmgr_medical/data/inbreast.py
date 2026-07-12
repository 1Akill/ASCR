"""Pure helpers for INbreast DICOM and calcification annotations."""

from __future__ import annotations

import plistlib
import re
from pathlib import Path

import numpy as np


_POINT = re.compile(r"\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)")
_CALCIFICATION_NAMES = {"calcification", "calcifications"}


def parse_inbreast_plist(path: Path) -> list[np.ndarray]:
    """Return calcification ROI polygons as arrays of ``(x, y)`` points."""
    with Path(path).open("rb") as handle:
        payload = plistlib.load(handle)
    results: list[np.ndarray] = []
    for image in payload.get("Images", []):
        for roi in image.get("ROIs", []):
            if str(roi.get("Name", "")).strip().lower() not in _CALCIFICATION_NAMES:
                continue
            points: list[tuple[float, float]] = []
            for value in roi.get("Point_px", []):
                match = _POINT.search(str(value))
                if match:
                    points.append((float(match.group(1)), float(match.group(2))))
            if points:
                results.append(np.asarray(points, dtype=np.float64))
    return results


def normalize_mammogram(
    pixels: np.ndarray,
    *,
    photometric: str,
    lower_percentile: float = 0.5,
    upper_percentile: float = 99.5,
) -> np.ndarray:
    """Map a mammogram to deterministic uint8 intensities."""
    array = np.asarray(pixels, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("mammogram pixels must be a 2D array")
    if not 0 <= lower_percentile < upper_percentile <= 100:
        raise ValueError("percentiles must satisfy 0 <= lower < upper <= 100")
    foreground = array[np.isfinite(array) & (array != 0)]
    if not len(foreground):
        foreground = array[np.isfinite(array)]
    if not len(foreground):
        raise ValueError("mammogram contains no finite pixels")
    low, high = np.percentile(foreground, [lower_percentile, upper_percentile])
    if high <= low:
        high = low + 1.0
    normalized = np.clip((array - low) / (high - low), 0.0, 1.0)
    output = np.rint(normalized * 255.0).astype(np.uint8)
    if str(photometric).upper() == "MONOCHROME1":
        output = 255 - output
    elif str(photometric).upper() != "MONOCHROME2":
        raise ValueError(f"Unsupported photometric interpretation: {photometric}")
    return output


def cluster_calcifications(centers: np.ndarray, *, max_distance: float) -> list[np.ndarray]:
    """Cluster calcification centers by transitive Euclidean proximity."""
    points = np.asarray(centers, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("centers must have shape [N, 2]")
    if max_distance <= 0:
        raise ValueError("max_distance must be positive")
    parent = list(range(len(points)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    for left in range(len(points)):
        distances = np.linalg.norm(points[left + 1 :] - points[left], axis=1)
        for offset in np.flatnonzero(distances <= max_distance):
            union(left, left + 1 + int(offset))
    groups: dict[int, list[int]] = {}
    for index in range(len(points)):
        groups.setdefault(find(index), []).append(index)
    return [np.asarray(groups[key], dtype=np.int64) for key in sorted(groups)]


def eligible_clusters(clusters: list[np.ndarray], *, min_rois: int) -> list[np.ndarray]:
    """Keep clinically cluster-like groups with at least ``min_rois`` annotations."""
    if min_rois <= 0:
        raise ValueError("min_rois must be positive")
    return [np.asarray(cluster, dtype=np.int64) for cluster in clusters if len(cluster) >= min_rois]


def extract_centered_patch(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    center_y: float,
    center_x: float,
    size: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Extract aligned image/mask patches, padding only when the source is small."""
    if image.shape != mask.shape or image.ndim != 2:
        raise ValueError("image and mask must have matching 2D shapes")
    if size <= 0:
        raise ValueError("size must be positive")
    height, width = image.shape
    top = int(round(center_y - size / 2))
    left = int(round(center_x - size / 2))
    if height >= size:
        top = int(np.clip(top, 0, height - size))
    if width >= size:
        left = int(np.clip(left, 0, width - size))

    def crop(array: np.ndarray) -> np.ndarray:
        output = np.zeros((size, size), dtype=array.dtype)
        src_top, src_left = max(0, top), max(0, left)
        src_bottom, src_right = min(height, top + size), min(width, left + size)
        dst_top, dst_left = src_top - top, src_left - left
        output[dst_top : dst_top + src_bottom - src_top, dst_left : dst_left + src_right - src_left] = array[
            src_top:src_bottom, src_left:src_right
        ]
        return output

    return crop(image), crop(mask), top, left
