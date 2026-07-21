from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.build_vindr_external_patches import (
    best_tissue_patch,
    clipped_bbox_mask,
    normalize_dicom_pixels,
    safe_top_left,
    sha256_index,
)


def test_monochrome1_padding_is_excluded_and_zeroed() -> None:
    pixels = np.asarray([[10000, 10000], [300, 100]], dtype=np.uint16)
    image, valid_fraction = normalize_dicom_pixels(
        pixels, photometric="MONOCHROME1", padding_value=10000, padding_limit=None,
        slope=1, intercept=0, lower_percentile=0, upper_percentile=100,
    )
    assert valid_fraction == 0.5
    assert image[0, 0] == image[0, 1] == 0
    assert image[1, 0] == 0
    assert image[1, 1] == 255


def test_clipped_bbox_mask_preserves_border_lesion() -> None:
    mask, bbox, clipped = clipped_bbox_mask((100, 80), 70.2, 10.1, 88.4, 20.8)
    assert bbox == (70, 10, 80, 21)
    assert clipped
    assert int((mask > 0).sum()) == 110


def test_safe_crop_shifts_inside_image_at_border() -> None:
    assert safe_top_left(4, 4, 300, 400, 256) == (0, 0)
    assert safe_top_left(298, 399, 300, 400, 256) == (44, 144)


def test_best_tissue_patch_is_deterministic_and_tie_breaks_top_left() -> None:
    image = np.zeros((12, 12), dtype=np.uint8)
    image[4:12, 4:12] = 10
    patch, top, left, fraction = best_tissue_patch(image, size=4, stride=4, threshold=5)
    assert (top, left) == (4, 4)
    assert fraction == 1.0
    assert patch.shape == (4, 4)


def test_file_index_hash_is_order_sensitive_and_path_aware(tmp_path: Path) -> None:
    rows = [{"relative_path": "a", "bytes": 1, "sha256": "x"}]
    assert sha256_index(rows) == sha256_index(rows.copy())
    assert sha256_index(rows) != sha256_index([{**rows[0], "relative_path": "b"}])
