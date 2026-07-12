from __future__ import annotations

import plistlib
from pathlib import Path

import numpy as np

from dmgr_medical.data.inbreast import (
    cluster_calcifications,
    eligible_clusters,
    extract_centered_patch,
    normalize_mammogram,
    parse_inbreast_plist,
)


def test_parse_inbreast_plist_keeps_only_calcification_rois(tmp_path: Path) -> None:
    path = tmp_path / "sample.xml"
    payload = {
        "Images": [
            {
                "ROIs": [
                    {"Name": "Calcification", "Point_px": ["(10.0, 12.0)"]},
                    {"Name": "Calcifications", "Point_px": ["(20.0, 22.0)", "(24.0, 22.0)"]},
                    {"Name": "Mass", "Point_px": ["(30.0, 32.0)"]},
                ]
            }
        ]
    }
    with path.open("wb") as handle:
        plistlib.dump(payload, handle)

    rois = parse_inbreast_plist(path)

    assert len(rois) == 2
    np.testing.assert_allclose(rois[0], [[10.0, 12.0]])
    np.testing.assert_allclose(rois[1], [[20.0, 22.0], [24.0, 22.0]])


def test_normalize_mammogram_inverts_monochrome1() -> None:
    pixels = np.asarray([[0, 100], [200, 300]], dtype=np.float32)

    mono2 = normalize_mammogram(pixels, photometric="MONOCHROME2", lower_percentile=0, upper_percentile=100)
    mono1 = normalize_mammogram(pixels, photometric="MONOCHROME1", lower_percentile=0, upper_percentile=100)

    np.testing.assert_array_equal(mono1, 255 - mono2)
    assert mono2.dtype == np.uint8


def test_cluster_calcifications_is_deterministic() -> None:
    centers = np.asarray([[10.0, 10.0], [15.0, 12.0], [100.0, 100.0]])

    clusters = cluster_calcifications(centers, max_distance=10.0)

    assert [cluster.tolist() for cluster in clusters] == [[0, 1], [2]]


def test_eligible_clusters_rejects_isolated_calcifications() -> None:
    clusters = [np.asarray([0]), np.asarray([1, 2]), np.asarray([3, 4, 5])]

    selected = eligible_clusters(clusters, min_rois=3)

    assert [cluster.tolist() for cluster in selected] == [[3, 4, 5]]


def test_extract_centered_patch_keeps_mask_aligned_at_border() -> None:
    image = np.arange(100, dtype=np.uint8).reshape(10, 10)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0:2, 0:2] = 255

    image_patch, mask_patch, top, left = extract_centered_patch(
        image,
        mask,
        center_y=0.5,
        center_x=0.5,
        size=8,
    )

    assert image_patch.shape == mask_patch.shape == (8, 8)
    assert mask_patch.sum() == 4 * 255
    np.testing.assert_array_equal(image_patch[mask_patch > 0], image[mask > 0])
    assert top == 0 and left == 0
