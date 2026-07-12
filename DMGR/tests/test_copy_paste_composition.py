import numpy as np

from dmgr_medical.composition import _compose


def test_copy_paste_and_simple_insert_are_distinct(monkeypatch) -> None:
    background = np.full((256, 256), 80, dtype=np.uint8)
    local = np.full((80, 80), 80, dtype=np.uint8)
    local[35:45, 35:45] = 220
    monkeypatch.setattr(
        "dmgr_medical.composition.valid_insert_locations",
        lambda *args, **kwargs: (80, 80),
    )
    kwargs = dict(
        rng=np.random.default_rng(9101), tissue_threshold=1,
        min_tissue_fraction=0.0, max_location_attempts=1,
        alpha_dilate=3, alpha_blur_sigma=1.5,
    )
    copy = _compose(background, local, mode="copy_paste", **kwargs)
    simple = _compose(background, local, mode="simple_insert", **kwargs)
    assert not np.array_equal(copy["image"], simple["image"])
    outside_hard_inside_soft = (
        (copy["lesion_mask"] == 0) & (copy["alpha_mask"] > 0)
    )
    assert np.array_equal(copy["image"][outside_hard_inside_soft], background[outside_hard_inside_soft])
