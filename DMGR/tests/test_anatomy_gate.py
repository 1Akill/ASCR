import numpy as np

from scripts.sample_global_local_rectified import (
    _anatomical_complexity_map,
    _apply_anatomy_gate,
)


def test_anatomical_complexity_map_normalizes_and_masks_outside_tissue() -> None:
    image = np.full((16, 16), 80, dtype=np.uint8)
    image[:, 8:] = 160
    tissue = np.zeros((16, 16), dtype=bool)
    tissue[:, 4:12] = True

    rho = _anatomical_complexity_map(image, tissue_mask=tissue, window_size=3)

    assert rho.shape == image.shape
    assert rho.dtype == np.float32
    assert float(rho.min()) >= 0.0
    assert float(rho.max()) <= 1.0
    assert np.all(rho[~tissue] == 0.0)
    assert float(rho[:, 7:10].mean()) > float(rho[:, 4:6].mean())


def test_apply_anatomy_gate_gamma_zero_is_identity_and_positive_gamma_suppresses_complex_regions() -> None:
    gate = np.ones((2, 3), dtype=np.float32)
    rho = np.asarray([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]], dtype=np.float32)

    unchanged = _apply_anatomy_gate(gate, rho, gamma=0.0)
    suppressed = _apply_anatomy_gate(gate, rho, gamma=1.0)

    np.testing.assert_allclose(unchanged, gate)
    assert suppressed[0, 0] == 1.0
    assert suppressed[0, 2] < suppressed[0, 1] < suppressed[0, 0]
    assert np.all((suppressed >= 0.0) & (suppressed <= 1.0))
