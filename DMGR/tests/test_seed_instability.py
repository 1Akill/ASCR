from __future__ import annotations

import pytest

from dmgr_medical.evaluation.seed_instability import seed_matrix


def test_seed_matrix_has_predeclared_nine_unique_configurations() -> None:
    matrix = seed_matrix()

    assert len(matrix) == 9
    assert len({item.name for item in matrix}) == 9
    assert matrix[0].name == "reference"
    assert matrix[0].seed_tuple == (9101, 9101, 9101, 9101)
    assert sum(item.model_seed != 9101 for item in matrix) == 2
    assert sum(item.sampler_seed != 9101 for item in matrix) == 2
    assert sum(item.augmentation_seed != 9101 for item in matrix) == 2
    assert sum(item.negative_crop_seed != 9101 for item in matrix) == 2


@pytest.mark.parametrize(
    "alternates",
    [
        (9102,),
        (9102, 9103, 9104),
        (9102, 9102),
        (9101, 9102),
    ],
)
def test_seed_matrix_rejects_invalid_alternates(alternates: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="alternate"):
        seed_matrix(reference=9101, alternates=alternates)
