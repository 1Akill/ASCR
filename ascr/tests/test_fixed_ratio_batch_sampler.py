from __future__ import annotations

import pytest

from scripts.train_downstream_patch_classifier import (
    DrawIndexedSampler,
    FixedRatioBatchSampler,
    SourceBalancedBatchSampler,
)


def test_draw_indexed_sampler_attaches_unique_reproducible_draw_ids() -> None:
    sampler = DrawIndexedSampler([5, 5, 3, 5])

    assert list(sampler) == [(5, 0), (5, 1), (3, 2), (5, 3)]
    assert len(sampler) == 4


@pytest.mark.parametrize(
    ("fraction", "ordinary_count", "hard_count"),
    [(0.0, 32, 0), (0.03125, 31, 1), (0.25, 24, 8), (0.5, 16, 16)],
)
def test_fixed_ratio_sampler_emits_exact_pool_allocations(
    fraction: float,
    ordinary_count: int,
    hard_count: int,
) -> None:
    positives = list(range(0, 10))
    ordinary = list(range(10, 20))
    hard = list(range(20, 30))
    sampler = FixedRatioBatchSampler(
        positives,
        ordinary,
        hard,
        batch_size=64,
        hard_fraction=fraction,
        steps=2,
        seed=9101,
    )

    batches = list(sampler)

    assert len(batches) == 2
    for batch in batches:
        assert len(batch) == 64
        assert sum(index in positives for index in batch) == 32
        assert sum(index in ordinary for index in batch) == ordinary_count
        assert sum(index in hard for index in batch) == hard_count


def test_fixed_ratio_sampler_is_deterministic_by_seed() -> None:
    kwargs = dict(
        positive_indices=list(range(10)),
        ordinary_negative_indices=list(range(10, 20)),
        hard_negative_indices=list(range(20, 30)),
        batch_size=64,
        hard_fraction=0.25,
        steps=3,
    )

    first = list(FixedRatioBatchSampler(seed=9101, **kwargs))
    repeated = list(FixedRatioBatchSampler(seed=9101, **kwargs))
    changed = list(FixedRatioBatchSampler(seed=9102, **kwargs))

    assert first == repeated
    assert first != changed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"positive_indices": []},
        {"ordinary_negative_indices": []},
        {"hard_negative_indices": [], "hard_fraction": 0.25},
        {"hard_fraction": 0.1},
        {"hard_fraction": -0.25},
        {"hard_fraction": 1.25},
        {"batch_size": 63},
    ],
)
def test_fixed_ratio_sampler_rejects_invalid_configuration(kwargs: dict[str, object]) -> None:
    defaults = dict(
        positive_indices=list(range(10)),
        ordinary_negative_indices=list(range(10, 20)),
        hard_negative_indices=list(range(20, 30)),
        batch_size=64,
        hard_fraction=0.25,
        steps=2,
        seed=9101,
    )
    defaults.update(kwargs)

    with pytest.raises(ValueError):
        FixedRatioBatchSampler(**defaults)


def test_source_balanced_sampler_emits_exact_sources_and_draw_indices() -> None:
    real = list(range(0, 10))
    synthetic = list(range(10, 20))
    negatives = list(range(20, 40))
    sampler = SourceBalancedBatchSampler(
        real,
        synthetic,
        negatives,
        batch_size=64,
        synthetic_positive_count=4,
        steps=2,
        seed=9101,
        include_draw_index=True,
    )

    batches = list(sampler)

    assert len(batches) == 2
    for step, batch in enumerate(batches):
        indices = [index for index, _ in batch]
        draws = [draw for _, draw in batch]
        assert len(batch) == 64
        assert sum(index in real for index in indices) == 28
        assert sum(index in synthetic for index in indices) == 4
        assert sum(index in negatives for index in indices) == 32
        assert draws == list(range(step * 64, (step + 1) * 64))


def test_source_balanced_sampler_is_seed_deterministic() -> None:
    kwargs = dict(
        real_positive_indices=list(range(0, 10)),
        synthetic_positive_indices=list(range(10, 20)),
        negative_indices=list(range(20, 40)),
        batch_size=64,
        synthetic_positive_count=4,
        steps=2,
        include_draw_index=True,
    )
    assert list(SourceBalancedBatchSampler(seed=1, **kwargs)) == list(
        SourceBalancedBatchSampler(seed=1, **kwargs)
    )
    assert list(SourceBalancedBatchSampler(seed=1, **kwargs)) != list(
        SourceBalancedBatchSampler(seed=2, **kwargs)
    )
