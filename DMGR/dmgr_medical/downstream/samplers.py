"""Batch samplers for controlled downstream detector experiments."""

from __future__ import annotations

import torch


class DrawIndexedSampler:
    """Attach a monotonic draw id to indices from an ordinary sampler."""

    def __init__(self, sampler) -> None:
        self.sampler = sampler

    def __len__(self) -> int:
        return len(self.sampler)

    def __iter__(self):
        for draw_index, record_index in enumerate(self.sampler):
            yield int(record_index), draw_index


class FixedRatioBatchSampler:
    def __init__(self, positive_indices: list[int], ordinary_negative_indices: list[int],
        hard_negative_indices: list[int], *, batch_size: int, hard_fraction: float,
        steps: int, seed: int) -> None:
        if not positive_indices or not ordinary_negative_indices:
            raise ValueError("positive and ordinary-negative pools must be non-empty")
        if not 0.0 <= hard_fraction <= 1.0:
            raise ValueError("hard_fraction must be between 0 and 1")
        if hard_fraction > 0 and not hard_negative_indices:
            raise ValueError("positive hard_fraction requires a non-empty hard-negative pool")
        if batch_size <= 0 or batch_size % 2:
            raise ValueError("batch_size must be a positive even number")
        if steps <= 0:
            raise ValueError("steps must be positive")
        negative_count = batch_size // 2
        hard_count = negative_count * hard_fraction
        if not float(hard_count).is_integer():
            raise ValueError("batch size cannot express the requested hard-negative fraction")
        pools = [set(positive_indices), set(ordinary_negative_indices), set(hard_negative_indices)]
        if pools[0] & pools[1] or pools[0] & pools[2] or pools[1] & pools[2]:
            raise ValueError("sampler index pools must not overlap")
        self.positive_indices = list(positive_indices)
        self.ordinary_negative_indices = list(ordinary_negative_indices)
        self.hard_negative_indices = list(hard_negative_indices)
        self.batch_size, self.hard_count = int(batch_size), int(hard_count)
        self.ordinary_count = negative_count - self.hard_count
        self.positive_count, self.steps, self.seed = batch_size // 2, int(steps), int(seed)

    def __len__(self) -> int:
        return self.steps

    @staticmethod
    def _draw(pool: list[int], count: int, generator: torch.Generator) -> list[int]:
        if count == 0:
            return []
        return [pool[position] for position in torch.randint(len(pool), (count,), generator=generator).tolist()]

    def __iter__(self):
        generators = [torch.Generator().manual_seed(self.seed + offset) for offset in range(4)]
        for _ in range(self.steps):
            batch = [
                *self._draw(self.positive_indices, self.positive_count, generators[0]),
                *self._draw(self.ordinary_negative_indices, self.ordinary_count, generators[1]),
                *self._draw(self.hard_negative_indices, self.hard_count, generators[2]),
            ]
            permutation = torch.randperm(len(batch), generator=generators[3]).tolist()
            yield [batch[index] for index in permutation]


class SourceBalancedBatchSampler:
    """Emit exact negative/real-positive/synthetic-positive batch allocations."""

    def __init__(
        self,
        real_positive_indices: list[int],
        synthetic_positive_indices: list[int],
        negative_indices: list[int],
        *,
        batch_size: int,
        synthetic_positive_count: int,
        steps: int,
        seed: int,
        include_draw_index: bool = False,
    ) -> None:
        if not real_positive_indices or not negative_indices:
            raise ValueError("real-positive and negative pools must be non-empty")
        if batch_size <= 0 or batch_size % 2:
            raise ValueError("batch_size must be a positive even number")
        if steps <= 0:
            raise ValueError("steps must be positive")
        positive_count = batch_size // 2
        synthetic_count = int(synthetic_positive_count)
        if not 0 <= synthetic_count <= positive_count:
            raise ValueError(
                "synthetic_positive_count must be between zero and half the batch"
            )
        if synthetic_count > 0 and not synthetic_positive_indices:
            raise ValueError(
                "positive synthetic_positive_count requires a synthetic-positive pool"
            )
        pools = [
            set(real_positive_indices),
            set(synthetic_positive_indices),
            set(negative_indices),
        ]
        if pools[0] & pools[1] or pools[0] & pools[2] or pools[1] & pools[2]:
            raise ValueError("sampler index pools must not overlap")
        self.real_positive_indices = list(real_positive_indices)
        self.synthetic_positive_indices = list(synthetic_positive_indices)
        self.negative_indices = list(negative_indices)
        self.batch_size = int(batch_size)
        self.synthetic_positive_count = synthetic_count
        self.real_positive_count = positive_count - synthetic_count
        self.negative_count = positive_count
        self.steps = int(steps)
        self.seed = int(seed)
        self.include_draw_index = bool(include_draw_index)

    def __len__(self) -> int:
        return self.steps

    @staticmethod
    def _draw(pool: list[int], count: int, generator: torch.Generator) -> list[int]:
        if count == 0:
            return []
        positions = torch.randint(len(pool), (count,), generator=generator).tolist()
        return [pool[position] for position in positions]

    def __iter__(self):
        generators = [torch.Generator().manual_seed(self.seed + offset) for offset in range(4)]
        for step in range(self.steps):
            batch = [
                *self._draw(
                    self.real_positive_indices,
                    self.real_positive_count,
                    generators[0],
                ),
                *self._draw(
                    self.synthetic_positive_indices,
                    self.synthetic_positive_count,
                    generators[1],
                ),
                *self._draw(
                    self.negative_indices,
                    self.negative_count,
                    generators[2],
                ),
            ]
            permutation = torch.randperm(len(batch), generator=generators[3]).tolist()
            ordered = [batch[index] for index in permutation]
            if self.include_draw_index:
                draw_start = step * self.batch_size
                yield [
                    (record_index, draw_start + draw_offset)
                    for draw_offset, record_index in enumerate(ordered)
                ]
            else:
                yield ordered
