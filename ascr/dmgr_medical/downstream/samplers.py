"""Source-balanced sampler for frozen detector training."""

from __future__ import annotations

import torch


class SourceBalancedBatchSampler:
    """Emit fixed real-positive, synthetic-positive and negative allocations."""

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
    ) -> None:
        if not real_positive_indices or not synthetic_positive_indices or not negative_indices:
            raise ValueError("all three sampler pools must be non-empty")
        if batch_size <= 0 or batch_size % 2:
            raise ValueError("batch_size must be a positive even number")
        positive_count = batch_size // 2
        if not 0 <= synthetic_positive_count <= positive_count:
            raise ValueError("invalid synthetic-positive count")
        self.real_positive_indices = list(real_positive_indices)
        self.synthetic_positive_indices = list(synthetic_positive_indices)
        self.negative_indices = list(negative_indices)
        self.batch_size = int(batch_size)
        self.synthetic_positive_count = int(synthetic_positive_count)
        self.real_positive_count = positive_count - self.synthetic_positive_count
        self.negative_count = positive_count
        self.steps = int(steps)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.steps

    @staticmethod
    def _draw(
        pool: list[int], count: int, generator: torch.Generator
    ) -> list[int]:
        positions = torch.randint(len(pool), (count,), generator=generator).tolist()
        return [pool[position] for position in positions]

    def __iter__(self):
        generators = [
            torch.Generator().manual_seed(self.seed + offset)
            for offset in range(4)
        ]
        for _ in range(self.steps):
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
                    self.negative_indices, self.negative_count, generators[2]
                ),
            ]
            permutation = torch.randperm(
                len(batch), generator=generators[3]
            ).tolist()
            yield [batch[index] for index in permutation]
