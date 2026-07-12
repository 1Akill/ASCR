"""Batch samplers for controlled downstream detector experiments."""

from __future__ import annotations

import torch


class FixedRatioBatchSampler:
    def __init__(self, positive_indices: list[int], ordinary_negative_indices: list[int],
        hard_negative_indices: list[int], *, batch_size: int, hard_fraction: float,
        steps: int, seed: int) -> None:
        if not positive_indices or not ordinary_negative_indices:
            raise ValueError("positive and ordinary-negative pools must be non-empty")
        if hard_fraction not in {0.0, 0.25, 0.5}:
            raise ValueError("hard_fraction must be one of 0, 0.25, or 0.5")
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
