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


class StrengthPhaseBatchSampler:
    """SPACR: strength-paced augmentation curriculum sampler.

    Splits ``steps`` into consecutive phases. In each phase, synthetic
    positives are drawn only from the synthetic-pool subset whose
    ``strength_component`` is listed for that phase. Real positives and
    negatives are always drawn from their full pools, exactly matching the
    fixed-ratio protocol of :class:`SourceBalancedBatchSampler`.

    ``phase_components`` maps phase index -> tuple of allowed components.
    Synthetic records with ``strength_component=None`` are never drawn
    (they carry no strength label and would break the pre-registered
    schedule).  Phases are contiguous and non-overlapping in step space:
    phase *p* covers ``[start[p], start[p+1])`` where boundaries are
    ``linspace(0, steps, len(phase_components)+1)`` rounded to ints.
    """

    def __init__(
        self,
        real_positive_indices: list[int],
        synthetic_positive_indices: list[int],
        synthetic_components: dict[int, int | None],
        negative_indices: list[int],
        *,
        phase_components: dict[int, tuple[int, ...]],
        batch_size: int,
        synthetic_positive_count: int,
        steps: int,
        seed: int,
    ) -> None:
        if not real_positive_indices or not negative_indices:
            raise ValueError("real-positive and negative pools must be non-empty")
        if not synthetic_positive_indices:
            raise ValueError("synthetic-positive pool must be non-empty")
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
        if not phase_components:
            raise ValueError("phase_components must be non-empty")
        for phase, comps in phase_components.items():
            if not comps:
                raise ValueError(f"phase {phase} has an empty component list")
            missing = [c for c in comps
                       if c not in synthetic_components.values()]
            if missing:
                raise ValueError(
                    f"phase {phase} lists components {missing} that are absent "
                    "from the synthetic pool"
                )
        self.real_positive_indices = list(real_positive_indices)
        self.synthetic_positive_indices = list(synthetic_positive_indices)
        self.synthetic_components = dict(synthetic_components)
        self.negative_indices = list(negative_indices)
        self.phase_components = {
            int(phase): tuple(comps)
            for phase, comps in phase_components.items()
        }
        self.batch_size = int(batch_size)
        self.synthetic_positive_count = synthetic_count
        self.real_positive_count = positive_count - synthetic_count
        self.negative_count = positive_count
        self.steps = int(steps)
        self.seed = int(seed)
        # Pre-compute per-phase synthetic sub-pools (indices into the full
        # synthetic_positive_indices list).
        phase_count = len(self.phase_components)
        boundaries = [
            int(round(step * self.steps / phase_count))
            for step in range(phase_count + 1)
        ]
        self._phase_boundaries = boundaries
        self._phase_pools: dict[int, list[int]] = {}
        for phase, comps in self.phase_components.items():
            allowed = set(comps)
            pool = [
                record_index
                for record_index in self.synthetic_positive_indices
                if self.synthetic_components.get(record_index) in allowed
            ]
            if not pool:
                raise ValueError(
                    f"phase {phase} component pool is empty after filtering"
                )
            self._phase_pools[phase] = pool

    def __len__(self) -> int:
        return self.steps

    @staticmethod
    def _draw(pool: list[int], count: int, generator) -> list[int]:
        if count == 0:
            return []
        positions = torch.randint(len(pool), (count,), generator=generator).tolist()
        return [pool[position] for position in positions]

    def __iter__(self):
        generators = [
            torch.Generator().manual_seed(self.seed + offset)
            for offset in range(4)
        ]
        phase_count = len(self.phase_components)
        for step in range(self.steps):
            phase = min(step * phase_count // self.steps, phase_count - 1)
            synth_pool = self._phase_pools[phase]
            batch = [
                *self._draw(
                    self.real_positive_indices,
                    self.real_positive_count,
                    generators[0],
                ),
                *self._draw(
                    synth_pool,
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
            yield [batch[index] for index in permutation]


class MorphRebalanceBatchSampler:
    """Candidate B: morphology-frequency-rebalanced synthetic sampling.

    Identical fixed-ratio protocol to SourceBalancedBatchSampler, except
    synthetic positives are drawn with per-record weights derived from
    calc_type, so the synthetic-positive morphology frequency matches the
    real training distribution (PLEOMORPHIC weighted up, AMORPHOUS down).
    """

    def __init__(
        self,
        real_positive_indices: list[int],
        synthetic_positive_indices: list[int],
        synthetic_calc_types: dict[int, str | None],
        negative_indices: list[int],
        *,
        morphology_weights: dict[str, float],
        batch_size: int,
        synthetic_positive_count: int,
        steps: int,
        seed: int,
    ) -> None:
        if not real_positive_indices or not negative_indices:
            raise ValueError("real-positive and negative pools must be non-empty")
        if not synthetic_positive_indices:
            raise ValueError("synthetic-positive pool must be non-empty")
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
        if not morphology_weights:
            raise ValueError("morphology_weights must be non-empty")
        self.real_positive_indices = list(real_positive_indices)
        self.synthetic_positive_indices = list(synthetic_positive_indices)
        self.synthetic_calc_types = dict(synthetic_calc_types)
        self.negative_indices = list(negative_indices)
        self.morphology_weights = dict(morphology_weights)
        self.batch_size = int(batch_size)
        self.synthetic_positive_count = synthetic_count
        self.real_positive_count = positive_count - synthetic_count
        self.negative_count = positive_count
        self.steps = int(steps)
        self.seed = int(seed)
        # record-level weights (primary morphology -> weight; unknown -> mean)
        rec_weights = []
        for idx in self.synthetic_positive_indices:
            ct = self.synthetic_calc_types.get(idx)
            morph = str(ct).split("-")[0] if ct else None
            w = self.morphology_weights.get(morph)
            if w is None or w <= 0:
                w = 1.0
            rec_weights.append(float(w))
        self._rec_weights = torch.tensor(rec_weights, dtype=torch.float32)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        generators = [
            torch.Generator().manual_seed(self.seed + offset)
            for offset in range(4)
        ]
        for _ in range(self.steps):
            syn = []
            if self.synthetic_positive_count > 0:
                positions = torch.multinomial(
                    self._rec_weights,
                    self.synthetic_positive_count,
                    replacement=True,
                    generator=generators[1],
                ).tolist()
                syn = [self.synthetic_positive_indices[p] for p in positions]
            batch = [
                *self._draw(self.real_positive_indices, self.real_positive_count, generators[0]),
                *syn,
                *self._draw(self.negative_indices, self.negative_count, generators[2]),
            ]
            permutation = torch.randperm(len(batch), generator=generators[3]).tolist()
            yield [batch[index] for index in permutation]

    @staticmethod
    def _draw(pool: list[int], count: int, generator) -> list[int]:
        if count == 0:
            return []
        positions = torch.randint(len(pool), (count,), generator=generator).tolist()
        return [pool[position] for position in positions]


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
        hard_negative_indices: list[int] | None = None,
        hard_negative_fraction: float = 0.0,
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
        hard_indices = list(hard_negative_indices or [])
        if not 0.0 <= hard_negative_fraction <= 1.0:
            raise ValueError("hard_negative_fraction must be between 0 and 1")
        if hard_negative_fraction > 0 and not hard_indices:
            raise ValueError(
                "positive hard_negative_fraction requires a hard-negative pool"
            )
        hard_count = int(positive_count * hard_negative_fraction)
        if hard_negative_fraction > 0 and not float(positive_count * hard_negative_fraction).is_integer():
            raise ValueError(
                "batch size cannot express the requested hard-negative fraction"
            )
        pools = [
            set(real_positive_indices),
            set(synthetic_positive_indices),
            set(negative_indices),
            set(hard_indices),
        ]
        if pools[0] & pools[1] or pools[0] & pools[2] or pools[1] & pools[2]:
            raise ValueError("sampler index pools must not overlap")
        if pools[3] & pools[2]:
            raise ValueError("ordinary and hard-negative index pools must not overlap")
        if pools[3] & pools[0] or pools[3] & pools[1]:
            raise ValueError("hard-negative indices must not overlap positive pools")
        self.real_positive_indices = list(real_positive_indices)
        self.synthetic_positive_indices = list(synthetic_positive_indices)
        self.negative_indices = list(negative_indices)
        self.hard_negative_indices = hard_indices
        self.batch_size = int(batch_size)
        self.synthetic_positive_count = synthetic_count
        self.real_positive_count = positive_count - synthetic_count
        self.negative_count = positive_count - hard_count
        self.hard_negative_count = hard_count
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
                *self._draw(
                    self.hard_negative_indices,
                    self.hard_negative_count,
                    generators[3],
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
