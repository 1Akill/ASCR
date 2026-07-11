"""Controlled downstream-classifier seed instability diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class SeedConfiguration:
    name: str
    factor: str
    level: int
    model_seed: int
    sampler_seed: int
    augmentation_seed: int
    negative_crop_seed: int

    @property
    def seed_tuple(self) -> tuple[int, int, int, int]:
        return (
            self.model_seed,
            self.sampler_seed,
            self.augmentation_seed,
            self.negative_crop_seed,
        )


def seed_matrix(
    reference: int = 9101,
    alternates: tuple[int, ...] = (9102, 9103),
) -> list[SeedConfiguration]:
    if len(alternates) != 2 or len(set(alternates)) != 2 or reference in alternates:
        raise ValueError(
            f"alternate seeds must contain exactly two unique values different from reference: {alternates}"
        )
    base = {
        "model_seed": reference,
        "sampler_seed": reference,
        "augmentation_seed": reference,
        "negative_crop_seed": reference,
    }
    configurations = [
        SeedConfiguration(
            name="reference",
            factor="reference",
            level=reference,
            **base,
        )
    ]
    factors = (
        ("model", "model_seed"),
        ("sampler", "sampler_seed"),
        ("augmentation", "augmentation_seed"),
        ("crop", "negative_crop_seed"),
    )
    for factor, field in factors:
        for level in alternates:
            seeds = {**base, field: level}
            configurations.append(
                SeedConfiguration(
                    name=f"{factor}-{level}",
                    factor=factor,
                    level=level,
                    **seeds,
                )
            )
    return configurations


def configuration_frame(configurations: list[SeedConfiguration]) -> pd.DataFrame:
    return pd.DataFrame([asdict(item) for item in configurations])
