"""Controlled downstream-classifier seed instability diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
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


def factor_deltas(
    metrics: pd.DataFrame,
    matrix: pd.DataFrame,
    reference_name: str = "reference",
) -> pd.DataFrame:
    required_metrics = {"run_name", "group"}
    required_matrix = {"run_name", "name", "factor", "level"}
    if missing := required_metrics - set(metrics.columns):
        raise ValueError(f"metrics missing columns: {sorted(missing)}")
    if missing := required_matrix - set(matrix.columns):
        raise ValueError(f"matrix missing columns: {sorted(missing)}")
    if matrix["run_name"].duplicated().any():
        raise ValueError("matrix contains duplicate run_name values")
    unknown = set(metrics["run_name"]) - set(matrix["run_name"])
    if unknown:
        raise ValueError(f"metrics contain runs absent from matrix: {sorted(unknown)}")
    joined = metrics.merge(matrix[list(required_matrix)], on="run_name", validate="many_to_one")
    expected_groups = {"ascr", "simple_insert"}
    observed_pairs = joined.groupby("run_name")["group"].agg(set)
    bad_pairs = observed_pairs[observed_pairs != expected_groups]
    if not bad_pairs.empty:
        raise ValueError(f"missing method pairs: {bad_pairs.index.tolist()}")
    numeric = [
        column
        for column in metrics.select_dtypes(include=np.number).columns
        if column not in {"seed"}
    ]
    if not numeric:
        raise ValueError("metrics contain no numeric measurement columns")
    long = joined.melt(
        id_vars=["run_name", "group", "name", "factor", "level"],
        value_vars=numeric,
        var_name="metric",
        value_name="value",
    )
    references = long[long["name"] == reference_name][["group", "metric", "value"]]
    if references.duplicated(["group", "metric"]).any() or set(references["group"]) != expected_groups:
        raise ValueError("reference must contain exactly one row per method and metric")
    references = references.rename(columns={"value": "reference_value"})
    result = long[long["name"] != reference_name].merge(
        references,
        on=["group", "metric"],
        validate="many_to_one",
    )
    result["delta_from_reference"] = result["value"] - result["reference_value"]
    paired = result.pivot(
        index=["run_name", "name", "factor", "level", "metric"],
        columns="group",
        values="delta_from_reference",
    )
    paired["method_specific_delta"] = paired["ascr"] - paired["simple_insert"]
    method_specific = paired["method_specific_delta"].rename("method_specific_delta").reset_index()
    result = result.merge(
        method_specific,
        on=["run_name", "name", "factor", "level", "metric"],
        validate="many_to_one",
    )
    return result.rename(columns={"name": "configuration"}).reset_index(drop=True)


def patient_bootstrap(
    frame: pd.DataFrame,
    value_column: str,
    statistic: Callable[[pd.DataFrame], float],
    *,
    samples: int = 2000,
    seed: int = 20260711,
) -> tuple[float, float, float]:
    if "patient_id" not in frame or value_column not in frame:
        raise ValueError("patient_id and value column are required")
    valid = frame["patient_id"].notna() & frame["patient_id"].astype(str).str.strip().ne("")
    if not bool(valid.all()):
        raise ValueError("patient_id values must be non-empty")
    if samples <= 0:
        raise ValueError("samples must be positive")
    patients = frame["patient_id"].astype(str).unique()
    estimate = float(statistic(frame.copy()))
    rng = np.random.default_rng(seed)
    replicates: list[float] = []
    for _ in range(samples):
        draw = rng.choice(patients, size=len(patients), replace=True)
        pieces = []
        for draw_index, patient_id in enumerate(draw):
            piece = frame[frame["patient_id"].astype(str) == patient_id].copy()
            piece["patient_id"] = f"{patient_id}::bootstrap-{draw_index}"
            pieces.append(piece)
        replicates.append(float(statistic(pd.concat(pieces, ignore_index=True))))
    lower, upper = np.percentile(np.asarray(replicates), [2.5, 97.5])
    return estimate, float(lower), float(upper)


def patient_mean_bootstrap(
    frame: pd.DataFrame,
    value_column: str,
    *,
    samples: int = 2000,
    seed: int = 20260711,
) -> tuple[float, float, float]:
    if "patient_id" not in frame or value_column not in frame:
        raise ValueError("patient_id and value column are required")
    valid = frame["patient_id"].notna() & frame["patient_id"].astype(str).str.strip().ne("")
    if not bool(valid.all()):
        raise ValueError("patient_id values must be non-empty")
    if samples <= 0:
        raise ValueError("samples must be positive")
    grouped = frame.groupby(frame["patient_id"].astype(str), sort=False)[value_column].agg(["sum", "count"])
    sums = grouped["sum"].to_numpy(dtype=np.float64)
    counts = grouped["count"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(grouped), size=(samples, len(grouped)))
    replicates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lower, upper = np.percentile(replicates, [2.5, 97.5])
    return float(frame[value_column].mean()), float(lower), float(upper)
