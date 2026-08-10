"""Summaries and pre-registered gates for the ASCR continuation premise audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


DEFAULT_GATE: dict[str, float] = {
    "active_correction_norm_epsilon": 1e-6,
    "minimum_active_sample_coverage": 0.90,
    "minimum_relative_loss_change": 1e-3,
    "minimum_absolute_loss_change": 1e-12,
    "minimum_opposite_sign_fraction": 0.10,
    "minimum_negative_gradient_cosine_fraction": 0.10,
    "minimum_repeatable_conflict_pareto_fraction": 0.10,
    "minimum_valid_probe_coverage": 0.90,
    "minimum_complete_probe_set_coverage": 0.90,
    "minimum_gradient_conflict_agreement": 0.80,
    "minimum_pareto_agreement": 0.80,
    "maximum_p95_effective_norm_relative_error": 0.01,
}


def _fraction(values: pd.Series) -> float:
    return float(values.astype(float).mean()) if len(values) else 0.0


def _mask_area(path: str | Path) -> int:
    with Image.open(Path(path)) as image:
        values = np.asarray(image.convert("L"), dtype=np.uint8)
    return int(np.count_nonzero(values > 0))


def _area_bin(area: int | float) -> str:
    if float(area) < 100.0:
        return "small_lt_100"
    if float(area) < 400.0:
        return "medium_100_399"
    return "large_ge_400"


def _attach_manifest(trace: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    required_trace = {"sample_id", "trace_type", "timestep"}
    required_manifest = {"sample_id", "mask_path"}
    if missing := required_trace - set(trace.columns):
        raise ValueError(f"continuation trace is missing columns: {sorted(missing)}")
    if missing := required_manifest - set(manifest.columns):
        raise ValueError(f"generation manifest is missing columns: {sorted(missing)}")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("generation manifest sample_id values must be unique")
    metadata = manifest.copy()
    metadata["lesion_area_pixels"] = metadata["mask_path"].map(_mask_area)
    metadata["lesion_area_bin"] = metadata["lesion_area_pixels"].map(_area_bin)
    keep = [
        column
        for column in (
            "sample_id",
            "pair_id",
            "carrier_residual_strength",
            "breast_density",
            "lesion_area_pixels",
            "lesion_area_bin",
        )
        if column in metadata.columns
    ]
    result = trace.merge(metadata[keep], on="sample_id", how="left", validate="many_to_one")
    if result["lesion_area_pixels"].isna().any():
        raise ValueError("some continuation rows do not match the generation manifest")
    return result


def _stratified_native(native: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for stratum, column in (
        ("timestep", "timestep"),
        ("carrier_strength", "carrier_residual_strength"),
        ("lesion_area", "lesion_area_bin"),
        ("density", "breast_density"),
    ):
        if column not in native.columns:
            continue
        for value, group in native.groupby(column, dropna=False):
            rows.append(
                {
                    "stratum": stratum,
                    "value": value,
                    "n": int(len(group)),
                    "opposite_sign_fraction": _fraction(group["opposite_sign"]),
                    "local_improved_fraction": _fraction(group["local_improved"]),
                    "global_improved_fraction": _fraction(group["global_improved"]),
                    "mean_delta_local": float(group["delta_local"].mean()),
                    "mean_delta_global": float(group["delta_global"].mean()),
                }
            )
    return pd.DataFrame(rows)


def _stratified_probe(probe: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for value, group in probe.groupby("timestep", dropna=False):
        valid = group[group["gradient_valid"].astype(bool)]
        rows.append(
            {
                "stratum": "timestep",
                "value": value,
                "n": int(len(group)),
                "valid_n": int(len(valid)),
                "negative_gradient_cosine_fraction": _fraction(
                    valid["gradient_cosine"] < 0.0
                ),
                "pareto_direction_fraction": _fraction(
                    valid["pareto_direction_exists"]
                ),
                "mean_gradient_cosine": (
                    float(valid["gradient_cosine"].mean()) if len(valid) else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_continuation_premise(
    trace: pd.DataFrame,
    manifest: pd.DataFrame,
    gate: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute the pre-registered premise metrics and an advance/kill decision."""
    thresholds = dict(DEFAULT_GATE)
    if gate:
        thresholds.update(
            {key: float(value) for key, value in gate.items() if key in thresholds}
        )
    data = _attach_manifest(trace, manifest)
    native = data[data["trace_type"].eq("continuation_native")].copy()
    probe = data[data["trace_type"].eq("continuation_probe")].copy()
    if native.empty or probe.empty:
        raise ValueError("trace must contain continuation_native and continuation_probe rows")

    finite_native_columns = [
        "delta_local",
        "delta_global",
        "requested_correction_norm",
        "effective_correction_norm",
    ]
    finite_probe_columns = [
        "gradient_cosine",
        "local_gradient_norm",
        "global_gradient_norm",
        "valid_probe_fraction",
        "maximum_effective_norm_relative_error",
    ]
    native_finite = np.isfinite(native[finite_native_columns].to_numpy(dtype=float)).all(axis=1)
    probe_finite = np.isfinite(probe[finite_probe_columns].to_numpy(dtype=float)).all(axis=1)
    epsilon = thresholds["active_correction_norm_epsilon"]
    active = native[native_finite & (native["requested_correction_norm"] > epsilon)].copy()
    relative_change = thresholds["minimum_relative_loss_change"]
    absolute_change = thresholds["minimum_absolute_loss_change"]
    local_changed = active["delta_local"].abs() > np.maximum(
        active["local_loss_zero"].abs() * relative_change, absolute_change
    )
    global_changed = active["delta_global"].abs() > np.maximum(
        active["global_loss_zero"].abs() * relative_change, absolute_change
    )
    active["local_improved"] = local_changed & active["delta_local"].lt(0.0)
    active["global_improved"] = global_changed & active["delta_global"].lt(0.0)
    active["local_worsened"] = local_changed & active["delta_local"].gt(0.0)
    active["global_worsened"] = global_changed & active["delta_global"].gt(0.0)
    active["opposite_sign"] = (
        local_changed
        & global_changed
        & active["delta_local"].mul(active["delta_global"]).lt(0.0)
    )
    probe_tangent_valid = probe["valid_probe_fraction"].astype(float).ge(1.0 - 1e-12)
    valid_probe_mask = probe_finite & probe["gradient_valid"].astype(bool) & probe_tangent_valid
    valid_probe = probe[valid_probe_mask].copy()

    expected_sets = int(probe["probe_set"].nunique())
    pair_keys = ["sample_id", "timestep"]
    set_groups = probe.groupby(pair_keys, sort=False)
    repeat_rows: list[dict[str, Any]] = []
    for key, group in set_groups:
        complete = group["probe_set"].nunique() == expected_sets and len(group) == expected_sets
        group_valid = bool(
            complete
            and np.isfinite(group[finite_probe_columns].to_numpy(dtype=float)).all()
            and group["gradient_valid"].astype(bool).all()
            and group["valid_probe_fraction"].astype(float).ge(1.0 - 1e-12).all()
        )
        negative = group["gradient_cosine"].to_numpy(dtype=float) < 0.0
        pareto = group["pareto_direction_exists"].astype(bool).to_numpy()
        repeat_rows.append(
            {
                "sample_id": key[0],
                "timestep": int(key[1]),
                "complete": complete,
                "valid": group_valid,
                "gradient_conflict_agreement": bool(group_valid and np.all(negative == negative[0])),
                "pareto_agreement": bool(group_valid and np.all(pareto == pareto[0])),
                "repeatable_conflict_pareto": bool(group_valid and negative.all() and pareto.all()),
            }
        )
    repeat = pd.DataFrame(repeat_rows)
    all_probe_pairs = probe[pair_keys].drop_duplicates()
    complete = repeat[repeat["complete"]]
    complete_valid = repeat[repeat["valid"]]

    metrics: dict[str, Any] = {
        "sample_count": int(manifest["sample_id"].nunique()),
        "native_rows": int(len(native)),
        "active_native_rows": int(len(active)),
        "probe_rows": int(len(probe)),
        "probe_pair_count": int(len(all_probe_pairs)),
        "native_finite_fraction": float(native_finite.mean()),
        "probe_finite_fraction": float(probe_finite.mean()),
        "active_correction_coverage": float(len(active) / len(native)),
        "active_sample_coverage": float(
            active["sample_id"].nunique() / manifest["sample_id"].nunique()
        ),
        "opposite_sign_fraction": _fraction(active["opposite_sign"]),
        "local_improved_global_worsened_fraction": _fraction(
            active["local_improved"] & active["global_worsened"]
        ),
        "global_improved_local_worsened_fraction": _fraction(
            active["global_improved"] & active["local_worsened"]
        ),
        "valid_probe_coverage": float(valid_probe_mask.mean()),
        "complete_probe_set_coverage": float(len(complete) / len(all_probe_pairs)),
        "negative_gradient_cosine_fraction": _fraction(valid_probe["gradient_cosine"] < 0.0),
        "pareto_direction_fraction": _fraction(valid_probe["pareto_direction_exists"]),
        "gradient_conflict_agreement": _fraction(
            complete_valid["gradient_conflict_agreement"]
        ),
        "pareto_agreement": _fraction(complete_valid["pareto_agreement"]),
        "repeatable_conflict_pareto_fraction": _fraction(
            complete_valid["repeatable_conflict_pareto"]
        ),
        "p95_effective_norm_relative_error": float(
            probe.loc[probe_finite, "maximum_effective_norm_relative_error"].quantile(0.95)
        ),
    }
    checks = {
        "finite_values": metrics["native_finite_fraction"] == 1.0
        and metrics["probe_finite_fraction"] == 1.0,
        "active_sample_coverage": metrics["active_sample_coverage"]
        >= thresholds["minimum_active_sample_coverage"],
        "opposite_sign_frequency": metrics["opposite_sign_fraction"]
        >= thresholds["minimum_opposite_sign_fraction"],
        "negative_gradient_cosine_frequency": metrics[
            "negative_gradient_cosine_fraction"
        ]
        >= thresholds["minimum_negative_gradient_cosine_fraction"],
        "repeatable_conflict_pareto_frequency": metrics[
            "repeatable_conflict_pareto_fraction"
        ]
        >= thresholds["minimum_repeatable_conflict_pareto_fraction"],
        "valid_probe_coverage": metrics["valid_probe_coverage"]
        >= thresholds["minimum_valid_probe_coverage"],
        "complete_probe_set_coverage": metrics["complete_probe_set_coverage"]
        >= thresholds["minimum_complete_probe_set_coverage"],
        "gradient_conflict_agreement": metrics["gradient_conflict_agreement"]
        >= thresholds["minimum_gradient_conflict_agreement"],
        "pareto_agreement": metrics["pareto_agreement"]
        >= thresholds["minimum_pareto_agreement"],
        "effective_norm_error": metrics["p95_effective_norm_relative_error"]
        <= thresholds["maximum_p95_effective_norm_relative_error"],
    }
    decision = "advance_to_new_idea_audit" if all(checks.values()) else "kill_joint_compatibility_direction"
    summary = {
        "protocol": "ascr_continuation_premise_v1",
        "decision": decision,
        "thresholds": thresholds,
        "metrics": metrics,
        "checks": checks,
    }
    return summary, _stratified_native(active), _stratified_probe(valid_probe)


def write_continuation_premise_report(
    generation_dir: Path,
    gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load one generation directory and write machine- and human-readable reports."""
    generation_dir = Path(generation_dir)
    trace_path = generation_dir / "continuation_diagnostic.csv"
    manifest_path = generation_dir / "manifest.csv"
    summary, native_strata, probe_strata = summarize_continuation_premise(
        pd.read_csv(trace_path), pd.read_csv(manifest_path), gate
    )
    report_dir = generation_dir / "premise_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    native_strata.to_csv(report_dir / "native_stratified.csv", index=False)
    probe_strata.to_csv(report_dir / "probe_stratified.csv", index=False)
    metrics = summary["metrics"]
    checks = summary["checks"]
    lines = [
        "# ASCR continuation premise diagnostic",
        "",
        f"Decision: **{summary['decision']}**",
        "",
        "## Core metrics",
        "",
        f"- Samples: {metrics['sample_count']}",
        f"- Active correction coverage: {metrics['active_correction_coverage']:.3f}",
        f"- Active sample coverage: {metrics['active_sample_coverage']:.3f}",
        f"- Opposite-sign Local/Global change: {metrics['opposite_sign_fraction']:.3f}",
        f"- Negative tangent-gradient cosine: {metrics['negative_gradient_cosine_fraction']:.3f}",
        f"- Repeatable conflict with Pareto direction: {metrics['repeatable_conflict_pareto_fraction']:.3f}",
        f"- Probe-set gradient-conflict agreement: {metrics['gradient_conflict_agreement']:.3f}",
        f"- Probe-set Pareto agreement: {metrics['pareto_agreement']:.3f}",
        f"- P95 effective-norm relative error: {metrics['p95_effective_norm_relative_error']:.6f}",
        "",
        "## Pre-registered checks",
        "",
        *[f"- {'PASS' if passed else 'FAIL'}: {name}" for name, passed in checks.items()],
        "",
        "Local continuation is evaluated by applying the Local model to the modified "
        "Global-state crop at t-1. It is a continuation-compatibility counterfactual, "
        "not a replay of the independently noised Local source trajectory.",
    ]
    (report_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
