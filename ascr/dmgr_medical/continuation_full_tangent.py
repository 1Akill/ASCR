"""Basis-invariant reporting for the complete ASCR continuation tangent space."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dmgr_medical.continuation_premise import _attach_manifest, _fraction


DEFAULT_FULL_TANGENT_GATE: dict[str, float] = {
    "active_correction_norm_epsilon": 1e-6,
    "minimum_relative_loss_change": 1e-3,
    "minimum_absolute_loss_change": 1e-12,
    "minimum_active_sample_coverage": 0.90,
    "minimum_tangent_eligible_samples": 8.0,
    "minimum_valid_eligible_row_coverage": 0.90,
    "minimum_opposite_sign_fraction": 0.10,
    "minimum_negative_gradient_cosine_fraction": 0.10,
    "minimum_pareto_direction_fraction": 0.10,
    "minimum_supported_timesteps": 3.0,
    "maximum_p95_effective_norm_relative_error": 0.01,
    "maximum_p95_correction_outside_support_fraction": 1e-6,
}


def summarize_full_tangent(
    trace: pd.DataFrame,
    manifest: pd.DataFrame,
    gate: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    thresholds = dict(DEFAULT_FULL_TANGENT_GATE)
    if gate:
        thresholds.update(
            {key: float(value) for key, value in gate.items() if key in thresholds}
        )
    data = _attach_manifest(trace, manifest)
    native = data[data.trace_type.eq("continuation_native")].copy()
    tangent = data[data.trace_type.eq("continuation_full_basis")].copy()
    if native.empty or tangent.empty:
        raise ValueError("trace must contain native and full-basis continuation rows")

    native_columns = [
        "local_loss_zero",
        "global_loss_zero",
        "delta_local",
        "delta_global",
        "requested_correction_norm",
        "effective_correction_norm",
    ]
    tangent_columns = [
        "support_dimension",
        "tangent_dimension",
        "gradient_cosine",
        "local_gradient_norm",
        "global_gradient_norm",
        "maximum_effective_norm_relative_error",
        "correction_outside_support_fraction",
    ]
    native_finite = np.isfinite(native[native_columns].to_numpy(float)).all(axis=1)
    tangent_finite = np.isfinite(tangent[tangent_columns].to_numpy(float)).all(axis=1)
    active = native[
        native_finite
        & native.requested_correction_norm.gt(
            thresholds["active_correction_norm_epsilon"]
        )
    ].copy()
    relative = thresholds["minimum_relative_loss_change"]
    absolute = thresholds["minimum_absolute_loss_change"]
    local_changed = active.delta_local.abs() > np.maximum(
        active.local_loss_zero.abs() * relative, absolute
    )
    global_changed = active.delta_global.abs() > np.maximum(
        active.global_loss_zero.abs() * relative, absolute
    )
    active["opposite_sign"] = (
        local_changed
        & global_changed
        & active.delta_local.mul(active.delta_global).lt(0.0)
    )

    eligible_mask = tangent.tangent_dimension.astype(float).gt(0.0)
    eligible = tangent[eligible_mask].copy()
    valid_mask = (
        tangent_finite
        & eligible_mask
        & tangent.gradient_valid.astype(bool)
    )
    valid = tangent[valid_mask].copy()
    eligible_samples = int(eligible.sample_id.nunique())
    timestep_rows: list[dict[str, Any]] = []
    for timestep, group in tangent.groupby("timestep", sort=True):
        group_eligible = group[group.tangent_dimension.gt(0)]
        group_valid = group_eligible[group_eligible.gradient_valid.astype(bool)]
        timestep_rows.append(
            {
                "timestep": int(timestep),
                "eligible_rows": int(len(group_eligible)),
                "valid_rows": int(len(group_valid)),
                "valid_coverage": (
                    float(len(group_valid) / len(group_eligible))
                    if len(group_eligible)
                    else 0.0
                ),
                "negative_gradient_cosine_fraction": _fraction(
                    group_valid.gradient_cosine.lt(0.0)
                ),
                "pareto_direction_fraction": _fraction(
                    group_valid.pareto_direction_exists
                ),
                "mean_gradient_cosine": (
                    float(group_valid.gradient_cosine.mean()) if len(group_valid) else 0.0
                ),
            }
        )
    by_timestep = pd.DataFrame(timestep_rows)
    supported_timesteps = int(
        by_timestep.negative_gradient_cosine_fraction.ge(
            thresholds["minimum_negative_gradient_cosine_fraction"]
        ).sum()
    )
    eligible_finite = tangent_finite & eligible_mask
    metrics = {
        "sample_count": int(manifest.sample_id.nunique()),
        "native_rows": int(len(native)),
        "active_native_rows": int(len(active)),
        "active_sample_coverage": float(
            active.sample_id.nunique() / manifest.sample_id.nunique()
        ),
        "opposite_sign_fraction": _fraction(active.opposite_sign),
        "full_basis_rows": int(len(tangent)),
        "tangent_eligible_samples": eligible_samples,
        "tangent_ineligible_samples": int(
            manifest.sample_id.nunique() - eligible_samples
        ),
        "eligible_rows": int(eligible_mask.sum()),
        "valid_eligible_row_coverage": (
            float(valid_mask.sum() / eligible_mask.sum()) if eligible_mask.any() else 0.0
        ),
        "negative_gradient_cosine_fraction": _fraction(valid.gradient_cosine.lt(0.0)),
        "pareto_direction_fraction": _fraction(valid.pareto_direction_exists),
        "supported_timesteps": supported_timesteps,
        "p95_effective_norm_relative_error": (
            float(
                tangent.loc[
                    eligible_finite, "maximum_effective_norm_relative_error"
                ].quantile(0.95)
            )
            if eligible_finite.any()
            else 0.0
        ),
        "p95_correction_outside_support_fraction": (
            float(
                tangent.loc[
                    eligible_finite, "correction_outside_support_fraction"
                ].quantile(0.95)
            )
            if eligible_finite.any()
            else 0.0
        ),
        "native_finite_fraction": float(native_finite.mean()),
        "tangent_finite_fraction": float(tangent_finite.mean()),
    }
    checks = {
        "finite_values": metrics["native_finite_fraction"] == 1.0
        and metrics["tangent_finite_fraction"] == 1.0,
        "active_sample_coverage": metrics["active_sample_coverage"]
        >= thresholds["minimum_active_sample_coverage"],
        "tangent_eligible_samples": metrics["tangent_eligible_samples"]
        >= thresholds["minimum_tangent_eligible_samples"],
        "valid_eligible_row_coverage": metrics["valid_eligible_row_coverage"]
        >= thresholds["minimum_valid_eligible_row_coverage"],
        "opposite_sign_frequency": metrics["opposite_sign_fraction"]
        >= thresholds["minimum_opposite_sign_fraction"],
        "negative_gradient_cosine_frequency": metrics[
            "negative_gradient_cosine_fraction"
        ]
        >= thresholds["minimum_negative_gradient_cosine_fraction"],
        "pareto_direction_frequency": metrics["pareto_direction_fraction"]
        >= thresholds["minimum_pareto_direction_fraction"],
        "timestep_support": metrics["supported_timesteps"]
        >= thresholds["minimum_supported_timesteps"],
        "effective_norm_error": metrics["p95_effective_norm_relative_error"]
        <= thresholds["maximum_p95_effective_norm_relative_error"],
        "correction_support_identity": metrics[
            "p95_correction_outside_support_fraction"
        ]
        <= thresholds["maximum_p95_correction_outside_support_fraction"],
    }
    decision = (
        "advance_to_new_idea_audit"
        if all(checks.values())
        else "kill_basis_invariant_compatibility_direction"
    )
    by_sample = tangent.groupby("sample_id", as_index=False).agg(
        support_dimension=("support_dimension", "first"),
        tangent_dimension=("tangent_dimension", "first"),
        valid_rows=("gradient_valid", "sum"),
        total_rows=("gradient_valid", "size"),
        mean_gradient_cosine=("gradient_cosine", "mean"),
    )
    return {
        "protocol": "ascr_continuation_full_tangent_v2",
        "decision": decision,
        "thresholds": thresholds,
        "metrics": metrics,
        "checks": checks,
    }, by_timestep, by_sample


def write_full_tangent_report(
    generation_dir: Path,
    gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    generation_dir = Path(generation_dir)
    summary, by_timestep, by_sample = summarize_full_tangent(
        pd.read_csv(generation_dir / "continuation_diagnostic.csv"),
        pd.read_csv(generation_dir / "manifest.csv"),
        gate,
    )
    report_dir = generation_dir / "full_tangent_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    by_timestep.to_csv(report_dir / "by_timestep.csv", index=False)
    by_sample.to_csv(report_dir / "by_sample.csv", index=False)
    metrics = summary["metrics"]
    lines = [
        "# ASCR complete-tangent continuation audit",
        "",
        f"Decision: **{summary['decision']}**",
        "",
        f"- Tangent-eligible samples: {metrics['tangent_eligible_samples']}/{metrics['sample_count']}",
        f"- Valid eligible rows: {metrics['valid_eligible_row_coverage']:.3f}",
        f"- Negative full-space gradient cosine: {metrics['negative_gradient_cosine_fraction']:.3f}",
        f"- Pareto direction: {metrics['pareto_direction_fraction']:.3f}",
        f"- Supported timesteps: {metrics['supported_timesteps']}",
        f"- P95 norm error: {metrics['p95_effective_norm_relative_error']:.8f}",
        "",
        *[
            f"- {'PASS' if passed else 'FAIL'}: {name}"
            for name, passed in summary["checks"].items()
        ],
    ]
    (report_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
