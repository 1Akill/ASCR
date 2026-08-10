"""Read-only reporting for rejected-row reverse tangent audits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_REVERSE_GATE: dict[str, float] = {
    "minimum_reverse_eligible_rows": 100.0,
    "minimum_reverse_rescue_fraction": 0.20,
    "minimum_rescued_source_windows": 2.0,
    "maximum_p95_reverse_norm_relative_error": 1e-5,
}


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_reverse_audit(
    trace: pd.DataFrame,
    candidate_manifest: pd.DataFrame,
    parent_manifest: pd.DataFrame,
    gate: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    thresholds = dict(DEFAULT_REVERSE_GATE)
    if gate:
        thresholds.update(
            {key: float(value) for key, value in gate.items() if key in thresholds}
        )
    audit = trace[
        trace.trace_type.eq("continuation_transport_reverse_audit")
    ].copy()
    if audit.empty:
        raise ValueError("trace contains no reverse audit rows")
    eligible = audit[audit.reverse_audit_eligible.astype(bool)].copy()
    rescued = eligible[eligible.reverse_audit_rescued.astype(bool)].copy()
    finite_columns = [
        "reverse_applied_angle",
        "reverse_norm_relative_error",
        "native_local_loss",
        "reverse_local_loss",
        "native_global_loss",
        "reverse_global_loss",
    ]
    finite = bool(np.isfinite(eligible[finite_columns].to_numpy(float)).all())

    parent_paths = parent_manifest.set_index("sample_id").image_path.to_dict()
    identity_rows = []
    for row in candidate_manifest.to_dict("records"):
        sample_id = str(row["sample_id"])
        if sample_id not in parent_paths:
            raise ValueError(f"parent manifest lacks {sample_id}")
        candidate_sha = _sha(row["image_path"])
        parent_sha = _sha(parent_paths[sample_id])
        identity_rows.append(
            {
                "sample_id": sample_id,
                "candidate_sha256": candidate_sha,
                "parent_sha256": parent_sha,
                "exact_uint8_identity": candidate_sha == parent_sha,
            }
        )
    by_sample = pd.DataFrame(identity_rows)
    metrics = {
        "sample_count": int(len(by_sample)),
        "exact_parent_identity_fraction": float(by_sample.exact_uint8_identity.mean()),
        "reverse_eligible_rows": int(len(eligible)),
        "reverse_rescued_rows": int(len(rescued)),
        "reverse_rescue_fraction": (
            float(len(rescued) / len(eligible)) if len(eligible) else 0.0
        ),
        "rescued_source_windows": int(
            rescued.transport_source_timestep.astype(int).nunique()
        ),
        "p95_reverse_norm_relative_error": (
            float(eligible.reverse_norm_relative_error.quantile(0.95))
            if len(eligible)
            else float("inf")
        ),
        "finite_values": finite,
    }
    checks = {
        "finite_values": metrics["finite_values"],
        "exact_parent_identity": metrics["exact_parent_identity_fraction"] == 1.0,
        "reverse_eligible_rows": metrics["reverse_eligible_rows"]
        >= thresholds["minimum_reverse_eligible_rows"],
        "reverse_rescue_fraction": metrics["reverse_rescue_fraction"]
        >= thresholds["minimum_reverse_rescue_fraction"],
        "rescued_source_windows": metrics["rescued_source_windows"]
        >= thresholds["minimum_rescued_source_windows"],
        "reverse_norm": metrics["p95_reverse_norm_relative_error"]
        <= thresholds["maximum_p95_reverse_norm_relative_error"],
    }
    return {
        "protocol": "ascr_continuation_reverse_audit_v1",
        "decision": (
            "advance_to_bidirectional_sign_controller"
            if all(checks.values())
            else "kill_bidirectional_sign_controller"
        ),
        "thresholds": thresholds,
        "metrics": metrics,
        "checks": checks,
    }, by_sample


def write_reverse_audit_report(
    generation_dir: Path,
    parent_manifest_path: Path,
    gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    generation_dir = Path(generation_dir)
    summary, by_sample = summarize_reverse_audit(
        pd.read_csv(generation_dir / "continuation_diagnostic.csv"),
        pd.read_csv(generation_dir / "manifest.csv"),
        pd.read_csv(parent_manifest_path),
        gate,
    )
    report_dir = generation_dir / "reverse_audit_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    by_sample.to_csv(report_dir / "by_sample.csv", index=False)
    return summary

