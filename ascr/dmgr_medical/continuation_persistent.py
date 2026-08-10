"""Reporting for persistent complete-tangent ASCR transport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


DEFAULT_PERSISTENT_GATE: dict[str, float] = {
    "minimum_endpoint_active_samples": 5.0,
    "minimum_changed_samples": 5.0,
    "minimum_changed_fraction_among_endpoint_active": 0.80,
    "minimum_accepted_active_transport_fraction": 0.50,
    "minimum_supported_anchor_windows": 3.0,
    "maximum_changed_pixels_outside_support": 0.0,
    "maximum_p95_transport_norm_relative_error": 1e-5,
}


def _load_gray(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def summarize_persistent_transport(
    trace: pd.DataFrame,
    candidate_manifest: pd.DataFrame,
    parent_manifest: pd.DataFrame,
    gate: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    thresholds = dict(DEFAULT_PERSISTENT_GATE)
    if gate:
        thresholds.update(
            {key: float(value) for key, value in gate.items() if key in thresholds}
        )
    if "sample_id" not in trace.columns:
        raise ValueError("transport trace must contain sample_id")
    required_manifest = {"sample_id", "image_path", "support_mask_path"}
    if not required_manifest.issubset(candidate_manifest.columns):
        raise ValueError("candidate manifest lacks image/support paths")
    if not {"sample_id", "image_path"}.issubset(parent_manifest.columns):
        raise ValueError("parent manifest lacks image paths")

    transport = trace[trace.trace_type.eq("continuation_transport")].copy()
    endpoint = trace[trace.trace_type.eq("continuation_transport_endpoint")].copy()
    if transport.empty or endpoint.empty:
        raise ValueError("trace must contain continuous and endpoint transport rows")
    active = transport[transport.transport_active.astype(bool)].copy()
    active_valid = active[active.transport_valid.astype(bool)].copy()
    accepted = active_valid[active_valid.transport_accepted.astype(bool)].copy()
    endpoint_active = endpoint[
        endpoint.transport_active.astype(bool)
        & endpoint.transport_valid.astype(bool)
    ].copy()

    parent_paths = parent_manifest.set_index("sample_id").image_path.to_dict()
    rows: list[dict[str, Any]] = []
    for record in candidate_manifest.to_dict("records"):
        sample_id = str(record["sample_id"])
        if sample_id not in parent_paths:
            raise ValueError(f"parent manifest lacks {sample_id}")
        candidate = _load_gray(record["image_path"])
        parent = _load_gray(parent_paths[sample_id])
        support = _load_gray(record["support_mask_path"]) > 0
        if candidate.shape != parent.shape or candidate.shape != support.shape:
            raise ValueError(f"shape mismatch for {sample_id}")
        changed = candidate != parent
        rows.append(
            {
                "sample_id": sample_id,
                "changed": bool(changed.any()),
                "changed_pixels": int(changed.sum()),
                "changed_pixels_inside_support": int((changed & support).sum()),
                "changed_pixels_outside_support": int((changed & ~support).sum()),
                "maximum_absolute_gray_change": int(
                    np.abs(candidate.astype(np.int16) - parent.astype(np.int16)).max()
                ),
            }
        )
    by_sample = pd.DataFrame(rows)
    endpoint_ids = set(endpoint_active.sample_id.astype(str))
    endpoint_changed = by_sample[
        by_sample.sample_id.astype(str).isin(endpoint_ids) & by_sample.changed
    ]

    norm_rows = pd.concat(
        [
            active_valid[["transport_norm_relative_error"]],
            endpoint_active[["transport_norm_relative_error"]],
        ],
        ignore_index=True,
    )
    norm_values = norm_rows.transport_norm_relative_error.to_numpy(float)
    loss_columns = [
        "native_local_loss",
        "transport_local_loss",
        "native_global_loss",
        "transport_global_loss",
    ]
    finite = bool(np.isfinite(norm_values).all()) and bool(
        np.isfinite(active_valid[loss_columns].to_numpy(float)).all()
    )
    metrics = {
        "sample_count": int(len(by_sample)),
        "endpoint_active_samples": int(len(endpoint_ids)),
        "changed_samples": int(by_sample.changed.sum()),
        "changed_endpoint_active_samples": int(len(endpoint_changed)),
        "changed_fraction_among_endpoint_active": (
            float(len(endpoint_changed) / len(endpoint_ids)) if endpoint_ids else 0.0
        ),
        "active_valid_transport_rows": int(len(active_valid)),
        "accepted_active_transport_rows": int(len(accepted)),
        "accepted_active_transport_fraction": (
            float(len(accepted) / len(active_valid)) if len(active_valid) else 0.0
        ),
        "supported_anchor_windows": int(
            accepted.transport_source_timestep.astype(int).nunique()
        ),
        "changed_pixels_inside_support": int(
            by_sample.changed_pixels_inside_support.sum()
        ),
        "changed_pixels_outside_support": int(
            by_sample.changed_pixels_outside_support.sum()
        ),
        "p95_transport_norm_relative_error": (
            float(np.quantile(norm_values, 0.95)) if len(norm_values) else float("inf")
        ),
        "finite_values": finite,
    }
    checks = {
        "finite_values": metrics["finite_values"],
        "endpoint_active_samples": metrics["endpoint_active_samples"]
        >= thresholds["minimum_endpoint_active_samples"],
        "changed_samples": metrics["changed_samples"]
        >= thresholds["minimum_changed_samples"],
        "changed_fraction_among_endpoint_active": metrics[
            "changed_fraction_among_endpoint_active"
        ]
        >= thresholds["minimum_changed_fraction_among_endpoint_active"],
        "accepted_active_transport_fraction": metrics[
            "accepted_active_transport_fraction"
        ]
        >= thresholds["minimum_accepted_active_transport_fraction"],
        "supported_anchor_windows": metrics["supported_anchor_windows"]
        >= thresholds["minimum_supported_anchor_windows"],
        "support_identity": metrics["changed_pixels_outside_support"]
        <= thresholds["maximum_changed_pixels_outside_support"],
        "transport_norm": metrics["p95_transport_norm_relative_error"]
        <= thresholds["maximum_p95_transport_norm_relative_error"],
    }
    endpoint_state_spaces = set(
        endpoint.get(
            "transport_state_space", pd.Series(dtype=str)
        ).dropna().astype(str)
    )
    if endpoint_state_spaces == {"post_calibration_feedback_tangent"}:
        protocol = "ascr_continuation_persistent_v3"
    elif endpoint_state_spaces == {"post_calibration_integrated_tangent"}:
        protocol = "ascr_continuation_persistent_v2"
    else:
        protocol = "ascr_continuation_persistent_v1"
    decision = (
        "advance_to_detector_screen"
        if all(checks.values())
        else (
            f"kill_persistent_transport_v{protocol.rsplit('_v', 1)[-1]}"
        )
    )
    return {
        "protocol": protocol,
        "decision": decision,
        "thresholds": thresholds,
        "metrics": metrics,
        "checks": checks,
    }, by_sample


def write_persistent_transport_report(
    generation_dir: Path,
    parent_manifest_path: Path,
    gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    generation_dir = Path(generation_dir)
    summary, by_sample = summarize_persistent_transport(
        pd.read_csv(generation_dir / "continuation_diagnostic.csv"),
        pd.read_csv(generation_dir / "manifest.csv"),
        pd.read_csv(parent_manifest_path),
        gate,
    )
    report_dir = generation_dir / "persistent_transport_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    by_sample.to_csv(report_dir / "by_sample.csv", index=False)
    return summary
