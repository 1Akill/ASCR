#!/usr/bin/env python
"""Summarize trajectory-level rectification composite-quality sweeps."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


REFERENCE_ROWS = {
    "reference_simple_insert": {
        "count": "",
        "outside_mae": 0.0,
        "boundary_mae": 0.003468,
        "boundary_laplacian_abs_shift": 0.004531,
        "lesion_background_contrast": 0.173224,
        "lesion_highpass_abs_mean": 0.088696,
        "repetition_count": 0,
        "memorization_count": 0,
        "injection_mode": "reference",
        "posterior_cleanup": "",
        "final_cleanup": "",
        "output_dir": "reference",
    },
    "reference_v3d": {
        "count": "",
        "outside_mae": 0.0,
        "boundary_mae": 0.003426,
        "boundary_laplacian_abs_shift": 0.003985,
        "lesion_background_contrast": 0.191124,
        "lesion_highpass_abs_mean": 0.098865,
        "repetition_count": 0,
        "memorization_count": 0,
        "injection_mode": "reference",
        "posterior_cleanup": "",
        "final_cleanup": "",
        "output_dir": "reference",
    },
    "reference_mixed67": {
        "count": "",
        "outside_mae": 0.0,
        "boundary_mae": 0.003453,
        "boundary_laplacian_abs_shift": 0.004342,
        "lesion_background_contrast": 0.179470,
        "lesion_highpass_abs_mean": 0.092098,
        "repetition_count": 0,
        "memorization_count": 0,
        "injection_mode": "reference",
        "posterior_cleanup": "",
        "final_cleanup": "",
        "output_dir": "reference",
    },
}


def _mean_metric(data: dict[str, Any], name: str, default: float | None = None) -> float:
    if name not in data["metrics"]:
        if default is None:
            raise KeyError(name)
        return default
    return float(data["metrics"][name]["mean"])


def _status(row: dict[str, Any]) -> str:
    if int(row["repetition_count"]) != 0 or int(row["memorization_count"]) != 0:
        return "FAIL_MEM"
    if row["lesion_background_contrast"] < 0.180 or row["lesion_highpass_abs_mean"] < 0.090:
        return "FAIL_SIGNAL"
    if (
        row["outside_mae"] <= 1e-8
        and row["boundary_mae"] <= 0.0045
        and row["boundary_laplacian_abs_shift"] <= 0.0060
    ):
        return "PASS_FROC_PILOT"
    if row["boundary_mae"] <= 0.005625 and row["boundary_laplacian_abs_shift"] <= 0.0075:
        return "BORDERLINE"
    return "FAIL_BOUNDARY"


def _row_from_eval_dir(eval_dir: Path) -> dict[str, Any]:
    metrics_path = eval_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics.json: {metrics_path}")
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    nn = data.get("nearest_neighbor_screen") or {}
    metadata = data.get("generation_metadata") or {}
    manifest_path = metadata.get("manifest")
    output_dir = eval_dir.resolve()
    if manifest_path:
        output_dir = Path(manifest_path).expanduser().resolve().parent
    row = {
        "setting": eval_dir.name,
        "count": int(data.get("sample_count", 0)),
        "outside_mae": _mean_metric(data, "outside_mae"),
        "boundary_mae": _mean_metric(data, "boundary_mae"),
        "boundary_laplacian_abs_shift": _mean_metric(
            data,
            "boundary_laplacian_abs_shift",
        ),
        "lesion_background_contrast": _mean_metric(
            data,
            "lesion_background_contrast",
        ),
        "lesion_highpass_abs_mean": _mean_metric(data, "lesion_highpass_abs_mean"),
        "pre_restore_contrast": _mean_metric(
            data,
            "pre_restore_contrast",
            _mean_metric(data, "lesion_background_contrast"),
        ),
        "post_restore_contrast": _mean_metric(
            data,
            "post_restore_contrast",
            _mean_metric(data, "lesion_background_contrast"),
        ),
        "restore_delta_mean": _mean_metric(data, "restore_delta_mean", 0.0),
        "restore_delta_max": _mean_metric(data, "restore_delta_max", 0.0),
        "repetition_count": int(nn.get("repetition_count", -1)),
        "memorization_count": int(nn.get("memorization_count", -1)),
        "injection_mode": str(metadata.get("injection_mode", "")),
        "posterior_cleanup": str(metadata.get("posterior_cleanup", "")),
        "final_cleanup": str(metadata.get("final_cleanup", "")),
        "core_contrast_restore": str(metadata.get("core_contrast_restore", "")),
        "core_contrast_mode": str(metadata.get("core_contrast_mode", "")),
        "core_contrast_target": str(metadata.get("core_contrast_target", "")),
        "core_contrast_strength": str(metadata.get("core_contrast_strength", "")),
        "core_contrast_max_delta": str(metadata.get("core_contrast_max_delta", "")),
        "core_contrast_max_scale": str(metadata.get("core_contrast_max_scale", "")),
        "core_contrast_erode": str(metadata.get("core_contrast_erode", "")),
        "output_dir": str(output_dir),
    }
    row["status"] = _status(row)
    return row


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "setting",
        "count",
        "status",
        "outside_mae",
        "boundary_mae",
        "boundary_laplacian_abs_shift",
        "lesion_background_contrast",
        "lesion_highpass_abs_mean",
        "pre_restore_contrast",
        "post_restore_contrast",
        "restore_delta_mean",
        "restore_delta_max",
        "repetition_count",
        "memorization_count",
        "injection_mode",
        "posterior_cleanup",
        "final_cleanup",
        "core_contrast_restore",
        "core_contrast_mode",
        "core_contrast_target",
        "core_contrast_strength",
        "core_contrast_max_delta",
        "core_contrast_max_scale",
        "core_contrast_erode",
        "output_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_md(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        "FROC pilot thresholds: outside MAE near 0, Boundary MAE <= 0.0045, "
        "Boundary Lap <= 0.0060, Contrast >= 0.180, HF >= 0.090, Rep/Mem = 0/0.",
        "",
        "| Setting | Count | Status | outside MAE | Boundary MAE | Boundary Lap | Contrast | HF | Rep/Mem | Pre Contrast | Restore Delta Mean | Core Restore | Output Dir |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        display = {
            "pre_restore_contrast": row.get(
                "pre_restore_contrast",
                row.get("lesion_background_contrast", 0.0),
            ),
            "restore_delta_mean": row.get("restore_delta_mean", 0.0),
            "core_contrast_restore": row.get("core_contrast_restore", ""),
            "core_contrast_mode": row.get("core_contrast_mode", ""),
            "core_contrast_target": row.get("core_contrast_target", ""),
            "core_contrast_strength": row.get("core_contrast_strength", ""),
            "core_contrast_max_delta": row.get("core_contrast_max_delta", ""),
            "core_contrast_erode": row.get("core_contrast_erode", ""),
            **row,
        }
        core_restore = (
            f"{display['core_contrast_restore']}/"
            f"{display['core_contrast_mode']}/"
            f"t{display['core_contrast_target']}/"
            f"s{display['core_contrast_strength']}/"
            f"d{display['core_contrast_max_delta']}/"
            f"e{display['core_contrast_erode']}"
        )
        line = (
            "| {setting} | {count} | {status} | {outside_mae:.6g} | "
            "{boundary_mae:.6g} | {boundary_laplacian_abs_shift:.6g} | "
            "{lesion_background_contrast:.6g} | {lesion_highpass_abs_mean:.6g} | "
            "{repetition_count}/{memorization_count} | {pre_restore_contrast:.6g} | "
            "{restore_delta_mean:.6g} | "
            + core_restore
            + " | {output_dir} |"
        )
        lines.append(line.format(**display))
    trajectory_rows = [row for row in rows if row["output_dir"] != "reference"]
    reference_rows = [row for row in rows if row["output_dir"] == "reference"]
    candidates = [
        row for row in trajectory_rows if row["status"] == "PASS_FROC_PILOT"
    ]
    reference_candidates = [
        row for row in reference_rows if row["status"] == "PASS_FROC_PILOT"
    ]
    borderline = [row for row in trajectory_rows if row["status"] == "BORDERLINE"]
    lines.extend(["", "## Candidate Judgment", ""])
    if candidates:
        lines.append(
            "Trajectory PASS_FROC_PILOT: "
            + ", ".join(row["setting"] for row in candidates)
        )
    else:
        lines.append("Trajectory PASS_FROC_PILOT: none")
    if reference_candidates:
        lines.append(
            "Reference PASS_FROC_PILOT: "
            + ", ".join(row["setting"] for row in reference_candidates)
        )
    if borderline:
        lines.append(
            "Trajectory BORDERLINE: "
            + ", ".join(row["setting"] for row in borderline)
        )
    if rows:
        ranked_rows = trajectory_rows or rows
        best_mae = min(ranked_rows, key=lambda row: row["boundary_mae"])
        best_lap = min(ranked_rows, key=lambda row: row["boundary_laplacian_abs_shift"])
        best_contrast = max(ranked_rows, key=lambda row: row["lesion_background_contrast"])
        best_hf = max(ranked_rows, key=lambda row: row["lesion_highpass_abs_mean"])
        n64_rows = [row for row in trajectory_rows if int(row.get("count") or 0) == 64]
        n128_rows = [row for row in trajectory_rows if int(row.get("count") or 0) == 128]
        n64_pass = [row for row in n64_rows if row["status"] == "PASS_FROC_PILOT"]
        n128_pass = [row for row in n128_rows if row["status"] == "PASS_FROC_PILOT"]
        min_delta_pass = (
            min(candidates, key=lambda row: float(row.get("restore_delta_mean", 0.0)))
            if candidates
            else None
        )
        pilot_candidates = n128_pass if n128_rows else candidates
        pilot_recommendation = (
            min(pilot_candidates, key=lambda row: float(row.get("restore_delta_mean", 0.0)))
            if pilot_candidates
            else None
        )
        mae_failures = [
            row for row in trajectory_rows if row["boundary_mae"] > 0.0045
        ]
        lap_failures = [
            row
            for row in trajectory_rows
            if row["boundary_laplacian_abs_shift"] > 0.0060
        ]
        signal_failures = [
            row
            for row in trajectory_rows
            if (
                row["lesion_background_contrast"] < 0.180
                or row["lesion_highpass_abs_mean"] < 0.090
            )
        ]
        lines.extend(
            [
                "",
                "## Extremes",
                "",
                f"- Lowest Boundary MAE: `{best_mae['setting']}` ({best_mae['boundary_mae']:.6g})",
                f"- Lowest Boundary Lap: `{best_lap['setting']}` ({best_lap['boundary_laplacian_abs_shift']:.6g})",
                f"- Highest Contrast: `{best_contrast['setting']}` ({best_contrast['lesion_background_contrast']:.6g})",
                f"- Highest HF: `{best_hf['setting']}` ({best_hf['lesion_highpass_abs_mean']:.6g})",
                "- Smallest restore delta PASS: "
                + (
                    f"`{min_delta_pass['setting']}` ({float(min_delta_pass.get('restore_delta_mean', 0.0)):.6g})"
                    if min_delta_pass
                    else "none"
                ),
                f"- Recommend FROC pilot: `{'yes' if pilot_recommendation else 'no'}`",
                f"- Recommended synthetic set: `{pilot_recommendation['output_dir'] if pilot_recommendation else ''}`",
                "",
                "## Failure Diagnosis",
                "",
                f"- Boundary MAE failures: {len(mae_failures)}/{len(trajectory_rows)} trajectory settings",
                f"- Boundary Lap failures: {len(lap_failures)}/{len(trajectory_rows)} trajectory settings",
                f"- Signal failures: {len(signal_failures)}/{len(trajectory_rows)} trajectory settings",
            ]
        )
        if n64_rows or n128_rows:
            lines.extend(
                [
                    "",
                    "## Stability Judgment",
                    "",
                    f"- n=64 stable: `{'yes' if n64_pass else 'no'}`",
                    f"- n=128 stable: `{'yes' if n128_pass else 'no'}`",
                    f"- n=64 PASS settings: {', '.join(row['setting'] for row in n64_pass) if n64_pass else 'none'}",
                    f"- n=128 PASS settings: {', '.join(row['setting'] for row in n128_pass) if n128_pass else 'none'}",
                ]
            )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(
    *,
    eval_dirs: list[Path],
    output_csv: Path,
    output_md: Path,
    include_references: bool,
    title: str,
) -> list[dict[str, Any]]:
    rows = [_row_from_eval_dir(path) for path in eval_dirs]
    if include_references:
        for setting, values in REFERENCE_ROWS.items():
            row = {"setting": setting, **values}
            row["status"] = _status(row)
            rows.append(row)
    _write_csv(rows, output_csv)
    _write_md(rows, output_md, title)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--include-references", action="store_true")
    parser.add_argument(
        "--title",
        default="Trajectory Rectification Cleanup Sweep",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = summarize(
        eval_dirs=args.eval_dir,
        output_csv=args.output_csv,
        output_md=args.output_md,
        include_references=args.include_references,
        title=args.title,
    )
    print(f"Saved {len(rows)} rows to {args.output_csv} and {args.output_md}")


if __name__ == "__main__":
    main()
