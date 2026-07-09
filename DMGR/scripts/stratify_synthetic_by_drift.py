#!/usr/bin/env python
"""Create drift-stratified synthetic manifests for downstream FROC checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401


DEFAULT_BOUNDARY_COLUMNS = (
    "boundary_mae",
    "boundary_laplacian_abs_shift",
)
DEFAULT_SIGNAL_COLUMNS = (
    "topk_response_sum",
    "bright_component_count",
)
SUMMARY_COLUMNS = (
    "lesion_background_contrast",
    "topk_response_sum",
    "lesion_highpass_abs_mean",
    "bright_component_count",
    "boundary_mae",
    "boundary_laplacian_abs_shift",
)


def _zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or float(std) == 0.0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def _parse_columns(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _require_columns(frame: pd.DataFrame, columns: set[str], *, source: Path) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{source} missing columns: {sorted(missing)}")


def _write_manifest(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _summarize(frame: pd.DataFrame, *, group: str) -> dict[str, float | str | int]:
    row: dict[str, float | str | int] = {"group": group, "count": int(len(frame))}
    for column in SUMMARY_COLUMNS:
        if column in frame.columns:
            row[column] = float(frame[column].mean())
    if "harmful_drift_score" in frame.columns:
        row["harmful_drift_score"] = float(frame["harmful_drift_score"].mean())
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="ascr_v7a")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument(
        "--boundary-columns",
        default=",".join(DEFAULT_BOUNDARY_COLUMNS),
        help="Comma-separated drift columns to z-normalize and add.",
    )
    parser.add_argument(
        "--signal-columns",
        default=",".join(DEFAULT_SIGNAL_COLUMNS),
        help="Comma-separated lesion-signal columns to z-normalize and subtract.",
    )
    parser.add_argument(
        "--signal-weight",
        type=float,
        default=0.5,
        help="Weight applied to each z-normalized signal column.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("--limit must be positive")

    manifest = pd.read_csv(args.manifest)
    metrics = pd.read_csv(args.metrics)
    boundary_columns = _parse_columns(args.boundary_columns)
    signal_columns = _parse_columns(args.signal_columns)
    score_columns = boundary_columns + signal_columns

    _require_columns(manifest, {"sample_id"}, source=args.manifest)
    _require_columns(metrics, {"sample_id", *score_columns}, source=args.metrics)

    metric_columns = ["sample_id", *score_columns]
    for column in SUMMARY_COLUMNS:
        if column not in metric_columns and column in metrics.columns:
            metric_columns.append(column)

    frame = manifest.merge(
        metrics[metric_columns],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    if frame[score_columns].isna().any().any():
        missing = frame.loc[frame[score_columns].isna().any(axis=1), "sample_id"].tolist()
        raise ValueError(f"Metrics missing for sample_id values: {missing[:10]}")

    for column in score_columns:
        frame[f"z_{column}"] = _zscore(frame[column])

    boundary_score = sum(frame[f"z_{column}"] for column in boundary_columns)
    signal_score = sum(frame[f"z_{column}"] for column in signal_columns)
    frame["boundary_drift_score"] = boundary_score
    frame["signal_strength_score"] = signal_score
    frame["harmful_drift_score"] = boundary_score - float(args.signal_weight) * signal_score

    ranked = frame.sort_values("harmful_drift_score", ascending=True).reset_index(drop=True)
    low = ranked.head(args.limit).copy()
    high = ranked.tail(args.limit).iloc[::-1].reset_index(drop=True).copy()
    unfiltered = frame.head(args.limit).copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "low_harmful_drift": args.output_dir / f"{args.prefix}_low_harmful_drift{args.limit}_manifest.csv",
        "high_harmful_drift": args.output_dir / f"{args.prefix}_high_harmful_drift{args.limit}_manifest.csv",
        "unfiltered": args.output_dir / f"{args.prefix}_unfiltered{args.limit}_manifest.csv",
    }
    _write_manifest(low, paths["low_harmful_drift"])
    _write_manifest(high, paths["high_harmful_drift"])
    _write_manifest(unfiltered, paths["unfiltered"])
    ranked.to_csv(args.output_dir / f"{args.prefix}_harmful_drift_ranked.csv", index=False)

    summary = pd.DataFrame(
        [
            _summarize(low, group="ascr_low_harmful_drift"),
            _summarize(unfiltered, group="ascr_unfiltered"),
            _summarize(high, group="ascr_high_harmful_drift"),
        ]
    )
    summary.to_csv(args.output_dir / f"{args.prefix}_harmful_drift_summary.csv", index=False)

    print("Wrote manifests:")
    for name, path in paths.items():
        print(f"- {name}: {path}")
    print("\n| Group | Count | Harmful drift | Boundary drift | Signal strength |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for group, group_frame in (
        ("ascr_low_harmful_drift", low),
        ("ascr_unfiltered", unfiltered),
        ("ascr_high_harmful_drift", high),
    ):
        print(
            f"| {group} | {len(group_frame)} | "
            f"{group_frame['harmful_drift_score'].mean():.4f} | "
            f"{group_frame['boundary_drift_score'].mean():.4f} | "
            f"{group_frame['signal_strength_score'].mean():.4f} |"
        )


if __name__ == "__main__":
    main()
