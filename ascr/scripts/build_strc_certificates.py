#!/usr/bin/env python
"""Build a locked STRC predictor dataset from paired responses and traces."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

import pandas as pd
import torch

from dmgr_medical.strc import (
    STRC_GENERATION_METADATA_FIELDS,
    tail_response_certificate,
)


RESPONSE_COLUMNS = (
    "sample_id",
    "lesion_reference_id",
    "detector_model",
    "training_seed",
    "evaluation_domain",
    "sensitivity_with",
    "sensitivity_without",
    "tail_with",
    "tail_without",
    "sensitivity_scale",
    "tail_scale",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_partition_map(
    reference_ids: list[str],
    *,
    salt: str,
) -> dict[str, str]:
    """Assign reference groups to exact 70/15/15 stable-hash partitions."""

    unique = sorted({str(value).strip() for value in reference_ids if str(value).strip()})
    if len(unique) < 3:
        raise ValueError("STRC requires at least three lesion-reference groups")
    ordered = sorted(
        unique,
        key=lambda value: hashlib.sha256(f"{salt}:{value}".encode()).hexdigest(),
    )
    fit_count = max(1, int(len(ordered) * 0.70))
    calibration_count = max(1, int(len(ordered) * 0.15))
    if fit_count + calibration_count >= len(ordered):
        fit_count = len(ordered) - 2
        calibration_count = 1
    result: dict[str, str] = {}
    for index, value in enumerate(ordered):
        if index < fit_count:
            partition = "fit"
        elif index < fit_count + calibration_count:
            partition = "calibration"
        else:
            partition = "held_out"
        result[value] = partition
    return result


def build_certificates(
    responses: pd.DataFrame,
    *,
    quantile: float,
    development_domain: str,
    sensitivity_noninferiority_margin: float = 0.0,
) -> pd.DataFrame:
    if sensitivity_noninferiority_margin < 0.0:
        raise ValueError("STRC sensitivity noninferiority margin must be non-negative")
    missing = sorted(set(RESPONSE_COLUMNS) - set(responses.columns))
    if missing:
        raise ValueError(f"STRC response table missing columns: {missing}")
    work = responses.loc[:, RESPONSE_COLUMNS].copy()
    for column in ("sample_id", "lesion_reference_id", "detector_model", "evaluation_domain"):
        work[column] = work[column].astype(str).str.strip()
        if work[column].eq("").any():
            raise ValueError(f"STRC response column {column} contains empty values")
    if set(work["evaluation_domain"]) != {development_domain}:
        raise ValueError(
            "STRC predictor construction is development-domain only; expected "
            f"{development_domain}, got {sorted(set(work['evaluation_domain']))}"
        )
    numeric = RESPONSE_COLUMNS[5:]
    work.loc[:, numeric] = work.loc[:, numeric].apply(pd.to_numeric, errors="raise")
    if not torch.isfinite(torch.as_tensor(work.loc[:, numeric].to_numpy(dtype="float32"))).all():
        raise ValueError("STRC response table contains non-finite numeric values")
    if (work["sensitivity_scale"] <= 0).any() or (work["tail_scale"] <= 0).any():
        raise ValueError("STRC response scales must be positive")
    context_columns = ["detector_model", "training_seed", "evaluation_domain"]
    if work.duplicated(["sample_id", *context_columns]).any():
        raise ValueError("STRC response table has duplicate sample/context rows")
    if work.groupby("sample_id")["lesion_reference_id"].nunique().max() != 1:
        raise ValueError("Each STRC sample must map to exactly one lesion reference")

    rows: list[dict[str, object]] = []
    for sample_id, group in work.groupby("sample_id", sort=True):
        shape = (1, len(group))
        tensor = lambda name: torch.as_tensor(  # noqa: E731
            group[name].to_numpy(dtype="float32").reshape(shape)
        )
        certificate = tail_response_certificate(
            tensor("sensitivity_with") + float(sensitivity_noninferiority_margin),
            tensor("sensitivity_without"),
            tensor("tail_with"),
            tensor("tail_without"),
            sensitivity_scale=tensor("sensitivity_scale"),
            tail_scale=tensor("tail_scale"),
            quantile=quantile,
        )
        rows.append(
            {
                "sample_id": sample_id,
                "lesion_reference_id": str(group["lesion_reference_id"].iloc[0]),
                "strc_margin": float(certificate.item()),
                "context_count": int(len(group)),
                "sensitivity_noninferiority_margin": float(
                    sensitivity_noninferiority_margin
                ),
            }
        )
    return pd.DataFrame(rows)


def load_trace(paths: list[Path], *, input_channels: int) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths]
    trace = pd.concat(frames, ignore_index=True)
    if "trace_type" in trace:
        trace = trace[trace["trace_type"].eq("strc_feature")].copy()
    required = {
        "sample_id",
        "lesion_reference_id",
        "timestep_fraction",
        *[f"latent_mean_{index}" for index in range(input_channels)],
        *[f"latent_max_{index}" for index in range(input_channels)],
        *[f"metadata__{name}" for name in STRC_GENERATION_METADATA_FIELDS],
    }
    missing = sorted(required - set(trace.columns))
    if missing:
        raise ValueError(f"STRC feature trace missing columns: {missing}")
    if trace.empty:
        raise ValueError("STRC feature trace has no strc_feature rows")
    if trace.duplicated(["sample_id", "timestep_fraction"]).any():
        raise ValueError("STRC feature trace has duplicate sample/timestep rows")
    numeric = sorted(required - {"sample_id", "lesion_reference_id"})
    trace.loc[:, numeric] = trace.loc[:, numeric].apply(pd.to_numeric, errors="raise")
    values = torch.as_tensor(trace.loc[:, numeric].to_numpy(dtype="float32"))
    if not bool(torch.isfinite(values).all()):
        raise ValueError("STRC feature trace contains non-finite values")
    if not trace["timestep_fraction"].between(0.0, 1.0).all():
        raise ValueError("STRC timestep fractions must be in [0, 1]")
    return trace.loc[:, sorted(required)].copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quantile", type=float, default=0.05)
    parser.add_argument("--development-domain", default="CBIS_validation")
    parser.add_argument("--input-channels", type=int, choices=(1, 2), default=2)
    parser.add_argument("--partition-salt", default="ascr_strc_v1")
    parser.add_argument("--sensitivity-noninferiority-margin", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.quantile <= 1.0:
        raise ValueError("--quantile must be in [0, 1]")
    if args.sensitivity_noninferiority_margin < 0.0:
        raise ValueError("--sensitivity-noninferiority-margin must be non-negative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"STRC output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    responses = pd.read_csv(args.responses)
    certificates = build_certificates(
        responses,
        quantile=args.quantile,
        development_domain=args.development_domain,
        sensitivity_noninferiority_margin=args.sensitivity_noninferiority_margin,
    )
    trace = load_trace(args.trace, input_channels=args.input_channels)
    dataset = trace.merge(
        certificates,
        on=["sample_id", "lesion_reference_id"],
        how="inner",
        validate="many_to_one",
    )
    if dataset["sample_id"].nunique() != certificates["sample_id"].nunique():
        missing = sorted(set(certificates["sample_id"]) - set(dataset["sample_id"]))
        raise ValueError(f"STRC traces are missing certified samples: {missing[:10]}")
    partitions = stable_partition_map(
        dataset["lesion_reference_id"].astype(str).tolist(),
        salt=args.partition_salt,
    )
    dataset["partition"] = dataset["lesion_reference_id"].map(partitions)
    dataset = dataset.sort_values(["partition", "sample_id", "timestep_fraction"])
    dataset.to_csv(args.output_dir / "predictor_dataset.csv", index=False)
    certificates.to_csv(args.output_dir / "certificate_summary.csv", index=False)
    lock = {
        "format": "ascr_strc_certificate_dataset",
        "version": 1,
        "responses": str(args.responses.resolve()),
        "responses_sha256": sha256_file(args.responses),
        "traces": [str(path.resolve()) for path in args.trace],
        "trace_sha256": [sha256_file(path) for path in args.trace],
        "development_domain": args.development_domain,
        "quantile": args.quantile,
        "sensitivity_noninferiority_margin": args.sensitivity_noninferiority_margin,
        "input_channels": args.input_channels,
        "partition_salt": args.partition_salt,
        "rows": int(len(dataset)),
        "samples": int(dataset["sample_id"].nunique()),
        "lesion_references": int(dataset["lesion_reference_id"].nunique()),
        "partition_reference_counts": {
            key: int(value)
            for key, value in dataset.groupby("partition")["lesion_reference_id"].nunique().items()
        },
    }
    (args.output_dir / "dataset_lock.json").write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(lock, sort_keys=True))


if __name__ == "__main__":
    main()
