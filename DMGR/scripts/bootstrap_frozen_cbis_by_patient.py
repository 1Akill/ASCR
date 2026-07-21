#!/usr/bin/env python
"""Compute patient-cluster bootstrap intervals for frozen CBIS CPM differences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.final_metrics import paired_patient_bootstrap


METHODS = ("repaired_ascr", "original_ascr", "no_gradient", "real_only")


def _load_details(repaired_path: Path, baseline_path: Path) -> pd.DataFrame:
    repaired = pd.read_csv(repaired_path)
    baseline = pd.read_csv(baseline_path)
    parts = [
        repaired[repaired["group"].eq("rect_step_020")].assign(method="repaired_ascr"),
        repaired[repaired["group"].eq("ascr")].assign(method="original_ascr"),
        repaired[repaired["group"].eq("global_local_no_grad")].assign(method="no_gradient"),
        baseline[baseline["group"].eq("real_only")].assign(method="real_only"),
    ]
    selected = pd.concat(parts, ignore_index=True)
    if selected.empty:
        raise ValueError("no frozen details selected")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repaired-details", type=Path, required=True)
    parser.add_argument("--baseline-details", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260716)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    details = _load_details(args.repaired_details, args.baseline_details)
    per_seed, methods, comparisons = paired_patient_bootstrap(
        details,
        methods=METHODS,
        reference="repaired_ascr",
        comparisons=("real_only", "original_ascr", "no_gradient"),
        replicates=args.replicates,
        seed=args.seed,
    )
    per_seed.to_csv(args.output_dir / "per_seed_cpm.csv", index=False)
    methods.to_csv(args.output_dir / "patient_bootstrap_method_summary.csv", index=False)
    comparisons.to_csv(
        args.output_dir / "patient_bootstrap_paired_comparisons.csv", index=False
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "repaired_details": str(args.repaired_details),
                "baseline_details": str(args.baseline_details),
                "methods": list(METHODS),
                "reference": "repaired_ascr",
                "bootstrap_unit": "patient",
                "replicates": args.replicates,
                "seed": args.seed,
                "fp_targets": [0.25, 0.5, 1.0, 2.0, 4.0],
                "checkpoint_seeds": [9201, 9202, 9203, 9204, 9205],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
