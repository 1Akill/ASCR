#!/usr/bin/env python
"""Build a UID-resolved CBIS-DDSM calcification manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401
from dmgr_medical.data.cbis_ddsm import build_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Kaggle archive root containing csv/ and jpeg/")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of training patients assigned to validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict", action="store_true", help="Fail if any annotation cannot be fully resolved")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_manifest(args.data_root, val_fraction=args.val_fraction, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)

    complete = int(manifest.is_complete.sum())
    incomplete = len(manifest) - complete
    print(f"Manifest: {args.output}")
    print(f"Rows: {len(manifest)}; complete: {complete}; incomplete: {incomplete}")
    print("Split rows:", manifest.split.value_counts().sort_index().to_dict())
    print("Split patients:", manifest.groupby("split").patient_id.nunique().sort_index().to_dict())
    if incomplete:
        columns = ["case_id", "mapping_notes"]
        print(manifest.loc[~manifest.is_complete, columns].to_string(index=False))
        if args.strict:
            raise SystemExit("Incomplete annotations found; see report above.")


if __name__ == "__main__":
    main()
