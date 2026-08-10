#!/usr/bin/env python
"""Build the normalized read-only catalog for registered project datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.data.catalog import build_dataset_catalog, validate_catalog_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = build_dataset_catalog(args.registry)
    missing = validate_catalog_paths(catalog)
    if any(missing.values()):
        raise FileNotFoundError(f"Catalog contains missing paths: {missing}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(args.output, index=False)
    print(json.dumps({
        "datasets": sorted(catalog.dataset.unique().tolist()),
        "output": str(args.output.resolve()),
        "path_validation": missing,
        "records": len(catalog),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
