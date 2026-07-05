#!/usr/bin/env python
"""Compare real and generated Local bright-spot morphology."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401
from dmgr_medical.diagnostics import compare_local_morphology


def _data_root() -> Path:
    return Path(os.environ.get("DMGR_DATA_ROOT", "dmgr-data"))


def parse_args() -> argparse.Namespace:
    data_root = _data_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=data_root / "patches-local-80-filtered-v1/patch_manifest.csv",
    )
    parser.add_argument(
        "--generated-samples",
        type=Path,
        default=(
            data_root
            / "samples"
            / "local-80-v3b-ddpm1000-reject-morph-n256-seed-4701-step-0032000"
            / "samples"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_root / "diagnostics/local-80-v3b-morphology",
    )
    parser.add_argument("--max-real", type=int, default=256)
    parser.add_argument("--max-generated", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compare_local_morphology(
        manifest=args.manifest,
        generated_samples=args.generated_samples,
        output_dir=args.output_dir,
        max_real=args.max_real,
        max_generated=args.max_generated,
        seed=args.seed,
    )
    print(
        "Saved morphology comparison to "
        f"{args.output_dir} with "
        f"{result['generated']['component_summary']['count']} generated components"
    )


if __name__ == "__main__":
    main()
