#!/usr/bin/env python
"""Train the predeclared downstream-classifier seed-instability matrix."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Callable

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.seed_instability import (
    SeedConfiguration,
    configuration_frame,
    seed_matrix,
)


def _run_name(configuration: SeedConfiguration) -> str:
    return f"seeddiag-{configuration.name}-seed{configuration.model_seed}-patch-classifier"


def build_training_command(
    configuration: SeedConfiguration,
    args: argparse.Namespace,
) -> list[str]:
    trainer = Path(__file__).with_name("train_downstream_patch_classifier.py")
    output_dir = args.output_root / _run_name(configuration)
    return [
        sys.executable,
        str(trainer),
        "--global-manifest",
        str(args.global_manifest),
        "--local-manifest",
        str(args.local_manifest),
        "--copy-paste-manifest",
        str(args.copy_paste_manifest),
        "--simple-insert-manifest",
        str(args.simple_insert_manifest),
        "--ascr-manifest",
        str(args.ascr_manifest),
        "--output-dir",
        str(output_dir),
        "--include-group",
        "ascr",
        "--include-group",
        "simple_insert",
        "--synthetic-limit",
        str(args.synthetic_limit),
        "--steps",
        str(args.steps),
        "--device",
        str(args.device),
        "--seed",
        "9101",
        "--model-seed",
        str(configuration.model_seed),
        "--sampler-seed",
        str(configuration.sampler_seed),
        "--augmentation-seed",
        str(configuration.augmentation_seed),
        "--negative-crop-seed",
        str(configuration.negative_crop_seed),
    ]


def run_matrix(
    args: argparse.Namespace,
    *,
    runner: Callable[..., object] = subprocess.run,
) -> None:
    configurations = seed_matrix()
    if args.dry_run:
        for configuration in configurations:
            print(shlex.join(build_training_command(configuration, args)))
        return

    args.output_root.mkdir(parents=True, exist_ok=True)
    matrix = configuration_frame(configurations)
    matrix.insert(0, "run_name", [_run_name(item) for item in configurations])
    matrix.to_csv(args.output_root / "training_matrix.csv", index=False)
    for configuration in configurations:
        run_dir = args.output_root / _run_name(configuration)
        expected = (run_dir / "ascr/model.pt", run_dir / "simple_insert/model.pt")
        if all(path.is_file() for path in expected):
            print(f"Skipping complete configuration: {configuration.name}")
            continue
        runner(build_training_command(configuration, args), check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--copy-paste-manifest", type=Path, required=True)
    parser.add_argument("--simple-insert-manifest", type=Path, required=True)
    parser.add_argument("--ascr-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--synthetic-limit", type=int, default=66)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    run_matrix(parse_args())


if __name__ == "__main__":
    main()
