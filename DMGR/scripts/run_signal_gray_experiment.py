#!/usr/bin/env python
"""Run paired ASCR signal-calibration and gray-robustness experiments."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import pandas as pd


@dataclass(frozen=True)
class ExperimentRun:
    condition: str
    model_seed: int

    @property
    def run_name(self) -> str:
        return f"{self.condition}-seed{self.model_seed}-patch-classifier"


def build_experiment_matrix() -> list[ExperimentRun]:
    conditions = (
        "ascr_baseline",
        "ascr_signal_calibrated",
        "ascr_calibrated_gray_robust",
        "ascr_baseline_mild_gray_robust",
    )
    return [ExperimentRun(condition, seed) for seed in range(9201, 9206) for condition in conditions]


def build_training_command(run: ExperimentRun, args: argparse.Namespace) -> list[str]:
    trainer = Path(__file__).with_name("train_downstream_patch_classifier.py")
    manifest = (
        args.baseline_ascr_manifest
        if run.condition in {"ascr_baseline", "ascr_baseline_mild_gray_robust"}
        else args.calibrated_ascr_manifest
    )
    command = [
        sys.executable, str(trainer),
        "--global-manifest", str(args.global_manifest),
        "--local-manifest", str(args.local_manifest),
        "--copy-paste-manifest", str(args.copy_paste_manifest),
        "--simple-insert-manifest", str(args.simple_insert_manifest),
        "--ascr-manifest", str(manifest),
        "--include-group", "ascr",
        "--synthetic-limit", "66",
        "--steps", str(args.steps),
        "--batch-size", "64",
        "--device", str(args.device),
        "--seed", "9101",
        "--model-seed", str(run.model_seed),
        "--sampler-seed", "9101",
        "--augmentation-seed", "9101",
        "--negative-crop-seed", "9101",
        "--output-dir", str(args.output_root / run.run_name),
    ]
    if run.condition == "ascr_calibrated_gray_robust":
        command.extend(
            [
                "--random-contrast", "0.2",
                "--random-intensity-shift", "0.1",
                "--random-noise-std", "0.03",
                "--random-gamma-min", "0.7",
                "--random-gamma-max", "1.4",
            ]
        )
    if run.condition == "ascr_baseline_mild_gray_robust":
        command.extend(
            [
                "--random-contrast", "0.1",
                "--random-intensity-shift", "0.05",
                "--random-noise-std", "0.015",
                "--random-gamma-min", "0.85",
                "--random-gamma-max", "1.2",
            ]
        )
    return command


def run_experiment(args: argparse.Namespace, *, runner: Callable[..., object] = subprocess.run) -> None:
    matrix = build_experiment_matrix()
    if args.dry_run:
        for run in matrix:
            print(shlex.join(build_training_command(run, args)))
        return
    args.output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"run_name": run.run_name, **asdict(run)} for run in matrix]).to_csv(
        args.output_root / "experiment_matrix.csv", index=False
    )
    for run in matrix:
        checkpoint = args.output_root / run.run_name / "ascr/model.pt"
        if checkpoint.is_file():
            print(f"Skipping complete run: {run.run_name}")
            continue
        runner(build_training_command(run, args), check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--copy-paste-manifest", type=Path, required=True)
    parser.add_argument("--simple-insert-manifest", type=Path, required=True)
    parser.add_argument("--baseline-ascr-manifest", type=Path, required=True)
    parser.add_argument("--calibrated-ascr-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
