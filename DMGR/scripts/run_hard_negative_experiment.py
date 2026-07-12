#!/usr/bin/env python
"""Run the paired ASCR fixed-multicrop and hard-negative experiment."""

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
        "ascr_single_crop",
        "ascr_fixed_multicrop",
        "ascr_hard_negative",
    )
    return [
        ExperimentRun(condition=condition, model_seed=seed)
        for seed in range(9201, 9206)
        for condition in conditions
    ]


def _negative_manifest(run: ExperimentRun, args: argparse.Namespace) -> Path | None:
    if run.condition == "ascr_fixed_multicrop":
        return args.fixed_multicrop_manifest
    if run.condition == "ascr_hard_negative":
        return args.hard_negative_manifest
    return None


def build_training_command(run: ExperimentRun, args: argparse.Namespace) -> list[str]:
    trainer = Path(__file__).with_name("train_downstream_patch_classifier.py")
    command = [
        sys.executable,
        str(trainer),
        "--global-manifest", str(args.global_manifest),
        "--local-manifest", str(args.local_manifest),
        "--copy-paste-manifest", str(args.copy_paste_manifest),
        "--simple-insert-manifest", str(args.simple_insert_manifest),
        "--ascr-manifest", str(args.ascr_manifest),
        "--include-group", "ascr",
        "--synthetic-limit", "66",
        "--steps", str(args.steps),
        "--device", str(args.device),
        "--seed", "9101",
        "--model-seed", str(run.model_seed),
        "--sampler-seed", "9101",
        "--augmentation-seed", "9101",
        "--negative-crop-seed", "9101",
        "--output-dir", str(args.output_root / run.run_name),
    ]
    manifest = _negative_manifest(run, args)
    if manifest is not None:
        command.extend(["--negative-crop-manifest", str(manifest)])
    return command


def run_experiment(
    args: argparse.Namespace,
    *,
    runner: Callable[..., object] = subprocess.run,
) -> None:
    matrix = build_experiment_matrix()
    if args.dry_run:
        for run in matrix:
            print(shlex.join(build_training_command(run, args)))
        return
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = [{"run_name": run.run_name, **asdict(run)} for run in matrix]
    pd.DataFrame(rows).to_csv(args.output_root / "experiment_matrix.csv", index=False)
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
    parser.add_argument("--ascr-manifest", type=Path, required=True)
    parser.add_argument("--fixed-multicrop-manifest", type=Path, required=True)
    parser.add_argument("--hard-negative-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
