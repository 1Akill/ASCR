#!/usr/bin/env python
"""Run NTIS selection, then a gated one-seed CBIS validation diagnostic."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401


SCRIPT_DIR = Path(__file__).resolve().parent
CONTROL_NAMES = (
    "ascr_all", "ntis_pareto_safe", "random_count_matched",
    "clean_bce_count_matched", "shuffled_normal_tail",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("score", "diagnostic", "all"), default="all")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--copy-paste-manifest", type=Path, required=True)
    parser.add_argument("--simple-insert-manifest", type=Path, required=True)
    parser.add_argument("--cbis-val-positive-manifest", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--probe-steps", type=int, default=None)
    parser.add_argument("--training-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=9201)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def score_command(args: argparse.Namespace) -> tuple[str, ...]:
    command = [
        sys.executable, str(SCRIPT_DIR / "score_ntis_samples.py"),
        "--protocol", str(args.protocol),
        "--global-manifest", str(args.global_manifest),
        "--local-manifest", str(args.local_manifest),
        "--candidate-manifest", str(args.candidate_manifest),
        "--output-dir", str(args.output_root / "selection"),
        "--device", args.device, "--num-workers", str(args.num_workers),
    ]
    if args.probe_steps is not None:
        command += ["--probe-steps", str(args.probe_steps)]
    return tuple(command)


def training_command(args: argparse.Namespace) -> tuple[str, ...]:
    selection = args.output_root / "selection"
    command = [
        sys.executable, str(SCRIPT_DIR / "train_downstream_patch_classifier.py"),
        "--global-manifest", str(args.global_manifest),
        "--local-manifest", str(args.local_manifest),
        "--copy-paste-manifest", str(args.copy_paste_manifest),
        "--simple-insert-manifest", str(args.simple_insert_manifest),
        "--ascr-manifest", str(args.candidate_manifest),
        "--output-dir", str(args.output_root / "downstream"),
        "--synthetic-limit", "66", "--steps", str(args.training_steps),
        "--seed", "9101", "--model-seed", str(args.seed),
        "--sampler-seed", "9101", "--augmentation-seed", "9101",
        "--negative-crop-seed", "9101", "--batch-size", "64",
        "--num-workers", str(args.num_workers), "--device", args.device,
    ]
    for name in CONTROL_NAMES:
        command += ["--extra-synthetic-manifest", f"{name}={selection / f'{name}_manifest.csv'}"]
        command += ["--include-group", name]
    return tuple(command)


def froc_command(args: argparse.Namespace) -> tuple[str, ...] | None:
    if args.cbis_val_positive_manifest is None:
        return None
    command = [
        sys.executable, str(SCRIPT_DIR / "evaluate_froc.py"),
        "--global-manifest", str(args.global_manifest), "--normal-split", "val",
        "--positive-manifest", f"cbis_val={args.cbis_val_positive_manifest}",
        "--main-dataset", "cbis_val", "--run-dir", str(args.output_root / "downstream"),
        "--output-dir", str(args.output_root / "froc"), "--crop-size", "80",
        "--stride", "32", "--batch-size", "512", "--device", args.device,
        "--fp-target", "0.25", "--fp-target", "0.5", "--fp-target", "1.0",
        "--fp-target", "2.0", "--fp-target", "4.0",
    ]
    for name in CONTROL_NAMES:
        command += ["--group", name]
    return tuple(command)


def gate_command(args: argparse.Namespace) -> tuple[str, ...] | None:
    if args.cbis_val_positive_manifest is None:
        return None
    return (
        sys.executable, str(SCRIPT_DIR / "evaluate_ntis_gate.py"),
        "--global-manifest", str(args.global_manifest),
        "--positive-manifest", str(args.cbis_val_positive_manifest),
        "--run-dir", str(args.output_root / "downstream"),
        "--froc-metrics", str(args.output_root / "froc" / "froc_metrics.csv"),
        "--output-dir", str(args.output_root / "gate"),
        "--positive-dataset", "cbis_val", "--device", args.device,
    )


def run(command: tuple[str, ...], *, dry_run: bool) -> None:
    print(shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def require_selection_gate(path: Path) -> None:
    if not path.is_file():
        raise RuntimeError(f"missing NTIS selection gate: {path}")
    gate = json.loads(path.read_text())
    if not gate.get("selection_gate_passed"):
        failures = ", ".join(gate.get("failures", []))
        raise RuntimeError(f"NTIS selection gate failed; downstream training is stopped: {failures}")


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.stage in ("score", "all"):
        run(score_command(args), dry_run=args.dry_run)
    if args.stage == "score" or args.dry_run:
        return
    require_selection_gate(args.output_root / "selection" / "selection_gate.json")
    run(training_command(args), dry_run=False)
    evaluation = froc_command(args)
    if evaluation is not None:
        run(evaluation, dry_run=False)
        run(gate_command(args), dry_run=False)


if __name__ == "__main__":
    main()
