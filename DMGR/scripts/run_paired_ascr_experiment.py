#!/usr/bin/env python
"""Run Paired-ASCR v1 counterfactual generation and controlled training."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_existing_pairs(pair_dir: Path, args: argparse.Namespace, expected_count: int) -> None:
    config_path = pair_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"existing pair directory has no config: {pair_dir}")
    config = json.loads(config_path.read_text())
    expected = {
        "source_manifest_sha256": sha256_file(args.ascr_manifest),
        "probe_checkpoint_sha256": sha256_file(args.probe_checkpoint),
        "pair_count": int(expected_count),
    }
    if hasattr(args, "epsilon_over_255"):
        expected["epsilon_over_255"] = int(args.epsilon_over_255)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"existing pair artifact mismatch for {key}: {config.get(key)!r} != {value!r}")


def commands(args: argparse.Namespace) -> tuple[list[str], list[str], Path, Path]:
    scripts = Path(__file__).resolve().parent
    suffix = f"eps{args.epsilon_over_255}_d{args.pair_delta:g}_l{args.pair_lambda:g}"
    if args.stage == "smoke":
        pair_dir = args.output_root / f"pairs_{suffix}_smoke"
        train_dir = args.output_root / f"train_{suffix}_seed{args.model_seed}_smoke"
        limit, steps, device, workers = 8, 2, "cpu", 0
    else:
        pair_dir = args.output_root / f"pairs_eps{args.epsilon_over_255}_n{args.synthetic_limit}"
        train_dir = args.output_root / f"train_{suffix}_seed{args.model_seed}"
        limit, steps, device, workers = args.synthetic_limit, args.steps, args.device, args.num_workers
    generate = [
        sys.executable, str(scripts / "generate_paired_ascr_counterfactuals.py"),
        "--ascr-manifest", str(args.ascr_manifest),
        "--probe-checkpoint", str(args.probe_checkpoint),
        "--output-dir", str(pair_dir),
        "--epsilon-over-255", str(args.epsilon_over_255),
        "--ring-width", "8", "--pgd-steps", "10",
        "--limit", str(limit), "--device", device,
    ]
    train = [
        sys.executable, str(scripts / "train_paired_ascr.py"),
        "--global-manifest", str(args.global_manifest),
        "--local-manifest", str(args.local_manifest),
        "--pair-manifest", str(pair_dir / "manifest.csv"),
        "--output-dir", str(train_dir),
        "--pair-lambda", str(args.pair_lambda), "--pair-delta", str(args.pair_delta),
        "--synthetic-limit", str(limit), "--steps", str(steps),
        "--model-seed", str(args.model_seed), "--device", device,
        "--num-workers", str(workers), "--log-every", "1" if args.stage == "smoke" else "100",
    ]
    return generate, train, pair_dir, train_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "single-seed"), required=True)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--ascr-manifest", type=Path, required=True)
    parser.add_argument("--probe-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epsilon-over-255", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--pair-delta", type=float, choices=(0.01, 0.05, 0.10), default=0.05)
    parser.add_argument("--pair-lambda", type=float, choices=(0.01, 0.05, 0.10, 0.50), default=0.05)
    parser.add_argument("--model-seed", type=int, default=9201)
    parser.add_argument("--synthetic-limit", type=int, default=66)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate, train, pair_dir, train_dir = commands(args)
    if args.dry_run:
        print(shlex.join(generate))
        print(shlex.join(train))
        return
    args.output_root.mkdir(parents=True, exist_ok=True)
    expected_count = 8 if args.stage == "smoke" else args.synthetic_limit
    if not (pair_dir / "manifest.csv").is_file():
        subprocess.run(generate, check=True)
    else:
        verify_existing_pairs(pair_dir, args, expected_count)
        print(f"Skipping completed pair generation: {pair_dir}")
    if not (train_dir / "summary.csv").is_file():
        subprocess.run(train, check=True)
    else:
        print(f"Skipping completed training: {train_dir}")
    print(f"Paired-ASCR output: {train_dir}")


if __name__ == "__main__":
    main()
