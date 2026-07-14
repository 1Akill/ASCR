#!/usr/bin/env python
"""Run the pre-registered Paired-ASCR v2 BN-locked validation diagnostic."""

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

from scripts.run_paired_ascr_experiment import sha256_file


DEFAULT_SEEDS = (9201, 9202, 9203, 9204, 9205)


def output_dir(root: Path, seed: int, *, smoke: bool) -> Path:
    suffix = "_smoke" if smoke else ""
    return root / f"train_eps4_d0.05_l0.05_seed{seed}{suffix}"


def build_command(args: argparse.Namespace, seed: int) -> tuple[str, ...]:
    smoke = args.stage == "smoke"
    return (
        sys.executable,
        str(Path(__file__).resolve().parent / "train_paired_ascr.py"),
        "--global-manifest", str(args.global_manifest),
        "--local-manifest", str(args.local_manifest),
        "--pair-manifest", str(args.pair_manifest),
        "--output-dir", str(output_dir(args.output_root, seed, smoke=smoke)),
        "--condition", "paired_lambda0_bnlocked",
        "--condition", "paired_ascr_bnlocked",
        "--low-branch-bn-mode", "bn_locked",
        "--pair-lambda", "0.05",
        "--pair-delta", "0.05",
        "--synthetic-limit", "8" if smoke else "66",
        "--steps", "2" if smoke else str(args.steps),
        "--model-seed", str(seed),
        "--device", "cpu" if smoke else args.device,
        "--num-workers", "0" if smoke else str(args.num_workers),
        "--log-every", "1" if smoke else "100",
    )


def complete(path: Path, args: argparse.Namespace, seed: int) -> bool:
    config_path = path / "config.json"
    required = (
        path / "summary.csv",
        path / "paired_lambda0_bnlocked" / "model.pt",
        path / "paired_ascr_bnlocked" / "model.pt",
    )
    if not config_path.is_file() or not all(item.is_file() for item in required):
        return False
    config = json.loads(config_path.read_text())
    expected = {
        "model_seed": seed,
        "low_branch_bn_mode": "bn_locked",
        "pair_lambda": 0.05,
        "pair_delta": 0.05,
        "pair_manifest_sha256": sha256_file(args.pair_manifest),
        "frozen_test_used": False,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"completed diagnostic mismatch: {path}: {key}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "five-seed"), required=True)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", default=None)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = sorted(set(args.seed or ((9201,) if args.stage == "smoke" else DEFAULT_SEEDS)))
    commands = [build_command(args, seed) for seed in seeds]
    if args.dry_run:
        for command in commands:
            print(shlex.join(command))
        return
    args.output_root.mkdir(parents=True, exist_ok=True)
    for seed, command in zip(seeds, commands):
        target = output_dir(args.output_root, seed, smoke=args.stage == "smoke")
        if complete(target, args, seed):
            print(f"Reused completed BN-locked diagnostic: {target}", flush=True)
            continue
        if target.exists() and any(target.iterdir()):
            raise RuntimeError(f"incomplete output requires inspection: {target}")
        subprocess.run(command, check=True)
        if not complete(target, args, seed):
            raise RuntimeError(f"training returned without complete artifacts: {target}")
        print(f"Completed BN-locked diagnostic seed {seed}: {target}", flush=True)


if __name__ == "__main__":
    main()
