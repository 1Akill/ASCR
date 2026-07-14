#!/usr/bin/env python
"""Run the locked Paired-ASCR v1 validation grid without frozen-test access."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from scripts.run_paired_ascr_experiment import sha256_file, verify_existing_pairs


EPSILONS = (2, 4, 8)
DELTAS = (0.01, 0.05, 0.10)
LAMBDAS = (0.01, 0.05, 0.10, 0.50)
DEFAULT_SEEDS = (9201, 9202, 9203, 9204, 9205)


@dataclass(frozen=True)
class TrainTask:
    epsilon: int
    delta: float
    pair_lambda: float
    seed: int
    pair_manifest: Path
    output_dir: Path
    command: tuple[str, ...]


def pair_dir(output_root: Path, epsilon: int, synthetic_limit: int) -> Path:
    return output_root / f"pairs_eps{epsilon}_n{synthetic_limit}"


def train_dir(output_root: Path, epsilon: int, delta: float, pair_lambda: float, seed: int) -> Path:
    return output_root / f"train_eps{epsilon}_d{delta:g}_l{pair_lambda:g}_seed{seed}"


def build_pair_command(args: argparse.Namespace, epsilon: int) -> tuple[str, ...]:
    scripts = Path(__file__).resolve().parent
    output = pair_dir(args.output_root, epsilon, args.synthetic_limit)
    return (
        sys.executable,
        str(scripts / "generate_paired_ascr_counterfactuals.py"),
        "--ascr-manifest", str(args.ascr_manifest),
        "--probe-checkpoint", str(args.probe_checkpoint),
        "--output-dir", str(output),
        "--epsilon-over-255", str(epsilon),
        "--ring-width", "8",
        "--pgd-steps", "10",
        "--limit", str(args.synthetic_limit),
        "--device", args.device,
    )


def build_tasks(args: argparse.Namespace) -> list[TrainTask]:
    scripts = Path(__file__).resolve().parent
    tasks: list[TrainTask] = []
    for epsilon in EPSILONS:
        manifest = pair_dir(args.output_root, epsilon, args.synthetic_limit) / "manifest.csv"
        for delta in DELTAS:
            for pair_lambda in LAMBDAS:
                for seed in args.seed:
                    output = train_dir(args.output_root, epsilon, delta, pair_lambda, seed)
                    command = (
                        sys.executable,
                        str(scripts / "train_paired_ascr.py"),
                        "--global-manifest", str(args.global_manifest),
                        "--local-manifest", str(args.local_manifest),
                        "--pair-manifest", str(manifest),
                        "--output-dir", str(output),
                        "--condition", "paired_ascr",
                        "--pair-lambda", str(pair_lambda),
                        "--pair-delta", str(delta),
                        "--synthetic-limit", str(args.synthetic_limit),
                        "--steps", str(args.steps),
                        "--model-seed", str(seed),
                        "--device", args.device,
                        "--num-workers", str(args.num_workers),
                        "--log-every", "100",
                    )
                    tasks.append(
                        TrainTask(
                            epsilon=epsilon,
                            delta=delta,
                            pair_lambda=pair_lambda,
                            seed=seed,
                            pair_manifest=manifest,
                            output_dir=output,
                            command=command,
                        )
                    )
    return tasks


def _task_complete(task: TrainTask) -> bool:
    summary = task.output_dir / "summary.csv"
    model = task.output_dir / "paired_ascr" / "model.pt"
    config_path = task.output_dir / "config.json"
    if not (summary.is_file() and model.is_file() and config_path.is_file()):
        return False
    config = json.loads(config_path.read_text())
    expected = {
        "model_seed": task.seed,
        "pair_delta": task.delta,
        "pair_lambda": task.pair_lambda,
        "pair_manifest_sha256": sha256_file(task.pair_manifest),
    }
    for key, value in expected.items():
        actual = config.get(key)
        if isinstance(value, float):
            if abs(float(actual) - value) > 1e-12:
                raise ValueError(f"Completed task mismatch {task.output_dir}: {key}={actual!r} != {value!r}")
        elif actual != value:
            raise ValueError(f"Completed task mismatch {task.output_dir}: {key}={actual!r} != {value!r}")
    return True


def _assert_no_partial_output(task: TrainTask) -> None:
    if task.output_dir.exists() and any(task.output_dir.iterdir()) and not _task_complete(task):
        raise RuntimeError(
            f"Incomplete output requires manual inspection before resume: {task.output_dir}"
        )


def _run_task(task: TrainTask) -> tuple[TrainTask, str]:
    if _task_complete(task):
        return task, "reused"
    _assert_no_partial_output(task)
    subprocess.run(task.command, check=True)
    if not _task_complete(task):
        raise RuntimeError(f"Training command returned without complete artifacts: {task.output_dir}")
    return task, "completed"


def _write_registry(path: Path, tasks: list[TrainTask]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("epsilon_over_255", "pair_delta", "pair_lambda", "seed", "status", "output_dir"),
        )
        writer.writeheader()
        for task in tasks:
            writer.writerow(
                {
                    "epsilon_over_255": task.epsilon,
                    "pair_delta": task.delta,
                    "pair_lambda": task.pair_lambda,
                    "seed": task.seed,
                    "status": "complete" if _task_complete(task) else "pending",
                    "output_dir": task.output_dir,
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--ascr-manifest", type=Path, required=True)
    parser.add_argument("--probe-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", default=None)
    parser.add_argument("--synthetic-limit", type=int, default=66)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.seed = sorted(set(args.seed or DEFAULT_SEEDS))
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be positive")
    args.output_root.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(args)
    plan_path = args.output_root / "paired_ascr_grid_plan.csv"

    if args.dry_run:
        for epsilon in EPSILONS:
            print(shlex.join(build_pair_command(args, epsilon)))
        for task in tasks:
            print(shlex.join(task.command))
        print(f"Grid contains {len(tasks)} Paired-ASCR trainings; no commands executed.")
        return

    for epsilon in EPSILONS:
        output = pair_dir(args.output_root, epsilon, args.synthetic_limit)
        manifest = output / "manifest.csv"
        verify_args = argparse.Namespace(
            ascr_manifest=args.ascr_manifest,
            probe_checkpoint=args.probe_checkpoint,
            epsilon_over_255=epsilon,
        )
        if manifest.is_file():
            verify_existing_pairs(output, verify_args, args.synthetic_limit)
            print(f"Reused pair artifact: {output}", flush=True)
        else:
            if output.exists() and any(output.iterdir()):
                raise RuntimeError(f"Incomplete pair output requires manual inspection: {output}")
            subprocess.run(build_pair_command(args, epsilon), check=True)
            verify_existing_pairs(output, verify_args, args.synthetic_limit)
            print(f"Generated pair artifact: {output}", flush=True)

    for task in tasks:
        _assert_no_partial_output(task)
    _write_registry(plan_path, tasks)
    pending = [task for task in tasks if not _task_complete(task)]
    print(f"Grid tasks: total={len(tasks)} reused={len(tasks) - len(pending)} pending={len(pending)}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        futures = [pool.submit(_run_task, task) for task in pending]
        for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            task, status = future.result()
            print(
                f"[{index}/{len(pending)}] {status}: eps={task.epsilon} delta={task.delta:g} "
                f"lambda={task.pair_lambda:g} seed={task.seed}",
                flush=True,
            )
            _write_registry(plan_path, tasks)
    _write_registry(plan_path, tasks)
    print(f"Paired-ASCR validation grid complete: {plan_path}")


if __name__ == "__main__":
    main()
