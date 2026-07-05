#!/usr/bin/env python
"""Run no-GPU diagnostics before medical generation experiments."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401
from dmgr_medical.diagnostics import (
    build_gpu_comparison_commands,
    diagnose_local_patches,
    summarize_training_log,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _render_markdown(result: dict[str, object]) -> str:
    local = result["local_patch_diagnostics"]
    logs = result["training_logs"]
    commands = result["gpu_comparison_commands"]
    lines = [
        "# Generation Readiness Diagnostics",
        "",
        "This report is produced in no-GPU mode. It is for data and pipeline diagnostics only; it does not establish generation quality.",
        "",
        "## Local Patch Data",
        "",
    ]
    for split, summary in local["splits"].items():
        metrics = summary["metrics"]
        lines.extend(
            [
                f"### {split}",
                "",
                f"- Available patches: {summary['available_count']}",
                f"- Sampled patches: {summary['sample_count']}",
                f"- Bright spot count mean: {metrics['bright_spot_count']['mean']:.6g}",
                f"- Laplacian variance mean: {metrics['laplacian_variance']['mean']:.6g}",
                f"- High-frequency ratio mean: {metrics['high_frequency_ratio']['mean']:.6g}",
                "",
            ]
        )
    lines.extend(["## Training Logs", ""])
    for branch, summary in logs.items():
        train = summary["train_loss"]
        val = summary["val_loss"]
        lines.extend(
            [
                f"### {branch}",
                "",
                f"- Steps: {summary['steps']['first']} -> {summary['steps']['last']} ({summary['steps']['count']} log rows)",
                f"- Train loss first/last: {train.get('first')} -> {train.get('last')}",
                f"- Train last_over_first: {train.get('last_over_first')}",
                f"- Val count: {val.get('count')}",
                f"- Best val: {val.get('best')} at step {val.get('best_step')}",
                "",
            ]
        )
    lines.extend(["## GPU Commands To Run Later", ""])
    for branch, branch_commands in commands.items():
        lines.extend([f"### {branch}", ""])
        for name, command in branch_commands.items():
            lines.extend([f"#### {name}", "", "```bash", command, "```", ""])
    return "\n".join(lines)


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
        "--global-log",
        type=Path,
        default=data_root / "training/global-256/metrics.jsonl",
    )
    parser.add_argument(
        "--local-log",
        type=Path,
        default=data_root / "training/local-80-v3b/metrics.jsonl",
    )
    parser.add_argument(
        "--global-checkpoint",
        type=Path,
        default=data_root / "training/global-256/checkpoints/step_0050000.pt",
    )
    parser.add_argument(
        "--local-checkpoint",
        type=Path,
        default=data_root / "training/local-80-v3b/checkpoints/step_0032000.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_root / "diagnostics/no-gpu-readiness",
    )
    parser.add_argument("--max-local-patches", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu-num-samples", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    local = diagnose_local_patches(
        args.manifest,
        args.output_dir,
        max_per_split=args.max_local_patches,
        seed=args.seed,
    )
    logs = {
        "global": summarize_training_log(args.global_log, "global"),
        "local": summarize_training_log(args.local_log, "local"),
    }
    commands = {
        "global": build_gpu_comparison_commands(
            args.global_checkpoint,
            args.output_dir / "gpu-sampling",
            "global",
            args.gpu_num_samples,
            4,
            4201,
        ),
        "local": build_gpu_comparison_commands(
            args.local_checkpoint,
            args.output_dir / "gpu-sampling",
            "local",
            args.gpu_num_samples,
            16,
            4301,
        ),
    }
    result = {
        "local_patch_diagnostics": local,
        "training_logs": logs,
        "gpu_comparison_commands": commands,
    }
    _write_json(args.output_dir / "diagnostics.json", result)
    (args.output_dir / "report.md").write_text(
        _render_markdown(result), encoding="utf-8"
    )
    print(f"Saved no-GPU diagnostics to {args.output_dir}")


if __name__ == "__main__":
    main()
