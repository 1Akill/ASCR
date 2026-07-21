#!/usr/bin/env python
"""Run the validation-only downstream external-FP repair screen."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from scripts.run_ascr_mechanism_ablation import load_protocol


SCRIPT_DIR = Path(__file__).resolve().parent


def load_screen(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    screen = yaml.safe_load(path.read_text(encoding="utf-8"))
    if screen.get("status") != "ready_to_run":
        raise ValueError("external-FP repair protocol must be ready_to_run")
    if screen.get("evaluation_scope") != "validation_only":
        raise ValueError("external-FP repair selection must remain validation_only")
    base = load_protocol(Path(screen["base_protocol"]))
    return screen, base


def _run(command: list[str]) -> None:
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def train_command(
    screen: dict[str, Any],
    base: dict[str, Any],
    root: Path,
    *,
    group: str,
    seed: int,
    device: str,
    workers: int,
) -> list[str]:
    cfg = screen["candidates"][group]
    inputs, downstream = base["inputs"], base["downstream"]
    steps = int(screen["diagnostic"]["steps"])
    command = [
        sys.executable,
        str(SCRIPT_DIR / "train_downstream_patch_classifier.py"),
        "--global-manifest", inputs["global_manifest"],
        "--local-manifest", inputs["local_manifest"],
        "--copy-paste-manifest", inputs["copy_paste_manifest"],
        "--simple-insert-manifest", inputs["simple_insert_manifest"],
        "--ascr-manifest", inputs["canonical_ascr_manifest"],
        "--extra-synthetic-manifest", f"{group}={screen['synthetic_manifest']}",
        "--include-group", group,
        "--output-dir", str(root / "downstream" / group / f"seed{seed}"),
        "--synthetic-limit", str(downstream["synthetic_limit"]),
        "--steps", str(steps),
        "--batch-size", str(downstream["batch_size"]),
        "--eval-batch-size", str(downstream["eval_batch_size"]),
        "--lr", str(downstream["lr"]),
        "--weight-decay", str(downstream["weight_decay"]),
        "--seed", str(downstream["sampler_seed"]),
        "--model-seed", str(seed),
        "--sampler-seed", str(downstream["sampler_seed"]),
        "--augmentation-seed", str(downstream["augmentation_seed"]),
        "--negative-crop-seed", str(downstream["negative_crop_seed"]),
        "--random-translate-px", str(downstream["random_translate_px"]),
        "--random-intensity-shift", str(downstream["random_intensity_shift"]),
        "--random-contrast", str(downstream["random_contrast"]),
        "--random-noise-std", str(downstream["random_noise_std"]),
        "--random-gamma-min", str(downstream["random_gamma_min"]),
        "--random-gamma-max", str(downstream["random_gamma_max"]),
        "--photometric-probability", str(downstream["photometric_probability"]),
        "--negative-photometric-scale", str(downstream["negative_photometric_scale"]),
        "--synthetic-positive-per-batch", str(cfg["synthetic_positive_per_batch"]),
        "--synthetic-loss-weight", str(cfg["synthetic_loss_weight"]),
        "--num-workers", str(workers),
        "--device", device,
    ]
    if cfg["fresh_augmentation_per_draw"]:
        command.append("--fresh-augmentation-per-draw")
    if cfg.get("fresh_negative_augmentation_per_draw", False):
        command.append("--fresh-negative-augmentation-per-draw")
    if float(cfg.get("scanner_consistency_weight", 0.0)) > 0.0:
        command += [
            "--scanner-consistency-weight",
            str(cfg["scanner_consistency_weight"]),
            "--scanner-consistency-margin",
            str(cfg.get("scanner_consistency_margin", 0.1)),
            "--scanner-positive-consistency-multiplier",
            str(cfg.get("scanner_positive_consistency_multiplier", 1.0)),
            "--random-blur-sigma-min",
            str(cfg.get("random_blur_sigma_min", 0.0)),
            "--random-blur-sigma-max",
            str(cfg.get("random_blur_sigma_max", 0.0)),
            "--random-blur-probability",
            str(cfg.get("random_blur_probability", 0.0)),
        ]
    if cfg["source_balanced_batches"]:
        command.append("--source-balanced-batches")
    return command


def run_dirs(
    screen: dict[str, Any],
    root: Path,
    seeds: list[int],
    candidates: list[str] | None = None,
) -> list[Path]:
    groups = candidates or list(screen["candidates"])
    return [
        root / "downstream" / group / f"seed{seed}"
        for seed in seeds
        for group in groups
    ]


def froc_command(
    screen: dict[str, Any],
    base: dict[str, Any],
    root: Path,
    seeds: list[int],
    candidates: list[str],
    device: str,
) -> list[str]:
    command = [
        sys.executable,
        str(SCRIPT_DIR / "evaluate_froc.py"),
        "--global-manifest", base["inputs"]["global_manifest"],
        "--normal-split", "val",
        "--positive-manifest",
        f"cbis_val={base['inputs']['cbis_val_positive_manifest']}",
        "--main-dataset", "cbis_val",
        "--output-dir", str(root / "froc"),
        "--crop-size", "80",
        "--stride", "32",
        "--batch-size", "512",
        "--nms-iou", "0.3",
        "--component-filter", "light",
        "--device", device,
    ]
    for path in run_dirs(screen, root, seeds, candidates):
        command += ["--run-dir", str(path)]
    for target in (0.25, 0.5, 1.0, 2.0, 4.0):
        command += ["--fp-target", str(target)]
    for group in candidates:
        command += ["--group", group]
    return command


def stress_command(
    screen: dict[str, Any],
    base: dict[str, Any],
    root: Path,
    seeds: list[int],
    candidates: list[str],
    device: str,
) -> list[str]:
    command = [
        sys.executable,
        str(SCRIPT_DIR / "evaluate_scanner_stress_fp.py"),
        "--global-manifest", base["inputs"]["global_manifest"],
        "--output-dir", str(root / "scanner_stress"),
        "--fp-target", str(screen["selection_gate"]["stress_fp_target"]),
        "--device", device,
    ]
    for path in run_dirs(screen, root, seeds, candidates):
        command += ["--run-dir", str(path)]
    for group in candidates:
        command += ["--group", group]
    if positive_manifest := screen.get("positive_stress_manifest"):
        command += ["--positive-manifest", str(positive_manifest)]
        for target in screen.get("positive_stress_fp_targets", (0.25, 0.5, 1.0, 2.0, 4.0)):
            command += ["--positive-fp-target", str(target)]
    return command


def analyze(screen: dict[str, Any], root: Path) -> None:
    froc = pd.read_csv(root / "froc" / "froc_metrics.csv")
    positive = froc[
        froc["dataset"].eq("cbis_val") & froc["dataset_type"].eq("positive")
    ]
    cpm = (
        positive.groupby(["seed", "group"], as_index=False)["sensitivity"]
        .mean()
        .rename(columns={"sensitivity": "cpm"})
    )
    stress = pd.read_csv(root / "scanner_stress" / "scanner_stress_summary.csv")
    per_seed = cpm.merge(stress, on=["seed", "group"], how="inner")
    summary = (
        per_seed.groupby("group", as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            cpm_mean=("cpm", "mean"),
            worst_stress_fp_mean=("worst_stress_fp", "mean"),
            mean_stress_fp_mean=("mean_stress_fp", "mean"),
            **(
                {
                    "clean_cpm_mean": ("clean_cpm", "mean"),
                    "mean_stress_cpm_mean": ("mean_stress_cpm", "mean"),
                    "worst_stress_cpm_mean": ("worst_stress_cpm", "mean"),
                    "worst_stress_cpm_drop_from_clean_mean": (
                        "worst_stress_cpm_drop_from_clean",
                        "mean",
                    ),
                }
                if "worst_stress_cpm" in per_seed.columns
                else {}
            ),
        )
    )
    gate = screen["selection_gate"]
    reference = str(gate["reference"])
    ref = summary[summary["group"].eq(reference)]
    if len(ref) != 1:
        raise ValueError("selection reference is missing from completed results")
    ref_cpm = float(ref.iloc[0]["cpm_mean"])
    ref_stress = float(ref.iloc[0]["worst_stress_fp_mean"])
    summary["delta_cpm_vs_legacy"] = summary["cpm_mean"] - ref_cpm
    summary["delta_worst_stress_fp_vs_legacy"] = (
        summary["worst_stress_fp_mean"] - ref_stress
    )
    selection_passed = (
        summary["delta_cpm_vs_legacy"].ge(-float(gate["maximum_cpm_drop"]))
        & summary["delta_worst_stress_fp_vs_legacy"].lt(0.0)
        & ~summary["group"].eq(reference)
    )
    if "worst_stress_cpm_mean" in summary.columns:
        ref_positive_stress = float(ref.iloc[0]["worst_stress_cpm_mean"])
        summary["delta_worst_stress_cpm_vs_legacy"] = (
            summary["worst_stress_cpm_mean"] - ref_positive_stress
        )
        selection_passed &= summary["delta_worst_stress_cpm_vs_legacy"].ge(
            -float(gate["maximum_worst_stress_cpm_drop"])
        )
        if "maximum_mean_stress_cpm_drop" in gate:
            ref_mean_positive_stress = float(ref.iloc[0]["mean_stress_cpm_mean"])
            summary["delta_mean_stress_cpm_vs_legacy"] = (
                summary["mean_stress_cpm_mean"] - ref_mean_positive_stress
            )
            selection_passed &= summary["delta_mean_stress_cpm_vs_legacy"].ge(
                -float(gate["maximum_mean_stress_cpm_drop"])
            )
        if "maximum_stress_cpm_drop_from_clean" in gate:
            selection_passed &= summary[
                "worst_stress_cpm_drop_from_clean_mean"
            ].ge(-float(gate["maximum_stress_cpm_drop_from_clean"]))
    summary["selection_gate_passed"] = selection_passed
    eligible = summary[summary["selection_gate_passed"]]
    if "worst_stress_cpm_mean" in summary.columns:
        eligible = eligible.sort_values(
            ["worst_stress_cpm_mean", "cpm_mean", "worst_stress_fp_mean"],
            ascending=[False, False, True],
        )
    else:
        eligible = eligible.sort_values(
            ["worst_stress_fp_mean", "cpm_mean"], ascending=[True, False]
        )
    summary["recommended"] = False
    if not eligible.empty:
        summary.loc[summary["group"].eq(eligible.iloc[0]["group"]), "recommended"] = True
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(output / "per_seed_metrics.csv", index=False)
    summary.to_csv(output / "candidate_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--stage", choices=("train", "froc", "stress", "analyze"), required=True)
    parser.add_argument(
        "--model-seed",
        type=int,
        action="append",
        help="Model seed; repeat this option to train or evaluate multiple seeds.",
    )
    parser.add_argument("--candidate", action="append")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    screen, base = load_screen(args.protocol)
    root = args.output_root or Path(screen["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    default_seed = int(screen["diagnostic"]["model_seed"])
    seeds = args.model_seed or [default_seed]
    candidates = args.candidate or list(screen["candidates"])
    if unknown := set(candidates) - set(screen["candidates"]):
        raise ValueError(f"unknown candidate(s): {sorted(unknown)}")
    if args.stage == "train":
        for seed in seeds:
            for group in candidates:
                _run(
                    train_command(
                        screen,
                        base,
                        root,
                        group=group,
                        seed=seed,
                        device=args.device,
                        workers=args.num_workers,
                    )
                )
        return
    if args.stage == "froc":
        _run(froc_command(screen, base, root, seeds, candidates, args.device))
    elif args.stage == "stress":
        _run(stress_command(screen, base, root, seeds, candidates, args.device))
    else:
        analyze(screen, root)


if __name__ == "__main__":
    main()
