"""Human-readable reports for downstream patch experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def write_report(results: list[dict[str, object]], output_dir: Path, args: argparse.Namespace) -> None:
    frame = pd.DataFrame(results)
    frame.to_csv(output_dir / "summary.csv", index=False)
    columns = ["group", "train_positive", "train_negative", "train_synthetic_positive",
        "val_auc", "val_average_precision", "val_recall_at_0_5",
        "val_normal_patch_fp_rate_at_0_5", "val_sensitivity_at_fpr_5pct",
        "val_balanced_accuracy_at_0_5"]
    with (output_dir / "report.md").open("w") as handle:
        handle.write("# Downstream Patch Classification v1\n\n")
        handle.write("## Fixed Training Setting\n\n")
        handle.write("- Task: 80x80 lesion patch classification.\n")
        handle.write(f"- Seed: {args.seed}\n- Steps: {args.steps}\n- Batch size: {args.batch_size}\n")
        handle.write(f"- Optimizer: AdamW, lr={args.lr}, weight_decay={args.weight_decay}\n")
        handle.write("- Validation: real Local validation positives + real Global validation normal crops.\n")
        handle.write("- All groups use the same model, validation set, seed, optimizer, steps, and evaluation script.\n\n")
        handle.write("## Results\n\n")
        handle.write("| Group | Train + | Train - | Synthetic + | AUC | AP | Recall@0.5 | Normal FP@0.5 | Sens@FPR<=5% | BalAcc@0.5 |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for _, row in frame[columns].iterrows():
            handle.write("| {group} | {train_positive:.0f} | {train_negative:.0f} | "
                "{train_synthetic_positive:.0f} | {val_auc:.4f} | {val_average_precision:.4f} | "
                "{val_recall_at_0_5:.4f} | {val_normal_patch_fp_rate_at_0_5:.4f} | "
                "{val_sensitivity_at_fpr_5pct:.4f} | {val_balanced_accuracy_at_0_5:.4f} |\n".format(**row.to_dict()))
        handle.write("\n## Interpretation Notes\n\n")
        handle.write("- This is a small downstream sanity experiment, not the final detector.\n")
        handle.write("- Real-only has no synthetic positives; augmented groups add exactly the same number of synthetic positives.\n")
        handle.write("- The most important early signal is whether recall/sensitivity improves without raising normal patch FP.\n")
