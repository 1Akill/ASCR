#!/usr/bin/env python
"""Build manuscript-ready ASCR constraint leave-one-out tables."""

from pathlib import Path

import pandas as pd


ROOT = Path("/root/autodl-tmp/dmgr-data/ascr-constraint-leave-one-out-v1")
OUT = Path("/root/code/docs/tables/current")
LABELS = {
    "full_ascr": "Full ASCR",
    "w_o_sparse_hf": "w/o sparse--HF",
    "w_o_component_count": "w/o component count",
    "w_o_x0_dc": r"w/o $x_0$/DC",
    "w_o_contrast": "w/o contrast calibration",
    "w_o_boundary_preservation": "w/o boundary preservation",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(ROOT / "analysis/cpm_summary.csv")
    comparisons = pd.read_csv(ROOT / "analysis/paired_leave_one_out.csv")
    audit = pd.read_csv(ROOT / "audit/three_axis_summary.csv")
    audit = audit[audit.metric.isin([
        "support_background_mae", "support_background_edge_mae",
        "support_background_ssim", "lesion_highpass_p95",
    ])].pivot(index="group", columns="metric", values="mean")
    frame = summary[summary.group.isin(LABELS)].set_index("group").join(audit)
    frame = frame.loc[list(LABELS)].reset_index()
    frame["method_label"] = frame.group.map(LABELS)
    frame.to_csv(
        OUT / "ascr_constraint_leave_one_out.csv", index=False, float_format="%.6f"
    )
    comparisons.to_csv(
        OUT / "ascr_constraint_leave_one_out_contrasts.csv",
        index=False,
        float_format="%.6f",
    )

    rows = []
    for row in frame.itertuples(index=False):
        label = row.method_label
        values = [
            f"{row.cpm_mean:.4f} $\\pm$ {row.cpm_sd:.4f}",
            f"{row.support_background_mae:.5f}",
            f"{row.support_background_edge_mae:.5f}",
            f"{row.support_background_ssim:.4f}",
            f"{row.lesion_highpass_p95:.4f}",
        ]
        if row.group == "full_ascr":
            label = rf"\textbf{{{label}}}"
        rows.append(" & ".join([label, *values]) + r" \\")
    latex = "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Validation-only leave-one-out ablation of the active ASCR constraints. CPM is mean sensitivity at 0.25, 0.5, 1, 2 and 4 false positives per 256$\times$256 evaluation patch across five paired detector-training seeds. Generation metrics are means over 66 locked synthesis pairs. No full-versus-ablation CPM comparison remained significant after Holm correction across the five prespecified tests.}",
        r"\label{tab:constraint_leave_one_out}",
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"Configuration & CPM $\uparrow$ & Background MAE $\downarrow$ & Edge MAE $\downarrow$ & SSIM $\uparrow$ & High-pass p95 $\downarrow$ \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        r"\end{table*}", "",
    ])
    (OUT / "ascr_constraint_leave_one_out.tex").write_text(latex, encoding="utf-8")


if __name__ == "__main__":
    main()
