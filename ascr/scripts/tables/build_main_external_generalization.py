#!/usr/bin/env python
"""Build the combined detection and generation external-generalization table."""

from pathlib import Path

import pandas as pd
from scipy.stats import t, ttest_rel


DATA = Path("/root/autodl-tmp/dmgr-data")
OUT = Path("/root/code/docs/tables/current")
GENERATION_ROOT = DATA / "table2-external-regeneration-v1"
ORDER = [
    "real_only", "lefusion_15k", "gcdm_5k", "no_gradient",
    "original_ascr", "repaired_ascr",
]
LABELS = {
    "real_only": "Real-only", "lefusion_15k": "LeFusion 15k",
    "gcdm_5k": "GCDM 5k", "no_gradient": "Global+Local no-gradient",
    "original_ascr": "Original ASCR", "repaired_ascr": "Repaired ASCR",
}


def load_inbreast() -> pd.DataFrame:
    base = pd.read_csv(
        DATA / "reports/froc/ascr_rectification_repaired_v1_inbreast/per_seed_metrics.csv"
    )[["seed", "method", "inbreast_cpm", "mean_external_fp_per_patch"]]
    extras = []
    for raw_method, method in [("lefusion", "lefusion_15k"), ("gcdm", "gcdm_5k")]:
        metrics = pd.read_csv(
            DATA / f"sota-cbis-v1/{raw_method}/froc_inbreast/froc_metrics.csv"
        )
        positive = metrics[metrics.dataset.eq("inbreast_positive")]
        normal = metrics[metrics.dataset.eq("inbreast_normal")]
        frame = pd.concat(
            [
                positive.groupby("seed").sensitivity.mean().rename("inbreast_cpm"),
                normal.groupby("seed").nonlesion_fp_per_image.mean().rename(
                    "mean_external_fp_per_patch"
                ),
            ],
            axis=1,
        ).reset_index()
        frame["method"] = method
        extras.append(frame)
    return pd.concat([base, *extras], ignore_index=True)


def summarize() -> pd.DataFrame:
    ib = load_inbreast()
    vd = pd.read_csv(
        DATA / "reports/froc/vindr_external_frozen_v1/analysis/per_seed_metrics.csv"
    )[["seed", "method", "vindr_cpm", "mean_external_fp_per_patch"]]
    ib["method"] = ib.method.replace({"lefusion": "lefusion_15k", "gcdm": "gcdm_5k"})
    vd["method"] = vd.method.replace({"lefusion": "lefusion_15k", "gcdm": "gcdm_5k"})
    ib_summary = ib.groupby("method").agg(
        inbreast_cpm_mean=("inbreast_cpm", "mean"),
        inbreast_cpm_std=("inbreast_cpm", "std"),
        inbreast_normal_fp_mean=("mean_external_fp_per_patch", "mean"),
        inbreast_normal_fp_std=("mean_external_fp_per_patch", "std"),
    )
    vd_summary = vd.groupby("method").agg(
        vindr_cpm_mean=("vindr_cpm", "mean"),
        vindr_cpm_std=("vindr_cpm", "std"),
        vindr_normal_fp_mean=("mean_external_fp_per_patch", "mean"),
        vindr_normal_fp_std=("mean_external_fp_per_patch", "std"),
    )
    return ib_summary.join(vd_summary).loc[ORDER].reset_index()


def _holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def paired_external_comparisons() -> pd.DataFrame:
    datasets = {
        "INbreast": (load_inbreast(), "inbreast_cpm"),
        "VinDr-Mammo": (
            pd.read_csv(
                DATA / "reports/froc/vindr_external_frozen_v1/analysis/per_seed_metrics.csv"
            ).assign(
                method=lambda frame: frame.method.replace(
                    {"lefusion": "lefusion_15k", "gcdm": "gcdm_5k"}
                )
            ),
            "vindr_cpm",
        ),
    }
    rows = []
    for dataset, (frame, metric) in datasets.items():
        pivot = frame.pivot(index="seed", columns="method", values=metric)
        dataset_rows = []
        for comparator in ("real_only", "lefusion_15k", "gcdm_5k"):
            delta = (pivot["repaired_ascr"] - pivot[comparator]).dropna()
            half_width = (
                t.ppf(0.975, len(delta) - 1)
                * delta.std(ddof=1)
                / len(delta) ** 0.5
            )
            dataset_rows.append({
                "dataset": dataset,
                "contrast": f"repaired_ascr_minus_{comparator}",
                "n_seeds": len(delta),
                "mean_delta_cpm": delta.mean(),
                "ci95_low": delta.mean() - half_width,
                "ci95_high": delta.mean() + half_width,
                "p_two_sided": ttest_rel(
                    pivot["repaired_ascr"], pivot[comparator], nan_policy="omit"
                ).pvalue,
                "ascr_wins": int((delta > 0).sum()),
            })
        adjusted = _holm_adjust([row["p_two_sided"] for row in dataset_rows])
        for row, p_holm in zip(dataset_rows, adjusted):
            row["p_holm"] = p_holm
            row["holm_significant_0_05"] = p_holm < 0.05
            rows.append(row)
    return pd.DataFrame(rows)


def load_generation_metrics(dataset: str) -> pd.DataFrame:
    root = GENERATION_ROOT / dataset / "generation_metrics"
    quality = pd.read_csv(root / "distribution_quality.csv").rename(
        columns={"group": "method"}
    )
    location = pd.read_csv(root / "lesion_location_summary.csv")
    location = location.pivot(index="group", columns="metric", values="mean").reset_index()
    location = location.rename(columns={"group": "method"})
    return quality.merge(location, on="method", validate="one_to_one")


def build_expanded() -> pd.DataFrame:
    detection = summarize().set_index("method")
    rows = []
    for dataset in ("inbreast", "vindr"):
        generation = load_generation_metrics(dataset).set_index("method")
        for method in ORDER:
            row = {
                "dataset": "INbreast" if dataset == "inbreast" else "VinDr-Mammo",
                "method": method,
                "method_label": LABELS[method],
                "cpm_mean": detection.loc[method, f"{dataset}_cpm_mean"],
                "cpm_std": detection.loc[method, f"{dataset}_cpm_std"],
                "normal_fp_mean": detection.loc[method, f"{dataset}_normal_fp_mean"],
                "normal_fp_std": detection.loc[method, f"{dataset}_normal_fp_std"],
                "frd_v1": pd.NA,
                "fid_clean": pd.NA,
                "lesion_iou": pd.NA,
                "component_recall": pd.NA,
                "mask_spill_ratio": pd.NA,
            }
            if method != "real_only":
                values = generation.loc[method]
                for column in (
                    "frd_v1", "fid_clean", "lesion_iou",
                    "component_recall", "mask_spill_ratio",
                ):
                    row[column] = values[column]
            rows.append(row)
    return pd.DataFrame(rows)


def _best_methods(frame: pd.DataFrame, dataset: str) -> dict[str, str]:
    subset = frame[frame.dataset.eq(dataset)].dropna(subset=["frd_v1"])
    detection_subset = frame[frame.dataset.eq(dataset)]
    return {
        "cpm_mean": detection_subset.loc[detection_subset.cpm_mean.idxmax(), "method"],
        "normal_fp_mean": detection_subset.loc[detection_subset.normal_fp_mean.idxmin(), "method"],
        "frd_v1": subset.loc[subset.frd_v1.idxmin(), "method"],
        "fid_clean": subset.loc[subset.fid_clean.idxmin(), "method"],
        "lesion_iou": subset.loc[subset.lesion_iou.idxmax(), "method"],
        "component_recall": subset.loc[subset.component_recall.idxmax(), "method"],
        "mask_spill_ratio": subset.loc[subset.mask_spill_ratio.idxmin(), "method"],
    }


def _format(value: object, digits: int, bold: bool) -> str:
    if pd.isna(value):
        return "--"
    text = f"{float(value):.{digits}f}"
    return rf"\textbf{{{text}}}" if bold else text


def _format_mean_std(mean: float, std: float, digits: int, bold: bool) -> str:
    text = f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"
    return rf"\textbf{{{text}}}" if bold else text


def write_latex(frame: pd.DataFrame) -> None:
    rows = []
    for dataset in ("INbreast", "VinDr-Mammo"):
        best = _best_methods(frame, dataset)
        subset = frame[frame.dataset.eq(dataset)]
        for index, row in enumerate(subset.itertuples(index=False)):
            dataset_cell = rf"\multirow{{6}}{{*}}{{{dataset}}}" if index == 0 else ""
            label = row.method_label
            if row.method == "repaired_ascr":
                label = rf"\textbf{{{label}}}"
            cpm = _format_mean_std(
                row.cpm_mean, row.cpm_std, 3, best["cpm_mean"] == row.method
            )
            fp = _format_mean_std(
                row.normal_fp_mean, row.normal_fp_std, 2,
                best["normal_fp_mean"] == row.method,
            )
            values = [
                cpm,
                fp,
                _format(row.frd_v1, 2, best["frd_v1"] == row.method),
                _format(row.fid_clean, 1, best["fid_clean"] == row.method),
                _format(row.lesion_iou, 3, best["lesion_iou"] == row.method),
                _format(
                    row.component_recall, 3,
                    best["component_recall"] == row.method,
                ),
                _format(
                    row.mask_spill_ratio, 3,
                    best["mask_spill_ratio"] == row.method,
                ),
            ]
            rows.append(" & ".join([dataset_cell, label, *values]) + r" \\")
        if dataset == "INbreast":
            rows.append(r"\midrule")
    latex = "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\caption{External detection generalization and generation quality. CPM and normal FP are mean $\pm$ s.d. across five fixed detector seeds under CBIS-DDSM-calibrated frozen thresholds. Generation metrics use 54 patient-locked samples per external dataset; Real-only has no synthetic outputs. Lower is better for FP, FRD, FID and Spill; higher is better for CPM, IoU and Recall.}",
        r"\label{tab:external_generalization}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}", r"\toprule",
        r"Dataset & Method & CPM $\uparrow$ & Normal FP $\downarrow$ & FRD $\downarrow$ & FID $\downarrow$ & IoU $\uparrow$ & Recall $\uparrow$ & Spill $\downarrow$ \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}%", r"}",
        r"\par\vspace{2pt}\scriptsize VinDr location scores quantify control relative to the official box-derived locked local prior, not pixel-level ground-truth segmentation.",
        r"\end{table*}", "",
    ])
    (OUT / "main_external_generalization.tex").write_text(latex, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = build_expanded()
    frame.to_csv(OUT / "main_external_generalization.csv", index=False, float_format="%.6f")
    paired_external_comparisons().to_csv(
        OUT / "main_external_paired_comparisons.csv",
        index=False,
        float_format="%.6f",
    )
    write_latex(frame)
    print(f"Wrote external-generalization table to {OUT}")


if __name__ == "__main__":
    main()
