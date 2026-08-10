#!/usr/bin/env python
"""Build the single-block frozen CBIS main table with paired statistics."""

from pathlib import Path

import pandas as pd
from scipy.stats import t, ttest_rel


DATA = Path("/root/autodl-tmp/dmgr-data")
OUT = Path("/root/code/docs/tables/current")
SOURCES = {
    "core": DATA / "reports/froc/cbis_frozen_test_v1/core/froc_metrics.csv",
    "copy_paste_v2": DATA / "reports/froc/cbis_frozen_test_v1/copy_paste_v2/froc_metrics.csv",
    "spade": DATA / "reports/froc/cbis_frozen_test_v1/spade/froc_metrics.csv",
    "ddpm_inpainting": DATA / "reports/froc/cbis_frozen_test_v1/ddpm_inpainting/froc_metrics.csv",
    "repaired": DATA / "ascr-rectification-diagnosis-v1/frozen_test/froc_metrics.csv",
    "lefusion_15k": DATA / "sota-cbis-v1/lefusion/froc_frozen_test_normal1136/froc_metrics.csv",
    "gcdm_5k": DATA / "sota-cbis-v1/gcdm/froc_frozen_test_normal1136/froc_metrics.csv",
}
ALIASES = {
    "real_only_oversampled": "real_only_positive_oversampling",
    "ascr": "original_ascr",
    "rect_step_020": "repaired_ascr",
    "lefusion": "lefusion_15k",
    "gcdm": "gcdm_5k",
    "copy_paste": "copy_paste_v2",
}
LABELS = {
    "repaired_ascr": "Repaired ASCR, step 0.20",
    "original_ascr": "Original ASCR, step 0.40",
    "lefusion_15k": r"LeFusion 15k$^{\dagger}$",
    "gcdm_5k": r"GCDM 5k$^{\ddagger}$",
    "spade": "SPADE",
    "real_only_positive_oversampling": "Positive oversampling",
    "poisson_blending": "Poisson blending",
    "simple_insert": "Simple insertion",
    "copy_paste_v2": "Copy-Paste",
    "ddpm_inpainting": "DDPM Inpainting",
    "real_only": "Real-only",
}


def load_per_seed_cpm() -> pd.DataFrame:
    frames = []
    for source, path in SOURCES.items():
        frame = pd.read_csv(path)
        frame = frame[
            frame.dataset.eq("cbis_test") & frame.dataset_type.eq("positive")
        ].copy()
        if source == "core":
            # The repaired-diagnosis export is the canonical source for ASCR.
            frame = frame[~frame.group.eq("ascr")]
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined["method"] = combined.group.replace(ALIASES)
    return combined.groupby(["seed", "method"]).sensitivity.mean().unstack("method")


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    real = per_seed["real_only"]
    rows = []
    for method in LABELS:
        values = per_seed[method]
        row = {
            "method": method,
            "cpm_mean": values.mean(),
            "cpm_std": values.std(ddof=1),
            "delta_cpm": pd.NA,
            "seed_ci95_low": pd.NA,
            "seed_ci95_high": pd.NA,
            "p_two_sided": pd.NA,
            "n_seeds": int(values.notna().sum()),
        }
        if method != "real_only":
            delta = (values - real).dropna()
            half_width = t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / len(delta) ** 0.5
            row.update({
                "delta_cpm": delta.mean(),
                "seed_ci95_low": delta.mean() - half_width,
                "seed_ci95_high": delta.mean() + half_width,
                "p_two_sided": ttest_rel(values, real, nan_policy="omit").pvalue,
            })
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cpm_mean", ascending=False).reset_index(drop=True)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-adjusted p-values in the original comparison order."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def synthesis_contrasts(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Compare repaired ASCR with the three prespecified synthesis baselines."""
    rows = []
    for method in ("spade", "lefusion_15k", "gcdm_5k"):
        delta = (per_seed["repaired_ascr"] - per_seed[method]).dropna()
        half_width = (
            t.ppf(0.975, len(delta) - 1)
            * delta.std(ddof=1)
            / len(delta) ** 0.5
        )
        rows.append({
            "contrast": f"repaired_ascr_minus_{method}",
            "n_seeds": len(delta),
            "mean_delta_cpm": delta.mean(),
            "ci95_low": delta.mean() - half_width,
            "ci95_high": delta.mean() + half_width,
            "p_two_sided": ttest_rel(
                per_seed["repaired_ascr"], per_seed[method], nan_policy="omit"
            ).pvalue,
            "ascr_wins": int((delta > 0).sum()),
        })
    frame = pd.DataFrame(rows)
    frame["p_holm"] = holm_adjust(frame["p_two_sided"].tolist())
    frame["holm_significant_0_05"] = frame["p_holm"] < 0.05
    return frame


def signed(value: float) -> str:
    return f"{value:+.4f}"


def write_latex(frame: pd.DataFrame) -> None:
    rows = []
    best_cpm = float(frame["cpm_mean"].max())
    for row in frame.itertuples(index=False):
        label = LABELS[row.method]
        cpm = f"{row.cpm_mean:.4f} \\pm {row.cpm_std:.4f}"
        if row.method == "real_only":
            delta, interval, p_value = "--", "--", "--"
        else:
            delta = signed(float(row.delta_cpm))
            interval = (
                f"[{signed(float(row.seed_ci95_low))},"
                f"{signed(float(row.seed_ci95_high))}]"
            )
            p_value = f"{float(row.p_two_sided):.4f}"
        if row.method == "repaired_ascr":
            label = rf"\textbf{{{label}}}"
        if abs(float(row.cpm_mean) - best_cpm) < 1e-12:
            cpm = rf"\mathbf{{{cpm}}}"
        rows.append(
            f"{label} & ${cpm}$ & ${delta}$ & ${interval}$ & ${p_value}$ " + r"\\"
        )
    latex = "\n".join([
        r"% Requires: \usepackage{booktabs}",
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Frozen CBIS-DDSM microcalcification detection. CPM is the mean sensitivity at 0.25, 0.5, 1, 2 and 4 false positives per 256$\times$256 evaluation patch. Values are mean $\pm$ s.d. across five paired Small CNN seeds. $\Delta$CPM, seed confidence intervals and two-sided paired $P$ values are calculated against Real-only.}",
        r"\label{tab:frozen_cbis_expanded}",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Method & CPM $\uparrow$ & $\Delta$CPM & Seed 95\% CI & $P$ value \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        r"\vspace{2pt}",
        r"\parbox{0.98\linewidth}{\footnotesize $^{\dagger}$Official 3D core with a repeated-depth 2.5D CBIS adaptation; checkpoint selected by training loss. $^{\ddagger}$Last finite checkpoint before the adapted GCDM run became non-finite at step 5812. No multiple-comparison correction is applied; the repaired-ASCR versus Real-only contrast is the primary comparison.}",
        r"\end{table*}", "",
    ])
    (OUT / "main_frozen_cbis_expanded.tex").write_text(latex, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed = load_per_seed_cpm()
    frame = summarize(per_seed)
    frame.to_csv(OUT / "main_frozen_cbis_expanded.csv", index=False, float_format="%.6f")
    synthesis_contrasts(per_seed).to_csv(
        OUT / "main_frozen_cbis_synthesis_contrasts.csv",
        index=False,
        float_format="%.6f",
    )
    write_latex(frame)
    print(f"Wrote expanded frozen-CBIS table to {OUT}")


if __name__ == "__main__":
    main()
