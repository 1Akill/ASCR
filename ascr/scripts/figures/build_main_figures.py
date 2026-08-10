#!/usr/bin/env python
"""Build the five manuscript main figures from frozen project artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path("/root/code")
DATA = Path("/root/autodl-tmp/dmgr-data")
OUT = ROOT / "archive/figures/python_qa_legacy"
COLORS = {
    "real_only": "#6B7280", "spade": "#9CA3AF", "lefusion_15k": "#7E9BC5",
    "gcdm_5k": "#B79AC8", "original_ascr": "#E5A05C",
    "global_local_no_grad": "#8CB6A3", "repaired_ascr": "#C94C4C",
}
LABELS = {
    "real_only": "Real-only", "spade": "SPADE", "lefusion_15k": "LeFusion 15k",
    "gcdm_5k": "GCDM 5k", "original_ascr": "Original ASCR",
    "global_local_no_grad": "No gradient", "repaired_ascr": "Repaired ASCR",
    "rect_step_020": "Repaired ASCR", "ascr": "Original ASCR",
    "real_only_positive_oversampling": "Positive oversampling",
    "simple_insert": "Simple insertion", "poisson_blending": "Poisson blending",
    "copy_paste_v2": "Copy-Paste", "ddpm_inpainting": "DDPM Inpainting",
}

METHOD_ALIASES = {"lefusion": "lefusion_15k", "gcdm": "gcdm_5k"}


def setup() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def panel(ax, letter: str, title: str = "") -> None:
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, weight="bold", fontsize=9)
    if title:
        ax.set_title(title, loc="left", weight="bold", pad=5)


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        ".svg": {}, ".pdf": {}, ".png": {"dpi": 300}, ".tiff": {"dpi": 600},
    }.items():
        fig.savefig(OUT / f"{stem}{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def box(ax, xy, width, height, text, color, subtitle=""):
    patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.02,rounding_size=0.03",
                           facecolor=color, edgecolor="#374151", linewidth=0.8)
    ax.add_patch(patch)
    ax.text(xy[0] + width/2, xy[1] + height*0.60, text, ha="center", va="center",
            fontsize=8, weight="bold")
    if subtitle:
        ax.text(xy[0] + width/2, xy[1] + height*0.28, subtitle, ha="center", va="center",
                fontsize=6, color="#374151")


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                linewidth=1, color="#4B5563"))


def figure1() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel(ax, "a", "ASCR: task-matched synthesis for microcalcification detection")
    box(ax, (0.03, .60), .16, .20, "CBIS-DDSM", "#ECEFF4", "patient-disjoint")
    box(ax, (0.27, .69), .18, .18, "Global prior", "#DCE8F5", "256×256 anatomy")
    box(ax, (0.27, .40), .18, .18, "Local prior", "#F5E4D7", "80×80 lesion")
    box(ax, (0.53, .53), .20, .24, "Coupled trajectory", "#E7E1F2", "shared reverse process")
    box(ax, (0.79, .53), .18, .24, "Repaired ASCR", "#F4D7D7", "step 0.20")
    box(ax, (0.53, .14), .20, .19, "Synthetic positive", "#E1EFE8", "mask-aware composite")
    box(ax, (0.79, .14), .18, .19, "Patch detector", "#E8EAED", "Small CNN + FROC")
    for s, e in [((.19,.70),(.27,.78)),((.19,.68),(.27,.49)),((.45,.78),(.53,.67)),
                 ((.45,.49),(.53,.61)),((.73,.65),(.79,.65)),((.88,.53),(.69,.33)),
                 ((.73,.235),(.79,.235))]: arrow(ax,s,e)
    ax.text(.64,.87,"Global anatomy + Local calcification",ha="center",fontsize=6.5,color="#4B5563")
    ax.text(.96,.42,"gradient-guided\nrectification",ha="right",fontsize=6.5,color="#9B2C2C")
    ax.text(.50,.04,"Evaluation: mean sensitivity at 0.25, 0.5, 1, 2 and 4 FP per 256×256 patch",
            ha="center", fontsize=6.5)
    save(fig, "figure1_ascr_overview")


def figure2() -> None:
    manifests = {
        "Background": DATA / "ascr-mechanism-ablation-v1/generation/global_local_no_grad/manifest.csv",
        "No gradient": DATA / "ascr-mechanism-ablation-v1/generation/global_local_no_grad/manifest.csv",
        "Original ASCR": DATA / "ascr-rectification-diagnosis-v1/trace/current_ascr/manifest.csv",
        "Repaired ASCR": DATA / "ascr-rectification-diagnosis-v1/generation/rect_step_020/manifest.csv",
    }
    frames = {k: pd.read_csv(v).set_index("sample_id") for k,v in manifests.items()}
    # Fixed quartile-spanning IDs from the 16-pair intersection of all methods.
    samples = ["sample_00000", "sample_00005", "sample_00010", "sample_00015"]
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.1))
    for r, (label, frame) in enumerate(frames.items()):
        for c, sid in enumerate(samples):
            row = frame.loc[sid]
            path = row["background_path"] if label == "Background" else row["image_path"]
            image = np.asarray(Image.open(path).convert("L"))
            ax = axes[r,c]; ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(f"Locked pair {int(sid[-2:])}", fontsize=7)
            if c == 0: ax.set_ylabel(label, fontsize=7.5, weight="bold")
            if label != "Background":
                top,left,size = int(row.top),int(row.left),int(row.patch_size)
                ax.add_patch(plt.Rectangle((left,top),size,size,fill=False,color="#D94B4B",lw=.8))
    fig.suptitle("Fixed, pre-indexed pairs show localized synthesis across anatomy", y=.995,
                 fontsize=9, weight="bold")
    fig.text(.012,.982,"a",weight="bold",fontsize=9,va="top")
    fig.text(.5,.012,"Identical display window and crop geometry across methods; red boxes mark the 80×80 insertion region.",
             ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0,.025,1,.97), w_pad=.15, h_pad=.15)
    save(fig, "figure2_locked_qualitative_pairs")


def load_froc() -> pd.DataFrame:
    core = pd.read_csv(DATA / "reports/froc/cbis_frozen_test_v1/core/froc_metrics.csv")
    repaired = pd.read_csv(DATA / "ascr-rectification-diagnosis-v1/frozen_test/froc_metrics.csv")
    # The diagnosis export repeats the original ASCR rows. Keep its copy so
    # every curve is summarized from exactly five seeds rather than counting
    # original ASCR twice.
    core = core[~core.group.eq("ascr")].copy()
    core["method"] = core.group.replace({"ascr":"original_ascr"})
    repaired["method"] = repaired.group.replace({"rect_step_020":"repaired_ascr", "ascr":"original_ascr"})
    frame = pd.concat([core, repaired], ignore_index=True)
    return frame[(frame.dataset.eq("cbis_test")) & frame.dataset_type.eq("positive")]


def figure3() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw={"width_ratios":[1.15,1,1]})
    froc=load_froc()
    for method in ["real_only","original_ascr","repaired_ascr"]:
        sub=froc[froc.method.eq(method)].groupby("fp_target").sensitivity.agg(["mean","std"]).reset_index()
        axes[0].plot(sub.fp_target,sub["mean"],marker="o",lw=1.7,label=LABELS[method],color=COLORS[method])
        axes[0].fill_between(sub.fp_target,sub["mean"]-sub["std"],sub["mean"]+sub["std"],color=COLORS[method],alpha=.12)
    axes[0].set_xscale("log",base=2); axes[0].set_xticks([.25,.5,1,2,4],labels=["0.25","0.5","1","2","4"])
    axes[0].set_xlabel("FP per evaluation patch"); axes[0].set_ylabel("Sensitivity"); axes[0].set_ylim(.1,.92); axes[0].legend(fontsize=6)
    panel(axes[0],"a","Frozen CBIS FROC")
    main=pd.read_csv(ROOT/"docs/tables/current/main_frozen_cbis_comparison.csv").sort_values("frozen_cbis_cpm_mean")
    colors=[COLORS.get(m,"#C7CBD1") for m in main.method]
    axes[1].barh(range(len(main)),main.frozen_cbis_cpm_mean,xerr=main.frozen_cbis_cpm_std,color=colors,height=.72,capsize=2)
    axes[1].set_yticks(range(len(main)),[LABELS.get(m,m.replace("_"," ").title()) for m in main.method],fontsize=5.7)
    axes[1].set_xlabel("CPM"); axes[1].set_xlim(.48,.66); panel(axes[1],"b","All frozen baselines")
    ps=pd.read_csv(DATA/"ascr-rectification-diagnosis-v1/frozen_test/repair_analysis/per_seed_cpm.csv")
    pivot=ps.pivot(index="seed",columns="group",values="cpm")
    order=["global_local_no_grad","ascr","rect_step_020"]
    for _,row in pivot.iterrows(): axes[2].plot(range(3),[row[x] for x in order],color="#B8BDC5",lw=.8,marker="o",ms=3)
    means=[pivot[x].mean() for x in order]; axes[2].plot(range(3),means,color=COLORS["repaired_ascr"],lw=2.2,marker="o",ms=5)
    axes[2].set_xticks(range(3),["No grad.","Step 0.40","Step 0.20"],rotation=18)
    axes[2].set_ylabel("CPM"); axes[2].set_ylim(.55,.68); panel(axes[2],"c","Five paired seeds")
    fig.tight_layout(w_pad=1.1); save(fig,"figure3_frozen_cbis_performance")


def figure4() -> None:
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.45))
    ax=axes[0]; ax.axis("off"); panel(ax,"a","Rectification repair")
    ax.add_patch(Circle((.22,.50),.13,color="#F3D2A9")); ax.add_patch(Circle((.76,.50),.13,color="#EBC1C1"))
    ax.text(.22,.50,"step\n0.40",ha="center",va="center",weight="bold"); ax.text(.76,.50,"step\n0.20",ha="center",va="center",weight="bold")
    arrow(ax,(.38,.50),(.60,.50)); ax.text(.49,.61,"smaller update",ha="center",fontsize=6.5)
    abl=pd.read_csv(ROOT/"docs/tables/current/ascr_repaired_mechanism_ablation.csv")
    names=["Single Local","Local post-hoc","No gradient","Step 0.40","Step 0.20"]
    cols=["#CED4DA","#BFC8D2",COLORS["global_local_no_grad"],COLORS["original_ascr"],COLORS["repaired_ascr"]]
    axes[1].bar(range(5),abl.cpm_mean,yerr=abl.cpm_std,color=cols,capsize=2)
    axes[1].set_xticks(range(5),names,rotation=35,ha="right"); axes[1].set_ylim(.58,.68); axes[1].set_ylabel("Validation CPM"); panel(axes[1],"b","Mechanism ablation")
    paired=pd.read_csv(ROOT/"docs/tables/current/ascr_repaired_paired_comparisons.csv")
    paired=paired.iloc[[0,2,3]]; y=np.arange(len(paired)); x=paired.mean_delta_cpm
    axes[2].errorbar(x,y,xerr=[x-paired.ci95_low,paired.ci95_high-x],fmt="o",color=COLORS["repaired_ascr"],capsize=3)
    axes[2].axvline(0,color="#6B7280",ls="--",lw=.8)
    axes[2].set_yticks(y,["vs Single Local","vs No gradient","vs Step 0.40"]); axes[2].set_xlabel("ΔCPM (95% CI)"); panel(axes[2],"c","Prespecified contrasts")
    fig.tight_layout(w_pad=1.4); save(fig,"figure4_rectification_mechanism")


def load_inbreast_external() -> pd.DataFrame:
    """Load all six methods under the same frozen INbreast FROC protocol."""
    base = pd.read_csv(
        DATA / "reports/froc/ascr_rectification_repaired_v1_inbreast/per_seed_metrics.csv"
    )
    extras = []
    for method in ["lefusion", "gcdm"]:
        metrics = pd.read_csv(DATA / f"sota-cbis-v1/{method}/froc_inbreast/froc_metrics.csv")
        positive = metrics[metrics.dataset.eq("inbreast_positive")]
        normal = metrics[metrics.dataset.eq("inbreast_normal")]
        per_seed = pd.concat(
            [
                positive.groupby("seed").sensitivity.mean().rename("inbreast_cpm"),
                normal.groupby("seed").nonlesion_fp_per_image.mean().rename(
                    "mean_external_fp_per_patch"
                ),
            ],
            axis=1,
        ).reset_index()
        per_seed["method"] = method
        extras.append(per_seed)
    return pd.concat([base, *extras], ignore_index=True, sort=False)


def figure5() -> None:
    ib=load_inbreast_external()
    vd=pd.read_csv(DATA/"reports/froc/vindr_external_frozen_v1/analysis/per_seed_metrics.csv")
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.55))
    for ax,df,xcol,ycol,title,letter in [(axes[0],ib,"mean_external_fp_per_patch","inbreast_cpm","INbreast","a"),(axes[1],vd,"mean_external_fp_per_patch","vindr_cpm","VinDr-Mammo","b")]:
        preferred = ["real_only", "lefusion_15k", "gcdm_5k", "original_ascr", "repaired_ascr"]
        canonical = df.assign(method_key=df.method.replace(METHOD_ALIASES))
        methods=[m for m in preferred if m in set(canonical.method_key)]
        for m in methods:
            sub=canonical[canonical.method_key.eq(m)]
            ax.scatter(sub[xcol],sub[ycol],s=16,alpha=.45,color=COLORS.get(m,"#9CA3AF"))
            ax.scatter(sub[xcol].mean(),sub[ycol].mean(),s=48,color=COLORS.get(m,"#9CA3AF"),edgecolor="white",lw=.6,label=LABELS.get(m,m))
        ax.set_xlabel("Normal FP per patch"); ax.set_ylabel("CPM"); panel(ax,letter,title); ax.legend(fontsize=5.5)
    summary=[]
    for dataset,df,ycol in [("INbreast",ib,"inbreast_cpm"),("VinDr",vd,"vindr_cpm")]:
        p=df.pivot(index="seed",columns="method",values=ycol)
        if {"repaired_ascr","real_only"}<=set(p.columns):
            for value in p.repaired_ascr-p.real_only: summary.append((dataset,value))
    for i,name in enumerate(["INbreast","VinDr"]):
        vals=[v for d,v in summary if d==name]; axes[2].scatter(np.full(len(vals),i),vals,color=COLORS["repaired_ascr"],s=22)
        axes[2].plot([i-.15,i+.15],[np.mean(vals)]*2,color="black",lw=1.3)
    axes[2].axhline(0,color="#6B7280",ls="--",lw=.8); axes[2].set_xticks([0,1],["INbreast","VinDr"]); axes[2].set_ylabel("Repaired ASCR − Real-only CPM"); panel(axes[2],"c","External paired effects")
    fig.tight_layout(w_pad=1.2); save(fig,"figure5_external_tradeoff")


def main() -> None:
    setup(); figure1(); figure2(); figure3(); figure4(); figure5()
    print(f"Wrote main figures to {OUT}")


if __name__ == "__main__": main()
