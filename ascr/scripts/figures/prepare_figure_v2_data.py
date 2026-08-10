#!/usr/bin/env python3
"""Prepare numeric and image source data for the revised Figures 2--5.

This script does not draw figures.  It scans the held-out CBIS test blocks and
the two external patch cohorts with the fixed seed-9201 ResNet18/DenseNet121
ensemble, fits the already-locked HistGB reducer on the existing training
candidate tables, and writes dense FROC source data.  PIL is used only for
lossless source-image conversion/cropping and torch is used only for numeric
Grad-CAM arrays; R performs all plotting, previewing, and exports.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import argparse
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path("/root")
CODE = ROOT / "code" / "ascr"
sys.path.insert(0, str(CODE))

from dmgr_medical.patch_models import build_patch_model  # noqa: E402
from scripts.screen_candidate_ensemble import (  # noqa: E402
    candidate_rows_ensemble,
)
from scripts.screen_candidate_fp_reducer import (  # noqa: E402
    add_reducer_scores,
    fit_reducers,
    patient_in_training_partition,
    training_candidates,
)


BACKBONE_ROOT = ROOT / "autodl-tmp/experiments/ascr/ascr-backbone-v1"
OUT = ROOT / "code/docs/figures/current/source_data_v2"
FROC_OUT = OUT / "dense_froc"
IMAGE_OUT = OUT / "image_assets"
CAM_OUT = OUT / "gradcam_heatmaps"
CAM_INPUT_OUT = OUT / "gradcam_inputs"
for directory in (FROC_OUT, IMAGE_OUT, CAM_OUT, CAM_INPUT_OUT):
    directory.mkdir(parents=True, exist_ok=True)

METHODS = {
    "Real-only": {
        "key": "real_only",
        "screen": BACKBONE_ROOT / "candidate_screen/sota_real_only_seed9201_ensemble_rn_dn/candidate_scores.csv",
        "rn": BACKBONE_ROOT / "downstream/sota_real_only_seed9201/resnet18/real_only/model.pt",
        "dn": BACKBONE_ROOT / "downstream/sota_real_only_seed9201/densenet121/real_only/model.pt",
    },
    "Simple Insert": {
        "key": "simple_insert",
        "screen": BACKBONE_ROOT / "candidate_screen/sota_simple_insert_seed9201_ensemble_rn_dn/candidate_scores.csv",
        "rn": BACKBONE_ROOT / "downstream/sota_simple_insert_seed9201/resnet18/simple_insert/model.pt",
        "dn": BACKBONE_ROOT / "downstream/sota_simple_insert_seed9201/densenet121/simple_insert/model.pt",
    },
    "Poisson": {
        "key": "poisson",
        "screen": BACKBONE_ROOT / "candidate_screen/sota_poisson_seed9201_ensemble_rn_dn/candidate_scores.csv",
        "rn": BACKBONE_ROOT / "downstream/sota_poisson_seed9201/resnet18/poisson/model.pt",
        "dn": BACKBONE_ROOT / "downstream/sota_poisson_seed9201/densenet121/poisson/model.pt",
    },
    "Copy-Paste": {
        "key": "copy_paste",
        "screen": BACKBONE_ROOT / "candidate_screen/sota_copy_paste_seed9201_v2_ensemble_rn_dn/candidate_scores.csv",
        "rn": BACKBONE_ROOT / "downstream/sota_copy_paste_seed9201_v2/resnet18/copy_paste_v2/model.pt",
        "dn": BACKBONE_ROOT / "downstream/sota_copy_paste_seed9201_v2/densenet121/copy_paste_v2/model.pt",
    },
    "SPADE": {
        "key": "spade",
        "screen": BACKBONE_ROOT / "candidate_screen/sota_spade_seed9201_ensemble_rn_dn/candidate_scores.csv",
        "rn": BACKBONE_ROOT / "downstream/sota_spade_seed9201/resnet18/spade/model.pt",
        "dn": BACKBONE_ROOT / "downstream/sota_spade_seed9201/densenet121/spade/model.pt",
    },
    "LeFusion": {
        "key": "lefusion",
        "screen": BACKBONE_ROOT / "candidate_screen/sota_lefusion_seed9201_ensemble_rn_dn/candidate_scores.csv",
        "rn": BACKBONE_ROOT / "downstream/sota_lefusion_seed9201/resnet18/lefusion/model.pt",
        "dn": BACKBONE_ROOT / "downstream/sota_lefusion_seed9201/densenet121/lefusion/model.pt",
    },
    "GCDM": {
        "key": "gcdm",
        "screen": BACKBONE_ROOT / "candidate_screen/sota_gcdm_seed9201_ensemble_rn_dn/candidate_scores.csv",
        "rn": BACKBONE_ROOT / "downstream/sota_gcdm_seed9201/resnet18/gcdm/model.pt",
        "dn": BACKBONE_ROOT / "downstream/sota_gcdm_seed9201/densenet121/gcdm/model.pt",
    },
    "ASCR (Ours)": {
        "key": "ascr",
        "screen": BACKBONE_ROOT / "candidate_screen/seed9201_ensemble_rn_dn/candidate_scores.csv",
        "rn": BACKBONE_ROOT / "downstream/seed9201_backbone_resnet18/real_reference_distribution/model.pt",
        "dn": BACKBONE_ROOT / "downstream/seed9201_backbone_densenet121/real_reference_distribution/model.pt",
    },
}


def resolve_path(value: object) -> str:
    """Resolve paths after the workspace's dmgr-data compatibility move."""

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    raw = str(value)
    path = Path(raw)
    if path.exists():
        return str(path)
    replacements = [
        ("/root/autodl-tmp/archive/jpeg/", "/root/autodl-tmp/datasets/cbis-ddsm/raw/jpeg/"),
        ("/root/autodl-tmp/dmgr-data/patches-test-v1/", "/root/autodl-tmp/datasets/cbis-ddsm/processed/patches-test-v1/"),
        ("/root/autodl-tmp/dmgr-data/patches-v1/", "/root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/"),
        ("/root/autodl-tmp/dmgr-data/lesion-level/", "/root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/"),
        ("/root/autodl-tmp/dmgr-data/external/inbreast/processed/", "/root/autodl-tmp/datasets/inbreast/processed/"),
        ("/root/autodl-tmp/dmgr-data/external/vindr-mammo-v1/processed/", "/root/autodl-tmp/datasets/vindr-mammo/processed/"),
        ("/root/autodl-tmp/dmgr-data/synthetic/", "/root/autodl-tmp/experiments/shared/synthetic/"),
        ("/root/autodl-tmp/dmgr-data/samples/", "/root/autodl-tmp/experiments/shared/samples/"),
        ("/root/autodl-tmp/dmgr-data/ascr-real-reference-distribution-v3/", "/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/"),
        ("/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/locked_outputs/", "/root/autodl-tmp/experiments/baselines/lefusion/cbis-v1/locked_outputs/"),
    ]
    for old, new in replacements:
        if raw.startswith(old):
            candidate = Path(new + raw[len(old) :])
            if candidate.exists():
                return str(candidate)
    return raw


def resolve_frame(frame: pd.DataFrame, columns: tuple[str, ...] = ("image_path", "mask_path")) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        if column in result:
            result[column] = result[column].map(resolve_path)
    return result


def load_manifest(path: Path, *, columns: tuple[str, ...] = ("image_path", "mask_path")) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = resolve_frame(frame, columns)
    for column in columns:
        if column in frame:
            missing = [x for x in frame[column].dropna().astype(str) if x and not Path(x).exists()]
            if missing:
                raise FileNotFoundError(f"{path}: missing {column}: {missing[:3]}")
    return frame


CBIS_GLOBAL = load_manifest(ROOT / "autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv")
CBIS_TEST_NORMAL = load_manifest(ROOT / "autodl-tmp/datasets/cbis-ddsm/processed/patches-test-v1/patch_manifest.csv", columns=("image_path",))
CBIS_TEST_POSITIVE = load_manifest(ROOT / "autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-test-v1/manifest.csv")
INB_POSITIVE = load_manifest(ROOT / "autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv")
INB_NORMAL = load_manifest(ROOT / "autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv")
VINDR_POSITIVE = load_manifest(ROOT / "autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv")
VINDR_NORMAL = load_manifest(ROOT / "autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv")


def make_eval_spec() -> list[tuple[str, pd.DataFrame, bool]]:
    return [
        ("cbis_test_normal", CBIS_TEST_NORMAL, True),
        ("cbis_test_positive", CBIS_TEST_POSITIVE, False),
        ("inbreast_normal", INB_NORMAL, True),
        ("inbreast_positive", INB_POSITIVE, False),
        ("vindr_normal", VINDR_NORMAL, True),
        ("vindr_positive", VINDR_POSITIVE, False),
    ]


def fit_method_reducer(method: str) -> tuple[pd.DataFrame, dict[str, object]]:
    screen_path = METHODS[method]["screen"]
    if not screen_path.is_file():
        raise FileNotFoundError(screen_path)
    frame = pd.read_csv(screen_path)
    train = training_candidates(frame)
    if train.empty or train["hit"].nunique() != 2:
        raise ValueError(f"invalid reducer training table for {method}: {train.shape}")
    return frame, fit_reducers(train)


def dense_metrics(scored: pd.DataFrame, calibration: pd.DataFrame, method: str) -> pd.DataFrame:
    """Compute a dense FROC by sweeping validation-calibrated scores."""

    score_column = "first_x_histgb"
    calibration = calibration[calibration["dataset"].eq("cbis_normal")]
    calibration = calibration[calibration["image_path"].astype(str).str.contains("/global/val/")]
    if calibration.empty:
        raise ValueError(f"no CBIS validation normal calibration candidates for {method}")
    values = pd.to_numeric(calibration[score_column], errors="coerce").dropna().to_numpy(float)
    # Quantile thresholds preserve the sharp low-FP end while giving a smooth
    # curve through the long high-FP tail.  Explicit endpoints make the range
    # deterministic even if a method has tied scores.
    thresholds = np.unique(np.concatenate([
        np.quantile(values, np.linspace(0.0, 1.0, 401)),
        np.array([0.0, 1.0], dtype=float),
    ]))
    thresholds = thresholds[::-1]
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        for dataset, group in scored.groupby("dataset", sort=False):
            image_groups = list(group.groupby("image_path", sort=False))
            if dataset.endswith("normal"):
                counts = np.asarray([
                    float((image[score_column].to_numpy(float) >= threshold).sum())
                    for _, image in image_groups
                ])
                fp = float(counts.mean()) if len(counts) else 0.0
                sensitivity = np.nan
            else:
                detected: list[int] = []
                for _, image in image_groups:
                    active = image[score_column].to_numpy(float) >= threshold
                    hit = image["hit"].to_numpy(bool)
                    detected.append(int(bool((active & hit).any())))
                fp = np.nan
                sensitivity = float(np.mean(detected)) if detected else np.nan
            rows.append({
                "method": method,
                "dataset": dataset,
                "threshold": float(threshold),
                "fp_per_block": fp,
                "sensitivity": sensitivity,
                "n_images": len(image_groups),
                "score": score_column,
                "calibration_dataset": "CBIS validation global normals (992 blocks)",
                "seed": 9201,
            })
    result = pd.DataFrame(rows)
    # Attach FP to positive rows using the same image-level grouping; this
    # keeps the combined CSV self-contained for R and for later audits.
    normal = result[result["dataset"].str.endswith("normal")][["method", "dataset", "threshold", "fp_per_block"]]
    for target in result["dataset"].unique():
        if not target.endswith("positive"):
            continue
        normal_name = target.replace("positive", "normal")
        lookup = normal[normal["dataset"].eq(normal_name)].set_index("threshold")["fp_per_block"]
        mask = result["dataset"].eq(target)
        result.loc[mask, "fp_per_block"] = result.loc[mask, "threshold"].map(lookup)
    return result


def scan_method(method: str, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    print(f"[figure-v2] scanning {method}", flush=True)
    calibration, reducers = fit_method_reducer(method)
    # _load_model is deliberately imported through the established evaluator;
    # loading here avoids duplicating its checkpoint/config logic.
    from dmgr_medical.evaluation.froc import _load_model

    rn = _load_model(METHODS[method]["rn"], device)
    dn = _load_model(METHODS[method]["dn"], device)
    component_cache: dict = {}
    feature_cache: dict = {}
    rows: list[dict[str, object]] = []
    for dataset, frame, normal in make_eval_spec():
        print(f"[figure-v2]   {dataset}: {len(frame)} images", flush=True)
        rows.extend(candidate_rows_ensemble(
            rn, dn, frame, dataset=dataset, normal=normal, device=device,
            component_cache=component_cache, feature_cache=feature_cache,
            crop_size=80, stride=32, batch_size=512, nms_iou=0.30,
            component_filter="light",
        ))
    scored = pd.DataFrame(rows)
    scored["cbis_partition"] = "evaluate"
    scored = add_reducer_scores(scored, reducers)
    scored.to_csv(FROC_OUT / f"{METHODS[method]['key']}_candidate_scores_test_external.csv", index=False)
    dense = dense_metrics(scored, calibration, method)
    dense.to_csv(FROC_OUT / f"{METHODS[method]['key']}_froc_metrics.csv", index=False)
    print(f"[figure-v2] finished {method}: {len(scored)} candidates, {len(dense)} dense rows", flush=True)
    del rn, dn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scored, dense


def copy_image(src: object, destination: Path) -> str:
    resolved = resolve_path(src)
    if not resolved or not Path(resolved).is_file():
        return ""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(resolved, destination)
    return str(destination)


def read_gray(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def prepare_synthetic_source_data() -> pd.DataFrame:
    """Prepare three fixed 66-pair ROI rows for the 3x9 image plate."""

    pair_path = ROOT / "autodl-tmp/experiments/comparisons/sota-cbis-v1-locked_pair_mapping.csv"
    pairs = pd.read_csv(pair_path)
    if len(pairs) != 66:
        raise ValueError(f"expected 66 locked pairs, got {len(pairs)}")
    manifest_paths = {
        "Simple Insert": ROOT / "autodl-tmp/experiments/shared/synthetic/simple_insert_n128/manifest.csv",
        "Poisson": ROOT / "autodl-tmp/experiments/shared/synthetic/poisson_blending_n128_v1/manifest.csv",
        "Copy-Paste": ROOT / "autodl-tmp/experiments/shared/synthetic/copy_paste_n128_v2/manifest.csv",
        "SPADE": ROOT / "autodl-tmp/experiments/shared/synthetic/spade_n128_v1/manifest.csv",
        "DDPM": ROOT / "autodl-tmp/experiments/shared/synthetic/ddpm_inpainting_n128_v1/manifest.csv",
        "ASCR (Ours)": ROOT / "autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/manifest/manifest.csv",
        "LeFusion": ROOT / "autodl-tmp/experiments/baselines/lefusion/cbis-v1/locked_outputs/step15000/packaged/manifest.csv",
    }
    manifests = {name: pd.read_csv(path) for name, path in manifest_paths.items()}
    for frame in manifests.values():
        frame["sample_id"] = frame["sample_id"].astype(str)
    # The locked ASCR/GCDM comparison retains the pair geometry, but the
    # original ASCR mask directory was retired.  Copy-Paste v2 carries the
    # same locked support masks and is the canonical geometry fallback.
    copy_mask_frame = manifests["Copy-Paste"]

    def mask_for_sid(sid: str, preferred: object = "") -> str:
        candidate = resolve_path(preferred)
        if candidate and Path(candidate).is_file():
            return candidate
        match = copy_mask_frame[copy_mask_frame["sample_id"].eq(sid)]
        if not match.empty:
            candidate = resolve_path(match["mask_path"].iloc[0])
            if candidate and Path(candidate).is_file():
                return candidate
        return ""
    area = []
    for _, row in pairs.iterrows():
        mask_path = resolve_path(row["mask_path"])
        if mask_path and Path(mask_path).is_file():
            area.append(int((read_gray(mask_path) > 0).sum()))
        else:
            # ASCR v3 retains the same pair IDs but its mask path may be a
            # moved compatibility path; use the current v3 mask as fallback.
            v3 = manifests["ASCR (Ours)"]
            match = v3[v3["sample_id"].eq(str(row["sample_id"]))]
            path = mask_for_sid(str(row["sample_id"]), match["mask_path"].iloc[0] if len(match) else "")
            area.append(int((read_gray(path) > 0).sum()) if path else 0)
    pairs["mask_area"] = area
    # Distinct nearest quartiles are deterministic and avoid cherry-picking.
    chosen: list[int] = []
    for target in np.quantile(pairs["mask_area"].to_numpy(float), [0.25, 0.50, 0.75]):
        order = np.argsort(np.abs(pairs["mask_area"].to_numpy(float) - target))
        pick = next(int(i) for i in order if i not in chosen)
        chosen.append(pick)
    rows: list[dict[str, object]] = []
    method_order = ["Real (GT)", "Simple Insert", "Poisson", "Copy-Paste", "SPADE", "DDPM", "LeFusion", "GCDM", "ASCR (Ours)"]
    for case_index, pair_index in enumerate(chosen, start=1):
        pair = pairs.iloc[pair_index]
        sid = str(pair["sample_id"])
        top, left, size = int(pair["top"]), int(pair["left"]), int(pair["patch_size"])
        background_path = resolve_path(pair["background_path"])
        local_path = resolve_path(pair["local_path"])
        background = read_gray(background_path)
        local = read_gray(local_path)
        real = background.copy()
        real[top : top + size, left : left + size] = local[:size, :size]
        real_path = IMAGE_OUT / f"case{case_index:02d}_real_gt.png"
        Image.fromarray(real).save(real_path)
        for method in method_order:
            status = "available"
            if method == "Real (GT)":
                image_path = str(real_path)
                mask_path = mask_for_sid(sid, pair["mask_path"])
            elif method == "GCDM":
                image_path = ""
                mask_path = ""
                status = "missing_locked_cbis_output"
            else:
                frame = manifests[method]
                match = frame[frame["sample_id"].eq(sid)]
                if match.empty:
                    image_path = ""
                    mask_path = ""
                    status = "missing_sample"
                else:
                    image_path = resolve_path(match["image_path"].iloc[0])
                    mask_path = mask_for_sid(sid, match["mask_path"].iloc[0])
                    if not image_path or not Path(image_path).is_file():
                        if method == "LeFusion":
                            image_path = str(ROOT / "autodl-tmp/experiments/baselines/lefusion/cbis-v1/locked_outputs/step15000/packaged/images" / f"{sid}.png")
                        status = "missing_image" if not Path(image_path).is_file() else "available"
            rows.append({
                "case_index": case_index,
                "sample_id": sid,
                "method": method,
                "image_path": image_path,
                "mask_path": mask_path,
                "status": status,
                "top": top,
                "left": left,
                "patch_size": size,
                "mask_area": int(pair["mask_area"]),
            })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "figure4_synthetic_source_data.csv", index=False)
    pd.DataFrame({"case_index": range(1, 4), "sample_id": pairs.iloc[chosen]["sample_id"].astype(str).to_list(),
                  "mask_area": pairs.iloc[chosen]["mask_area"].astype(int).to_list(),
                  "selection_rule": "nearest distinct locked pair to mask-area quartiles"}).to_csv(
        OUT / "figure4_selected_cases.csv", index=False
    )
    return result


def save_crop(image_path: str, left: int, top: int, right: int, bottom: int, out: Path) -> str:
    image = read_gray(image_path)
    crop = image[top:bottom, left:right]
    if crop.shape != (bottom - top, right - left):
        raise ValueError(f"invalid crop {image_path} {(left, top, right, bottom)}")
    Image.fromarray(crop).save(out)
    return str(out)


def choose_detection_cases(scored: pd.DataFrame, threshold_at_one_fp: float) -> pd.DataFrame:
    """Pick one TP, one normal-image FP, and one FN from frozen CBIS."""

    score = "first_x_histgb"
    positives = scored[scored["dataset"].eq("cbis_test_positive")].copy()
    normals = scored[scored["dataset"].eq("cbis_test_normal")].copy()
    pos_summary = positives.groupby("sample_id", as_index=False).agg(max_score=(score, "max"), hit=("hit", "max"))
    tp_ids = pos_summary[pos_summary["max_score"] >= threshold_at_one_fp]
    fn_ids = pos_summary[pos_summary["max_score"] < threshold_at_one_fp]
    if tp_ids.empty or fn_ids.empty:
        raise ValueError("frozen CBIS does not contain both TP and FN pools")
    # Prefer an FN whose locked lesion ROI is spatially localized.  Some
    # lesion-level manifests intentionally use a full-patch support mask; that
    # mask cannot provide a meaningful yellow lesion box for a qualitative
    # figure.  Retain the full FN pool only if no localized case is available.
    fn_meta = CBIS_TEST_POSITIVE[["sample_id", "foreground_pixels", "bbox_width", "bbox_height"]].copy()
    fn_meta["foreground_pixels"] = pd.to_numeric(fn_meta["foreground_pixels"], errors="coerce")
    fn_meta["bbox_width"] = pd.to_numeric(fn_meta["bbox_width"], errors="coerce")
    fn_meta["bbox_height"] = pd.to_numeric(fn_meta["bbox_height"], errors="coerce")
    fn_local = fn_ids.merge(fn_meta, on="sample_id", how="left")
    fn_local = fn_local[(fn_local["foreground_pixels"] < 0.95 * 256 * 256) &
                        (fn_local["bbox_width"] < 0.95 * 256) &
                        (fn_local["bbox_height"] < 0.95 * 256)]
    if not fn_local.empty:
        fn_ids = fn_local
    tp_id = str(tp_ids.iloc[(tp_ids["max_score"] - tp_ids["max_score"].median()).abs().argsort().iloc[0]]["sample_id"])
    fn_id = str(fn_ids.iloc[(fn_ids["max_score"] - fn_ids["max_score"].median()).abs().argsort().iloc[0]]["sample_id"])
    neg_summary = normals.groupby("sample_id", as_index=False).agg(max_score=(score, "max"))
    fp_ids = neg_summary[neg_summary["max_score"] >= threshold_at_one_fp]
    if fp_ids.empty:
        raise ValueError("frozen CBIS has no normal-image FP at the selected threshold")
    fp_id = str(fp_ids.iloc[(fp_ids["max_score"] - fp_ids["max_score"].median()).abs().argsort().iloc[0]]["sample_id"])
    selected_rows: list[dict[str, object]] = []
    for case, sid, pool in (("TP", tp_id, positives), ("FP", fp_id, normals), ("FN", fn_id, positives)):
        z = pool[pool["sample_id"].astype(str).eq(sid)].copy().sort_values(score, ascending=False)
        row = z.iloc[0].to_dict()
        row.update({"case": case, "operating_threshold": threshold_at_one_fp})
        selected_rows.append(row)
    result = pd.DataFrame(selected_rows)
    result.to_csv(OUT / "figure3_selected_detection_cases.csv", index=False)
    return result


def prepare_detection_assets(selected: pd.DataFrame) -> pd.DataFrame:
    positive_manifest = CBIS_TEST_POSITIVE.set_index(CBIS_TEST_POSITIVE["sample_id"].astype(str))
    normal_manifest = CBIS_TEST_NORMAL.set_index(CBIS_TEST_NORMAL["patch_id"].astype(str))
    out_rows: list[dict[str, object]] = []
    for _, row in selected.iterrows():
        sid = str(row["sample_id"])
        if row["case"] == "FP":
            manifest = normal_manifest.loc[sid]
            source_full = resolve_path(manifest.get("source_image_path", ""))
            block_top, block_left = int(manifest["top"]), int(manifest["left"])
            block_path = str(manifest["image_path"])
            mask_path = ""
        else:
            manifest = positive_manifest.loc[sid]
            source_full = resolve_path(str(manifest["source_full_image_path"]))
            block_top, block_left = int(manifest["top"]), int(manifest["left"])
            block_path = str(manifest["image_path"])
            mask_path = str(manifest["mask_path"])
        full_png = IMAGE_OUT / f"figure3_{row['case'].lower()}_{sid}_full.png"
        block_png = IMAGE_OUT / f"figure3_{row['case'].lower()}_{sid}_block.png"
        full_path = ""
        if source_full and Path(source_full).is_file():
            with Image.open(source_full) as im:
                im.convert("L").save(full_png)
            full_path = str(full_png)
        # The 256x256 patch is the exact evaluation block; the detection box
        # is relative to this block and is translated to full-image coordinates.
        block_path = resolve_path(block_path)
        with Image.open(block_path) as im:
            im.convert("L").save(block_png)
        x1, y1, x2, y2 = map(int, [row["left"], row["top"], row["right"], row["bottom"]])
        full_box = [block_left + x1, block_top + y1, block_left + x2, block_top + y2]
        gt_box = [None, None, None, None]
        if mask_path and Path(resolve_path(mask_path)).is_file():
            mask = read_gray(resolve_path(mask_path)) > 0
            yy, xx = np.where(mask)
            if len(xx):
                gt_box = [block_left + int(xx.min()), block_top + int(yy.min()), block_left + int(xx.max()) + 1, block_top + int(yy.max()) + 1]
        out_rows.append({
            **row.to_dict(),
            "block_image_path": str(block_png),
            "full_image_path": full_path,
            "full_box_left": full_box[0], "full_box_top": full_box[1],
            "full_box_right": full_box[2], "full_box_bottom": full_box[3],
            "gt_box_left": gt_box[0], "gt_box_top": gt_box[1],
            "gt_box_right": gt_box[2], "gt_box_bottom": gt_box[3],
            "block_left_offset": block_left, "block_top_offset": block_top,
        })
    result = pd.DataFrame(out_rows)
    result.to_csv(OUT / "figure3_detection_assets.csv", index=False)
    return result


def load_seed9201_model(arch: str) -> torch.nn.Module:
    path = BACKBONE_ROOT / f"downstream/seed9201_backbone_{arch}/real_reference_distribution/model.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    args = checkpoint.get("args", {})
    model = build_patch_model(arch,
                              mixstyle_probability=float(args.get("mixstyle_probability", 0.0)),
                              mixstyle_alpha=float(args.get("mixstyle_alpha", 0.1)))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def target_layer(model: torch.nn.Module, arch: str) -> torch.nn.Module:
    wrapped = model.model
    return wrapped.layer4 if arch == "resnet18" else wrapped.features.denseblock4


def compute_cam(model: torch.nn.Module, layer: torch.nn.Module, path: Path) -> tuple[np.ndarray, float]:
    array = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    if array.shape != (80, 80):
        raise ValueError(f"Grad-CAM input must be 80x80: {path} -> {array.shape}")
    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0).div(127.5).sub(1.0)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.clear()
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = layer.register_forward_hook(forward_hook)
    model.zero_grad(set_to_none=True)
    logit = model(tensor)[0]
    logit.backward()
    handle.remove()
    activation = activations[0].detach()
    gradient = gradients[-1].detach()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(80, 80), mode="bilinear", align_corners=False)[0, 0].numpy()
    if float(cam.max()) > float(cam.min()):
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam.fill(0.0)
    return cam, float(torch.sigmoid(logit.detach()).item())


def prepare_gradcam_assets(selected: pd.DataFrame, scored: pd.DataFrame | None = None) -> pd.DataFrame:
    # The Grad-CAM plate has an explicit high-confidence row (p > 0.99), not
    # merely the median-score TP selected for Figure 3.  The false-positive
    # row remains the fixed operating-point FP from Figure 3.  Candidate
    # image_path is already the exact 256x256 evaluation block, so it is the
    # canonical source for the 80x80 classifier input.
    tp = selected[selected["case"].eq("TP")].iloc[0]
    if scored is not None:
        high_pool = scored[(scored["dataset"].eq("cbis_test_positive")) &
                           (scored["hit"].astype(bool)) &
                           (pd.to_numeric(scored["first_score"], errors="coerce") > 0.99)]
        if not high_pool.empty:
            high = high_pool.sort_values("first_score", ascending=False).iloc[0].copy()
            high["block_image_path"] = resolve_path(high.get("image_path", ""))
            high["case"] = "TP"
            tp = high
    fp = selected[selected["case"].eq("FP")].iloc[0]
    cases = [("high_confidence_TP", tp), ("false_positive", fp)]
    records: list[dict[str, object]] = []
    models = {arch: load_seed9201_model(arch) for arch in ("resnet18", "densenet121")}
    for label, row in cases:
        block_path = resolve_path(row.get("block_image_path", row.get("image_path", "")))
        if not block_path or not Path(block_path).is_file():
            raise FileNotFoundError(f"Grad-CAM block image unavailable for {label}: {block_path}")
        image = read_gray(block_path)
        x1, y1, x2, y2 = map(int, [row["left"], row["top"], row["right"], row["bottom"]])
        crop = image[y1:y2, x1:x2]
        input_path = CAM_INPUT_OUT / f"{label}.png"
        Image.fromarray(crop).save(input_path)
        probs: dict[str, float] = {}
        for arch, model in models.items():
            cam, probability = compute_cam(model, target_layer(model, arch), input_path)
            np.savetxt(CAM_OUT / f"{label}_{arch}.csv", cam, delimiter=",", fmt="%.8f")
            probs[arch] = probability
        ensemble = np.mean([np.loadtxt(CAM_OUT / f"{label}_{arch}.csv", delimiter=",") for arch in models], axis=0)
        if ensemble.max() > ensemble.min():
            ensemble = (ensemble - ensemble.min()) / (ensemble.max() - ensemble.min())
        np.savetxt(CAM_OUT / f"{label}_ensemble.csv", ensemble, delimiter=",", fmt="%.8f")
        records.append({
            "case": label,
            "sample_id": str(row["sample_id"]),
            "input_path": str(input_path),
            "heatmap_ensemble": str(CAM_OUT / f"{label}_ensemble.csv"),
            "resnet18_probability": probs["resnet18"],
            "densenet121_probability": probs["densenet121"],
            "ensemble_probability": float(np.mean(list(probs.values()))),
            "target_layers": "resnet18.layer4; densenet121.features.denseblock4",
        })
    result = pd.DataFrame(records)
    result.to_csv(OUT / "figure5_gradcam_assets.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    all_dense: list[pd.DataFrame] = []
    cached_scored: dict[str, pd.DataFrame] = {}
    # Reuse fresh outputs if the script is restarted after an interrupted run.
    for method in args.methods:
        dense_path = FROC_OUT / f"{METHODS[method]['key']}_froc_metrics.csv"
        score_path = FROC_OUT / f"{METHODS[method]['key']}_candidate_scores_test_external.csv"
        if dense_path.is_file() and score_path.is_file():
            print(f"[figure-v2] reuse {method}", flush=True)
            dense = pd.read_csv(dense_path)
            scored = pd.read_csv(score_path)
        else:
            scored, dense = scan_method(method, device)
        cached_scored[method] = scored
        all_dense.append(dense)
    combined = pd.concat(all_dense, ignore_index=True)
    combined.to_csv(FROC_OUT / "froc_metrics.csv", index=False)
    # The ASCR operating point is selected from validation calibration quantiles
    # at the nominal 1 FP/block and transferred to frozen test cases.
    if "ASCR (Ours)" not in cached_scored:
        raise ValueError("ASCR (Ours) must be included to select detection and Grad-CAM cases")
    ascr_cal = pd.read_csv(METHODS["ASCR (Ours)"]["screen"])
    ascr_cal = ascr_cal[(ascr_cal["dataset"].eq("cbis_normal")) & ascr_cal["image_path"].astype(str).str.contains("/global/val/")]
    normal_groups = [g["first_x_histgb"].to_numpy(float) for _, g in ascr_cal.groupby("image_path", sort=False)]
    from dmgr_medical.evaluation.froc import _threshold_for_fp
    threshold_one = float(_threshold_for_fp(normal_groups, 1.0))
    selected = choose_detection_cases(cached_scored["ASCR (Ours)"], threshold_one)
    detection = prepare_detection_assets(selected)
    gradcam = prepare_gradcam_assets(detection, cached_scored["ASCR (Ours)"])
    synthetic = prepare_synthetic_source_data()
    provenance = {
        "seed": 9201,
        "methods": list(METHODS),
        "score": "first_score * HistGB_probability^4",
        "scanner": "80x80 crop, stride 32, light component filter, NMS IoU 0.30",
        "froc_calibration": "CBIS validation global normal blocks; thresholds transferred to frozen CBIS/INbreast/VinDr",
        "cbis_test_positive_images": int(len(CBIS_TEST_POSITIVE)),
        "cbis_test_normal_blocks": int(len(CBIS_TEST_NORMAL)),
        "inbreast_positive_images": int(len(INB_POSITIVE)),
        "inbreast_normal_images": int(len(INB_NORMAL)),
        "vindr_positive_images": int(len(VINDR_POSITIVE)),
        "vindr_normal_images": int(len(VINDR_NORMAL)),
        "gcdm_synthetic_status": "CBIS locked qualitative images unavailable in current workspace",
        "gradcam_layers": "ResNet18 layer4; DenseNet121 features.denseblock4",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("[figure-v2] complete", flush=True)
    print(detection[["case", "sample_id", "first_x_histgb", "full_image_path", "block_image_path"]].to_string(index=False))
    print(gradcam.to_string(index=False))
    print(synthetic.groupby(["case_index", "status"]).size().to_string())


if __name__ == "__main__":
    main()
