#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen ResNet-18 + DenseNet-121 ensemble evaluator.

Uses CBIS train candidates for reducer fitting, CBIS validation normals for
threshold calibration, and frozen CBIS test blocks plus external cohorts for
evaluation. first_score is the mean probability of the two backbones.
"""
import argparse
import csv
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import torch

from dmgr_medical.evaluation.froc import (
    _load_model, _read_gray, _score_candidate_grid, _component_filter_mask,
    _nms, _mask_hit,
)
from dmgr_medical.evaluation.fp_stratification import appearance_descriptors
from scripts.screen_candidate_fp_reducer import (
    add_reducer_scores, fit_reducers, training_candidates, evaluate_score,
    line_descriptors, patient_in_training_partition, relocate_manifest_paths,
)

FP_TARGETS = [0.25, 0.5, 1.0, 2.0, 4.0]


def _ensemble_predict_candidates(model_rn, model_dn, image, *, image_key,
                                 crop_size, stride, batch_size, nms_iou,
                                 component_filter, component_cache, device):
    boxes, logits_rn = _score_candidate_grid(
        model_rn, image, crop_size=crop_size, stride=stride,
        batch_size=batch_size, device=device)
    _, logits_dn = _score_candidate_grid(
        model_dn, image, crop_size=crop_size, stride=stride,
        batch_size=batch_size, device=device)
    score_rn = 1.0 / (1.0 + np.exp(-logits_rn))
    score_dn = 1.0 / (1.0 + np.exp(-logits_dn))
    score_array = 0.5 * (score_rn + score_dn)
    cache_key = (component_filter, image_key, int(crop_size), int(stride))
    if cache_key in component_cache:
        component_keep = component_cache[cache_key]
    else:
        component_keep = _component_filter_mask(image, boxes, mode=component_filter)
        component_cache[cache_key] = component_keep
    boxes = boxes[component_keep]
    score_array = score_array[component_keep]
    keep = _nms(boxes, score_array, nms_iou)
    return boxes[keep], score_array[keep]


def candidate_rows_ensemble(model_rn, model_dn, frame, *, dataset, normal, device,
                            component_cache, feature_cache, crop_size, stride,
                            batch_size, nms_iou, component_filter):
    from scipy.special import logit
    rows = []
    for _, item in frame.iterrows():
        image_path = Path(str(item["image_path"]))
        image = _read_gray(image_path)
        boxes, scores = _ensemble_predict_candidates(
            model_rn, model_dn, image, image_key=str(image_path),
            crop_size=crop_size, stride=stride, batch_size=batch_size,
            nms_iou=nms_iou, component_filter=component_filter,
            component_cache=component_cache, device=device)
        mask = None if normal else _read_gray(Path(str(item["mask_path"]))) > 0
        patient_id = str(item.get("patient_id", item.get("case_id", image_path.stem)))
        sample_id = str(item.get("sample_id", item.get("patch_id", image_path.stem)))
        for candidate_index, (box, score) in enumerate(zip(boxes, scores, strict=True)):
            left, top, right, bottom = box.astype(int)
            crop = image[top:bottom, left:right].astype(np.uint8)
            feature_key = (str(image_path), left, top, right, bottom)
            descriptors = feature_cache.get(feature_key)
            if descriptors is None:
                descriptors = {
                    **appearance_descriptors(crop),
                    **line_descriptors(crop),
                }
                feature_cache[feature_key] = descriptors
            clipped_score = float(np.clip(score, 1e-6, 1.0 - 1e-6))
            rows.append({
                "dataset": dataset,
                "is_normal_image": bool(normal),
                "patient_id": patient_id,
                "sample_id": sample_id,
                "image_path": str(image_path),
                "candidate_index": int(candidate_index),
                "hit": 0 if normal else int(_mask_hit(box, mask)),
                "first_score": float(score),
                "first_logit": float(logit(clipped_score)),
                "left": left, "top": top, "right": right, "bottom": bottom,
                **descriptors,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resnet-model", type=Path, required=True)
    parser.add_argument("--densenet-model", type=Path, required=True)
    parser.add_argument("--cbis-global-manifest", type=Path, required=True)
    parser.add_argument("--cbis-train-positive-manifest", type=Path, required=True)
    parser.add_argument("--cbis-test-positive-manifest", type=Path, required=True)
    parser.add_argument("--cbis-test-normal-manifest", type=Path, required=True)
    parser.add_argument("--inbreast-positive-manifest", type=Path, required=True)
    parser.add_argument("--inbreast-normal-manifest", type=Path, required=True)
    parser.add_argument("--vindr-positive-manifest", type=Path, required=True)
    parser.add_argument("--vindr-normal-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--component-filter", default="light")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model_rn = _load_model(args.resnet_model, device)
    model_dn = _load_model(args.densenet_model, device)

    cbis_global = relocate_manifest_paths(pd.read_csv(args.cbis_global_manifest))
    cbis_train = cbis_global[
        cbis_global["kind"].eq("global") & cbis_global["split"].eq("train")
    ]
    cbis_val = cbis_global[
        cbis_global["kind"].eq("global") & cbis_global["split"].eq("val")
    ]
    cbis_train_pos = relocate_manifest_paths(pd.read_csv(args.cbis_train_positive_manifest))
    cbis_test_pos = relocate_manifest_paths(pd.read_csv(args.cbis_test_positive_manifest))
    cbis_test_norm = relocate_manifest_paths(pd.read_csv(args.cbis_test_normal_manifest))
    inb_norm = relocate_manifest_paths(pd.read_csv(args.inbreast_normal_manifest))
    inb_pos = relocate_manifest_paths(pd.read_csv(args.inbreast_positive_manifest))
    vd_norm = relocate_manifest_paths(pd.read_csv(args.vindr_normal_manifest))
    vd_pos = relocate_manifest_paths(pd.read_csv(args.vindr_positive_manifest))

    comp_cache: dict = {}
    feat_cache: dict = {}
    rows: list[dict] = []
    specifications = [
        (cbis_train, "cbis_train_normal", True),
        (cbis_train_pos, "cbis_train_positive", False),
        (cbis_val, "cbis_validation_normal", True),
        (cbis_test_norm, "cbis_normal", True),
        (cbis_test_pos, "cbis_positive", False),
        (inb_norm, "inbreast_normal", True), (inb_pos, "inbreast_positive", False),
        (vd_norm, "vindr_normal", True), (vd_pos, "vindr_positive", False),
    ]
    image_paths_by_dataset = {
        dataset: frame["image_path"].astype(str).tolist()
        for frame, dataset, _ in specifications
        if dataset not in {"cbis_train_normal", "cbis_train_positive"}
    }
    for frame, dataset, normal in specifications:
        rows += candidate_rows_ensemble(
            model_rn, model_dn, frame, dataset=dataset, normal=normal, device=device,
            component_cache=comp_cache, feature_cache=feat_cache,
            crop_size=args.crop_size, stride=args.stride,
            batch_size=args.batch_size, nms_iou=args.nms_iou,
            component_filter=args.component_filter)
        print("done:", dataset, len(frame), flush=True)

    candidates = pd.DataFrame(rows)
    candidates["cbis_partition"] = "not_training"
    reducer_pool = candidates["dataset"].isin({"cbis_train_normal", "cbis_train_positive"})
    candidates.loc[reducer_pool, "cbis_partition"] = candidates.loc[
        reducer_pool, "patient_id"
    ].map(lambda value: "train" if patient_in_training_partition(value) else "evaluate")

    train = training_candidates(candidates)
    reducers = fit_reducers(train)
    scored = add_reducer_scores(candidates, reducers)
    scored.to_csv(args.output_dir / "candidate_scores.csv", index=False)

    summary = []
    for score_column in ["first_score", "histgb", "first_x_histgb"]:
        summary += evaluate_score(
            scored,
            score_column=score_column,
            image_paths_by_dataset=image_paths_by_dataset,
        )
    with open(args.output_dir / "froc_metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print("=== ENSEMBLE DONE ===")


if __name__ == "__main__":
    main()
