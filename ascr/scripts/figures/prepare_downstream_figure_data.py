#!/usr/bin/env python3
"""Prepare numeric/source data for the current downstream figures.

This script does not draw figures.  It merges the five fixed detector seeds,
creates deterministic figure-2/figure-6 selection tables, and computes
Grad-CAM arrays.  R is used for all visual rendering and export.
"""

from __future__ import annotations

import csv
import math
import os
import sys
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


OUT = ROOT / "code" / "docs" / "figures" / "current" / "source_data"
OUT.mkdir(parents=True, exist_ok=True)
HEATMAP_DIR = OUT / "gradcam_heatmaps"
INPUT_DIR = OUT / "gradcam_inputs"
HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
INPUT_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE_ROOT = ROOT / "autodl-tmp" / "experiments" / "ascr" / "ascr-backbone-v1"
SEEDS = [9201, 9202, 9203, 9204, 9205]
ARCHES = ["resnet18", "densenet121"]


def read_predictions() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for seed in SEEDS:
        per_arch: list[pd.DataFrame] = []
        for arch in ARCHES:
            path = (
                BACKBONE_ROOT
                / "downstream"
                / f"seed{seed}_backbone_{arch}"
                / "real_reference_distribution"
                / "val_predictions.csv"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path)
            frame = frame[["sample_id", "source", "label", "probability"]].copy()
            frame["probability"] = frame["probability"].astype(float)
            frame = frame.rename(columns={"probability": arch})
            per_arch.append(frame)
        merged = per_arch[0].merge(
            per_arch[1], on=["sample_id", "source", "label"], how="inner"
        )
        if len(merged) != len(per_arch[0]):
            raise ValueError(f"Backbone prediction IDs do not match for seed {seed}")
        merged["probability"] = merged[ARCHES].mean(axis=1)
        merged["seed"] = seed
        frames.append(merged)
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(OUT / "figure4_patch_predictions_5seeds.csv", index=False)
    return result


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def closest_to(values: pd.DataFrame, column: str, target: float) -> pd.Series:
    if values.empty:
        raise ValueError("Cannot select from an empty frame")
    distances = (values[column].astype(float) - float(target)).abs()
    return values.loc[distances.idxmin()]


def prepare_gradcam_input(sample_id: str, local: pd.DataFrame, global_: pd.DataFrame) -> dict:
    local_match = local[local["patch_id"].astype(str) == str(sample_id)]
    if not local_match.empty:
        row = local_match.iloc[0]
        image_path = Path(str(row["image_path"]))
        mask_path = Path(str(row["mask_path"])) if pd.notna(row["mask_path"]) else None
        image = Image.open(image_path).convert("L")
        crop = image
        crop_top, crop_left = 0, 0
        source_kind = "local_80_positive"
    else:
        global_match = global_[global_["patch_id"].astype(str) == str(sample_id)]
        if global_match.empty:
            raise KeyError(f"Could not map validation sample ID: {sample_id}")
        row = global_match.iloc[0]
        image_path = Path(str(row["image_path"]))
        image = Image.open(image_path).convert("L")
        if image.size[0] < 80 or image.size[1] < 80:
            raise ValueError(f"Global patch is smaller than 80x80: {image_path}")
        crop_top = (image.size[1] - 80) // 2
        crop_left = (image.size[0] - 80) // 2
        crop = image.crop((crop_left, crop_top, crop_left + 80, crop_top + 80))
        mask_path = None
        source_kind = "global_80_normal_crop"
    input_path = INPUT_DIR / f"{sample_id}.png"
    crop.save(input_path)
    return {
        "sample_id": sample_id,
        "source_kind": source_kind,
        "source_image_path": str(image_path),
        "image_path": str(input_path),
        "mask_path": str(mask_path) if mask_path is not None and mask_path.is_file() else "",
        "crop_top": crop_top,
        "crop_left": crop_left,
    }


def choose_gradcam_cases(predictions: pd.DataFrame) -> pd.DataFrame:
    seed = predictions[predictions["seed"] == 9201].copy()
    # The seed-9201 ensemble is used for deterministic case selection only.
    positive = seed[seed["label"].astype(int) == 1].copy()
    negative = seed[seed["label"].astype(int) == 0].copy()
    tp_pool = positive[positive["probability"] >= 0.99]
    hard_pool = positive[positive["probability"] < 0.99]
    fp_pool = negative[negative["probability"] >= 0.5]
    if tp_pool.empty or hard_pool.empty or fp_pool.empty:
        raise ValueError("Expected TP, hard-positive, and FP pools for Grad-CAM")
    tp = closest_to(tp_pool, "probability", float(tp_pool["probability"].median()))
    # Use the lowest-scoring positive to expose the model's difficult visual case.
    hard = hard_pool.loc[hard_pool["probability"].astype(float).idxmin()]
    fp = closest_to(fp_pool, "probability", float(fp_pool["probability"].median()))
    selected = pd.DataFrame(
        [
            {"case": "TP", "label_text": "True positive", **tp.to_dict()},
            {
                "case": "hard_positive",
                "label_text": "Low-confidence positive (p<0.99)",
                **hard.to_dict(),
            },
            {"case": "FP", "label_text": "False positive", **fp.to_dict()},
        ]
    )
    local_manifest = read_csv(
        ROOT / "autodl-tmp" / "dmgr-data" / "patches-local-80-filtered-v1" / "patch_manifest_clinical.csv"
    )
    global_manifest = read_csv(
        ROOT / "autodl-tmp" / "dmgr-data" / "patches-v1" / "patch_manifest_clinical.csv"
    )
    input_records = []
    for _, row in selected.iterrows():
        input_records.append(
            prepare_gradcam_input(str(row["sample_id"]), local_manifest, global_manifest)
        )
    input_frame = pd.DataFrame(input_records)
    selected = selected.merge(input_frame, on="sample_id", how="left")
    selected["selection_threshold"] = np.where(
        selected["case"].eq("hard_positive"), 0.99, 0.5
    )
    selected.to_csv(OUT / "figure6_gradcam_selected_cases.csv", index=False)
    return selected


def load_model(seed: int, arch: str) -> torch.nn.Module:
    checkpoint_path = (
        BACKBONE_ROOT
        / "downstream"
        / f"seed{seed}_backbone_{arch}"
        / "real_reference_distribution"
        / "model.pt"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = checkpoint.get("args", {})
    model = build_patch_model(
        arch,
        mixstyle_probability=float(args.get("mixstyle_probability", 0.0)),
        mixstyle_alpha=float(args.get("mixstyle_alpha", 0.1)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def target_layer(model: torch.nn.Module, arch: str) -> torch.nn.Module:
    wrapped = model.model
    if arch == "resnet18":
        return wrapped.layer4
    if arch == "densenet121":
        return wrapped.features.denseblock4
    raise ValueError(arch)


def compute_cam(model: torch.nn.Module, layer: torch.nn.Module, image_path: Path) -> tuple[np.ndarray, float]:
    array = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
    if array.shape != (80, 80):
        raise ValueError(f"Grad-CAM input must be 80x80, got {array.shape}: {image_path}")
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
    if not activations or not gradients:
        raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")
    activation = activations[0].detach()
    gradient = gradients[-1].detach()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(80, 80), mode="bilinear", align_corners=False)
    cam = cam[0, 0].numpy()
    if float(cam.max()) > float(cam.min()):
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam.fill(0.0)
    probability = float(torch.sigmoid(logit.detach()).item())
    return cam, probability


def write_gradcams(selected: pd.DataFrame) -> None:
    for _, row in selected.iterrows():
        case = str(row["case"])
        image_path = Path(str(row["image_path"]))
        cams: list[np.ndarray] = []
        probability_check: list[float] = []
        for arch in ARCHES:
            model = load_model(9201, arch)
            layer = target_layer(model, arch)
            cam, probability = compute_cam(model, layer, image_path)
            np.savetxt(
                HEATMAP_DIR / f"{case}_{arch}.csv", cam, delimiter=",", fmt="%.8f"
            )
            cams.append(cam)
            probability_check.append(probability)
        ensemble = np.mean(np.stack(cams, axis=0), axis=0)
        if float(ensemble.max()) > float(ensemble.min()):
            ensemble = (ensemble - ensemble.min()) / (ensemble.max() - ensemble.min())
        np.savetxt(
            HEATMAP_DIR / f"{case}_ensemble.csv", ensemble, delimiter=",", fmt="%.8f"
        )
        with open(OUT / "figure6_gradcam_model_checks.csv", "a", newline="") as handle:
            writer = csv.writer(handle)
            if handle.tell() == 0:
                writer.writerow(["case", "resnet18_probability", "densenet121_probability"])
            writer.writerow([case, *probability_check])


def main() -> None:
    predictions = read_predictions()
    selected = choose_gradcam_cases(predictions)
    checks = OUT / "figure6_gradcam_model_checks.csv"
    if checks.exists():
        checks.unlink()
    write_gradcams(selected)
    print("prepared", len(predictions), "prediction rows")
    print(selected[["case", "sample_id", "probability", "image_path"]].to_string(index=False))


if __name__ == "__main__":
    main()
