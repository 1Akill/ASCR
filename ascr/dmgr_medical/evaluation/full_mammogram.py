"""Locked full-mammogram lesion-level FROC evaluation utilities."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch
import yaml
from PIL import Image
from torch import nn
from torchvision.ops import nms

from dmgr_medical.data.inbreast import (
    cluster_calcifications, eligible_clusters, normalize_mammogram, parse_inbreast_plist,
)
from dmgr_medical.evaluation.froc import _load_model, _passes_component_filter


@dataclass
class Mammogram:
    image_id: str
    patient_id: str
    image_path: Path
    image: np.ndarray
    lesion_masks: list[np.ndarray]
    lesion_ids: list[str]
    metadata: dict[str, object]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol(path: Path) -> dict[str, object]:
    protocol = yaml.safe_load(path.read_text())
    if protocol.get("status") != "implementation_ready":
        raise ValueError("full-mammogram protocol is not implementation_ready")
    scope = protocol["scope"]
    if scope.get("evaluation_unit") != "full_mammogram" or bool(scope.get("train_new_models")):
        raise ValueError("v1 is evaluation-only at full-mammogram scale")
    targets = [float(value) for value in protocol["evaluation"]["fp_targets"]]
    if targets != [0.25, 0.5, 1.0, 2.0, 4.0]:
        raise ValueError("v1 requires the locked five full-mammogram FP targets")
    if protocol["evaluation"]["threshold_source"] != "per_group_seed_cbis_validation_nonlesion_candidates":
        raise ValueError("test thresholds must come only from CBIS validation")
    if protocol["inference"].get("score_domain") != "logit":
        raise ValueError("v1 requires logits to preserve extreme-tail ranking precision")
    return protocol


def checkpoint_paths(protocol: dict[str, object]) -> dict[tuple[str, int], Path]:
    models = protocol["models"]
    result = {}
    for group, pattern in models["groups"].items():
        for seed in models["seeds"]:
            path = Path(str(pattern).format(seed=int(seed)))
            if not path.is_file():
                raise FileNotFoundError(f"missing checkpoint: {path}")
            result[(str(group), int(seed))] = path
    return result


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _aligned_mask(path: Path, shape: tuple[int, int], threshold: int) -> np.ndarray:
    mask = _read_gray(path)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > threshold


def load_cbis_mammograms(
    manifest: Path, *, split: str, mask_threshold: int, max_images: int | None = None,
) -> list[Mammogram]:
    frame = pd.read_csv(manifest)
    required = {
        "split", "patient_id", "case_id", "abnormality_id", "full_image_path",
        "roi_mask_path", "is_complete",
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"CBIS manifest missing columns: {sorted(missing)}")
    complete = frame["is_complete"] if frame["is_complete"].dtype == bool else (
        frame["is_complete"].astype(str).str.lower().isin({"true", "1", "yes"})
    )
    selected = frame[frame["split"].eq(split) & complete].copy()
    if selected.empty:
        raise ValueError(f"no complete CBIS records for split={split}")
    groups = list(selected.groupby("full_image_path", sort=True))
    if max_images is not None:
        groups = groups[:max_images]
    result = []
    for image_path_text, rows in groups:
        image_path = Path(str(image_path_text))
        image = _read_gray(image_path)
        masks, lesion_ids = [], []
        for _, row in rows.sort_values(["case_id", "abnormality_id"]).iterrows():
            mask = _aligned_mask(Path(str(row["roi_mask_path"])), image.shape, mask_threshold)
            if not mask.any():
                raise ValueError(f"empty aligned lesion mask: {row['case_id']}")
            masks.append(mask)
            lesion_ids.append(f"{row['case_id']}:a{row['abnormality_id']}")
        first = rows.iloc[0]
        image_id = "cbis_" + hashlib.sha256(str(image_path.resolve()).encode()).hexdigest()[:16]
        result.append(Mammogram(
            image_id=image_id, patient_id=str(first["patient_id"]),
            image_path=image_path, image=image, lesion_masks=masks, lesion_ids=lesion_ids,
            metadata={
                "dataset": "cbis", "split": split, "laterality": str(first.get("laterality", "")),
                "view": str(first.get("view", "")), "breast_density": str(first.get("breast_density", "")),
            },
        ))
    return result


def _inbreast_mask(shape: tuple[int, int], rois: list[np.ndarray], indices: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for index in indices:
        points = np.rint(rois[int(index)]).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, shape[1] - 1)
        points[:, 1] = np.clip(points[:, 1], 0, shape[0] - 1)
        if len(points) >= 3:
            cv2.fillPoly(mask, [points.reshape(-1, 1, 2)], 255)
        elif len(points) == 2:
            cv2.line(mask, tuple(points[0]), tuple(points[1]), 255, 2)
        else:
            cv2.circle(mask, tuple(points[0]), 2, 255, -1)
    return mask > 0


def load_inbreast_mammograms(
    release: Path, *, cluster_distance: float, min_cluster_rois: int,
    lower_percentile: float, upper_percentile: float, max_images: int | None = None,
) -> list[Mammogram]:
    dicom_dir, xml_dir = release / "AllDICOMs", release / "AllXML"
    table = pd.read_csv(release / "INbreast.csv", sep=";", dtype=str).fillna("")
    table["file_id"] = table["File Name"].astype(str).str.strip()
    metadata = {str(row["file_id"]): row for _, row in table.iterrows()}
    dicoms = sorted(dicom_dir.glob("*.dcm"))
    if len(dicoms) != 410:
        raise ValueError(f"expected 410 INbreast DICOMs, found {len(dicoms)}")
    if max_images is not None:
        dicoms = dicoms[:max_images]
    result = []
    for dicom_path in dicoms:
        file_id = dicom_path.name.split("_", 1)[0]
        patient_id = dicom_path.name.split("_")[1]
        dataset = pydicom.dcmread(dicom_path)
        pixels = dataset.pixel_array.astype(np.float32)
        pixels = pixels * float(getattr(dataset, "RescaleSlope", 1.0)) + float(
            getattr(dataset, "RescaleIntercept", 0.0)
        )
        image = normalize_mammogram(
            pixels, photometric=str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2")),
            lower_percentile=lower_percentile, upper_percentile=upper_percentile,
        )
        xml_path = xml_dir / f"{file_id}.xml"
        rois = parse_inbreast_plist(xml_path) if xml_path.is_file() else []
        centers = np.asarray([roi.mean(axis=0) for roi in rois], dtype=np.float64)
        clusters = eligible_clusters(
            cluster_calcifications(centers, max_distance=cluster_distance) if len(centers) else [],
            min_rois=min_cluster_rois,
        )
        lesion_masks = [_inbreast_mask(image.shape, rois, indices) for indices in clusters]
        row = metadata.get(file_id, {})
        result.append(Mammogram(
            image_id=f"inbreast_{file_id}", patient_id=patient_id, image_path=dicom_path,
            image=image, lesion_masks=lesion_masks,
            lesion_ids=[f"inbreast_{file_id}:cluster{index}" for index in range(len(clusters))],
            metadata={
                "dataset": "inbreast", "split": "external",
                "laterality": str(row.get("Laterality", "")), "view": str(row.get("View", "")),
                "breast_density": str(row.get("ACR", "")),
            },
        ))
    return result


def audit_cbis_manifest(manifest: Path) -> dict[str, object]:
    frame = pd.read_csv(manifest)
    complete = frame["is_complete"] if frame["is_complete"].dtype == bool else (
        frame["is_complete"].astype(str).str.lower().isin({"true", "1", "yes"})
    )
    result = {"manifest": str(manifest.resolve()), "manifest_sha256": sha256(manifest), "splits": {}}
    patient_sets, image_sets = {}, {}
    for split in ("train", "val", "test"):
        rows = frame[frame["split"].eq(split) & complete]
        patient_sets[split] = set(rows["patient_id"].astype(str))
        image_sets[split] = set(rows["full_image_path"].astype(str))
        result["splits"][split] = {
            "lesions": int(len(rows)), "patients": int(rows["patient_id"].nunique()),
            "mammograms": int(rows["full_image_path"].nunique()),
            "incomplete_rows": int((frame["split"].eq(split) & ~complete).sum()),
        }
    overlaps = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps[f"{left}_{right}_patient_overlap"] = len(patient_sets[left] & patient_sets[right])
        overlaps[f"{left}_{right}_image_overlap"] = len(image_sets[left] & image_sets[right])
    result["overlaps"] = overlaps
    result["audit_passed"] = not any(overlaps.values()) and all(
        result["splits"][split]["mammograms"] > 0 for split in ("val", "test")
    )
    return result


def _positions(size: int, crop: int, stride: int) -> np.ndarray:
    if size < crop:
        return np.asarray([0], dtype=np.int32)
    values = list(range(0, size - crop + 1, stride))
    if values[-1] != size - crop:
        values.append(size - crop)
    return np.asarray(values, dtype=np.int32)


def tissue_boxes(
    image: np.ndarray, *, crop_size: int, stride: int, tissue_threshold: int,
    minimum_tissue_fraction: float,
) -> np.ndarray:
    ys, xs = _positions(image.shape[0], crop_size, stride), _positions(image.shape[1], crop_size, stride)
    foreground = (image > tissue_threshold).astype(np.uint8)
    integral = cv2.integral(foreground, sdepth=cv2.CV_32S)
    boxes = []
    minimum = minimum_tissue_fraction * crop_size * crop_size
    for top in ys:
        bottom = min(int(top) + crop_size, image.shape[0])
        for left in xs:
            right = min(int(left) + crop_size, image.shape[1])
            count = integral[bottom, right] - integral[int(top), right] - integral[bottom, int(left)] + integral[int(top), int(left)]
            if count >= minimum:
                boxes.append((int(left), int(top), right, bottom))
    if not boxes:
        raise ValueError("mammogram produced no tissue windows")
    return np.asarray(boxes, dtype=np.float32)


@torch.no_grad()
def score_boxes(
    model: nn.Module, image: np.ndarray, boxes: np.ndarray, *, batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    scores = []
    for start in range(0, len(boxes), batch_size):
        selected = boxes[start:start + batch_size].astype(int)
        crops = np.stack([image[top:bottom, left:right] for left, top, right, bottom in selected])
        tensor = torch.from_numpy(crops.astype(np.float32)).unsqueeze(1).div_(127.5).sub_(1.0).to(device)
        # Do not apply sigmoid here. Full mammograms contain enough windows that
        # float32 sigmoid saturates many distinct high logits at exactly 1.0,
        # destroying the ordering needed below 1 FP per mammogram.
        scores.append(model(tensor).cpu().numpy())
    return np.concatenate(scores).astype(np.float64)


def select_candidates(
    image: np.ndarray, boxes: np.ndarray, scores: np.ndarray, *, pre_nms_topk: int,
    retained_candidates: int, nms_iou: float, component_filter: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    order = np.argsort(-scores)[:pre_nms_topk]
    selected_boxes, selected_scores = boxes[order], scores[order]
    keep = nms(
        torch.from_numpy(selected_boxes.astype(np.float32, copy=False)),
        torch.from_numpy(selected_scores.astype(np.float32, copy=False)),
        nms_iou,
    ).numpy()
    final_boxes, final_scores = [], []
    for index in keep:
        box = selected_boxes[int(index)].astype(int)
        left, top, right, bottom = box
        if component_filter != "off" and not _passes_component_filter(
            image[top:bottom, left:right], component_filter
        ):
            continue
        final_boxes.append(selected_boxes[int(index)])
        final_scores.append(selected_scores[int(index)])
        if len(final_boxes) == retained_candidates:
            break
    saturated = len(final_boxes) == retained_candidates
    return (np.asarray(final_boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(final_scores, dtype=np.float64), saturated)


def candidate_lesion_hits(boxes: np.ndarray, lesion_masks: list[np.ndarray]) -> np.ndarray:
    hits = np.zeros((len(boxes), len(lesion_masks)), dtype=bool)
    for box_index, box in enumerate(boxes.astype(int)):
        left, top, right, bottom = box
        for lesion_index, mask in enumerate(lesion_masks):
            hits[box_index, lesion_index] = bool(mask[top:bottom, left:right].any())
    return hits


def score_mammograms(
    mammograms: list[Mammogram], models: dict[tuple[str, int], nn.Module], *,
    inference: dict[str, object], device: torch.device,
) -> pd.DataFrame:
    rows = []
    for image_index, mammogram in enumerate(mammograms):
        boxes = tissue_boxes(
            mammogram.image, crop_size=int(inference["crop_size"]), stride=int(inference["stride"]),
            tissue_threshold=int(inference["tissue_threshold"]),
            minimum_tissue_fraction=float(inference["minimum_tissue_fraction"]),
        )
        for (group, seed), model in models.items():
            raw_scores = score_boxes(
                model, mammogram.image, boxes, batch_size=int(inference["batch_size"]), device=device
            )
            candidate_boxes, candidate_scores, saturated = select_candidates(
                mammogram.image, boxes, raw_scores,
                pre_nms_topk=int(inference["pre_nms_topk"]),
                retained_candidates=int(inference["retained_candidates"]),
                nms_iou=float(inference["nms_iou"]), component_filter=str(inference["component_filter"]),
            )
            hits = candidate_lesion_hits(candidate_boxes, mammogram.lesion_masks)
            for candidate_index, (box, score) in enumerate(zip(candidate_boxes, candidate_scores)):
                lesion_indices = np.flatnonzero(hits[candidate_index]).tolist()
                rows.append({
                    "dataset": mammogram.metadata["dataset"], "split": mammogram.metadata["split"],
                    "group": group, "seed": seed, "image_id": mammogram.image_id,
                    "patient_id": mammogram.patient_id, "candidate_index": candidate_index,
                    "left": int(box[0]), "top": int(box[1]), "right": int(box[2]), "bottom": int(box[3]),
                    "score": float(score), "is_false_positive": not lesion_indices,
                    "lesion_ids": "|".join(mammogram.lesion_ids[index] for index in lesion_indices),
                    "lesion_count": len(mammogram.lesion_ids), "candidate_list_saturated": saturated,
                })
        print(f"scored mammogram {image_index + 1}/{len(mammograms)} id={mammogram.image_id}", flush=True)
    return pd.DataFrame(rows)


def threshold_for_fp(candidates: pd.DataFrame, image_ids: list[str], target: float) -> float:
    false_scores = candidates[candidates["is_false_positive"]]["score"].to_numpy(dtype=float)
    if not len(false_scores):
        return float("inf")
    values, counts = np.unique(false_scores, return_counts=True)
    values, counts = values[::-1], counts[::-1]
    cumulative = np.cumsum(counts)
    valid = np.flatnonzero(cumulative <= target * len(image_ids) + 1e-9)
    return float(np.nextafter(values[0], np.inf)) if not len(valid) else float(values[int(valid[-1])])


def metrics_at_threshold(
    candidates: pd.DataFrame, mammograms: list[Mammogram], threshold: float,
) -> dict[str, float]:
    image_ids = [item.image_id for item in mammograms]
    active = candidates[candidates["score"] >= threshold]
    fp_counts = active[active["is_false_positive"]].groupby("image_id").size().reindex(image_ids, fill_value=0)
    detected = set()
    for value in active.loc[~active["is_false_positive"], "lesion_ids"].astype(str):
        detected.update(item for item in value.split("|") if item)
    lesion_ids = {lesion_id for mammogram in mammograms for lesion_id in mammogram.lesion_ids}
    return {
        "threshold": float(threshold), "mammograms": float(len(mammograms)),
        "lesions": float(len(lesion_ids)), "detected_lesions": float(len(detected & lesion_ids)),
        "sensitivity": float(len(detected & lesion_ids) / max(1, len(lesion_ids))),
        "fp_per_full_mammogram": float(fp_counts.mean()),
        "fp_per_full_mammogram_std": float(fp_counts.std(ddof=1)),
        "mammogram_fp_rate": float((fp_counts > 0).mean()),
    }


def build_validation_lock(
    candidates: pd.DataFrame, mammograms: list[Mammogram], protocol: dict[str, object], *,
    protocol_path: Path, checkpoint_map: dict[tuple[str, int], Path], candidates_path: Path,
) -> dict[str, object]:
    thresholds = {}
    image_ids = [item.image_id for item in mammograms]
    for (group, seed), rows in candidates.groupby(["group", "seed"]):
        thresholds[f"{group}:seed{int(seed)}"] = {
            str(float(target)): threshold_for_fp(rows, image_ids, float(target))
            for target in protocol["evaluation"]["fp_targets"]
        }
    return {
        "name": "full_mammogram_evaluation_v1_lock", "locked": True,
        "protocol": str(protocol_path.resolve()), "protocol_sha256": sha256(protocol_path),
        "validation_candidates": str(candidates_path.resolve()),
        "validation_candidates_sha256": sha256(candidates_path),
        "checkpoint_sha256": {f"{group}:seed{seed}": sha256(path)
                              for (group, seed), path in checkpoint_map.items()},
        "inference": protocol["inference"], "evaluation": protocol["evaluation"],
        "thresholds": thresholds, "cbis_test_used_for_lock": False, "inbreast_used_for_lock": False,
    }


def verify_lock(
    lock: dict[str, object], protocol_path: Path, checkpoint_map: dict[tuple[str, int], Path],
) -> None:
    if not lock.get("locked") or lock.get("cbis_test_used_for_lock") or lock.get("inbreast_used_for_lock"):
        raise ValueError("invalid full-mammogram validation lock")
    if lock.get("protocol_sha256") != sha256(protocol_path):
        raise ValueError("protocol changed after validation lock")
    actual = {f"{group}:seed{seed}": sha256(path) for (group, seed), path in checkpoint_map.items()}
    if lock.get("checkpoint_sha256") != actual:
        raise ValueError("checkpoint set changed after validation lock")


def evaluate_locked(
    candidates: pd.DataFrame, mammograms: list[Mammogram], lock: dict[str, object],
    targets: list[float],
) -> pd.DataFrame:
    rows = []
    for (group, seed), selected in candidates.groupby(["group", "seed"]):
        key = f"{group}:seed{int(seed)}"
        for target in targets:
            threshold = float(lock["thresholds"][key][str(float(target))])
            rows.append({"group": group, "seed": int(seed), "fp_target": target,
                         **metrics_at_threshold(selected, mammograms, threshold)})
    return pd.DataFrame(rows)


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    cpm = metrics.groupby(["group", "seed"], as_index=False)["sensitivity"].mean().rename(
        columns={"sensitivity": "cpm"}
    )
    return cpm.groupby("group")["cpm"].agg(["mean", "std"]).reset_index()
