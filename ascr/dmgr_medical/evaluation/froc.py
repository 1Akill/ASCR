"""Candidate proposal and FROC helpers for the frozen detector."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from dmgr_medical.patch_models import build_patch_model


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def _high_frequency_rms(image: np.ndarray, *, sigma: float) -> float:
    """Return Gaussian-residual RMS in normalized intensity units."""
    if sigma <= 0:
        raise ValueError("spectral normalization sigma must be positive")
    source = image.astype(np.float32, copy=False)
    lowpass = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma, sigmaY=sigma)
    residual = (source - lowpass) / 255.0
    return float(np.sqrt(np.mean(np.square(residual), dtype=np.float64)))


def _cap_high_frequency(
    image: np.ndarray,
    *,
    target_rms: float | None,
    sigma: float,
) -> np.ndarray:
    """Shrink only excess Gaussian residual energy while preserving low pass."""
    if target_rms is None:
        return image
    if target_rms <= 0:
        raise ValueError("spectral normalization target RMS must be positive")
    source = image.astype(np.float32, copy=False)
    lowpass = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma, sigmaY=sigma)
    residual = source - lowpass
    current_rms = float(
        np.sqrt(np.mean(np.square(residual / 255.0), dtype=np.float64))
    )
    if current_rms <= target_rms or current_rms <= 1e-12:
        return source
    scale = float(target_rms / current_rms)
    return np.clip(lowpass + scale * residual, 0.0, 255.0).astype(np.float32)


def _positions(size: int, crop_size: int, stride: int) -> list[int]:
    positions = list(range(0, size - crop_size + 1, stride))
    last = size - crop_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def _window_batch(image: np.ndarray, *, crop_size: int, stride: int) -> tuple[torch.Tensor, np.ndarray]:
    ys = _positions(image.shape[0], crop_size, stride)
    xs = _positions(image.shape[1], crop_size, stride)
    crops: list[np.ndarray] = []
    boxes: list[tuple[float, float, float, float]] = []
    for top in ys:
        for left in xs:
            crops.append(image[top : top + crop_size, left : left + crop_size])
            boxes.append((left, top, left + crop_size, top + crop_size))
    array = np.stack(crops).astype(np.float32)
    tensor = torch.from_numpy(array).unsqueeze(1).div_(127.5).sub_(1.0)
    return tensor, np.asarray(boxes, dtype=np.float32)


def _passes_component_filter(crop: np.ndarray, mode: str) -> bool:
    if mode == "off":
        return True
    if mode != "light":
        raise ValueError(f"Unsupported component filter: {mode}")
    normalized = crop.astype(np.float32) / 255.0
    median = float(np.median(normalized))
    mad = float(np.median(np.abs(normalized - median)))
    max_value = float(np.max(normalized))
    if max_value <= median + 0.04:
        return False
    robust_threshold = median + 3.5 * 1.4826 * mad
    flattened = normalized.ravel()
    percentile_index = int(0.99 * (flattened.size - 1))
    percentile_threshold = float(np.partition(flattened, percentile_index)[percentile_index])
    threshold = max(robust_threshold, percentile_threshold)
    if threshold >= max_value:
        threshold = max_value - 1e-6
    mask = (normalized > threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not (1 <= area <= 128):
            continue
        component_values = normalized[labels == label]
        if float(np.max(component_values)) - median >= 0.04:
            return True
    return False


def _component_filter_mask(
    image: np.ndarray,
    boxes: np.ndarray,
    *,
    mode: str,
) -> np.ndarray:
    if mode == "off":
        return np.ones(len(boxes), dtype=bool)
    keep: list[bool] = []
    for box in boxes:
        left, top, right, bottom = box.astype(int)
        crop = image[top:bottom, left:right]
        keep.append(_passes_component_filter(crop, mode))
    return np.asarray(keep, dtype=bool)


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-6)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order):
        current = int(order[0])
        keep.append(current)
        if len(order) == 1:
            break
        rest = order[1:]
        overlaps = _iou(boxes[current], boxes[rest])
        order = rest[overlaps <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


@torch.no_grad()
def _score_candidate_grid(
    model: nn.Module,
    image: np.ndarray,
    *,
    crop_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every sliding-window candidate before image-dependent filtering."""
    tensors, boxes = _window_batch(image, crop_size=crop_size, stride=stride)
    scores: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(tensors), batch_size):
        batch = tensors[start : start + batch_size].to(device)
        scores.append(model(batch).detach().cpu().numpy())
    logits = np.concatenate(scores)
    return boxes, logits


@torch.no_grad()
def _predict_candidates(
    model: nn.Module,
    image: np.ndarray,
    *,
    image_key: str,
    crop_size: int,
    stride: int,
    batch_size: int,
    nms_iou: float,
    component_filter: str,
    component_cache: dict[tuple[str, str, int, int], np.ndarray] | None,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    boxes, logits = _score_candidate_grid(
        model,
        image,
        crop_size=crop_size,
        stride=stride,
        batch_size=batch_size,
        device=device,
    )
    score_array = 1.0 / (1.0 + np.exp(-logits))
    cache_key = (component_filter, image_key, int(crop_size), int(stride))
    if component_cache is not None and cache_key in component_cache:
        component_keep = component_cache[cache_key]
    else:
        component_keep = _component_filter_mask(image, boxes, mode=component_filter)
        if component_cache is not None:
            component_cache[cache_key] = component_keep
    boxes = boxes[component_keep]
    score_array = score_array[component_keep]
    keep = _nms(boxes, score_array, nms_iou)
    return boxes[keep], score_array[keep]

def _load_model(model_path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    checkpoint_args = checkpoint.get("args", {})
    architecture = checkpoint_args.get("model_arch", "resnet18")
    model = build_patch_model(architecture).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model

def _mask_hit(box: np.ndarray, mask: np.ndarray) -> bool:
    left, top, right, bottom = box.astype(int)
    region = mask[top:bottom, left:right]
    return bool(region.any())

def _threshold_for_fp(normal_candidates: list[np.ndarray], target_fp: float) -> float:
    scores = np.concatenate(normal_candidates) if normal_candidates else np.asarray([], dtype=np.float64)
    if not len(scores):
        return float("inf")
    n_images = max(1, len(normal_candidates))
    values, counts = np.unique(scores, return_counts=True)
    values = values[::-1]
    counts = counts[::-1]
    cumulative = np.cumsum(counts)
    allowed = float(target_fp) * n_images
    valid = np.flatnonzero(cumulative <= allowed + 1e-9)
    if not len(valid):
        return float(np.nextafter(values[0], np.inf))
    return float(values[int(valid[-1])])
