"""Patch-classification metrics and validation inference."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_rank_sum = float(ranks[labels == 1].sum())
    return (pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    sorted_labels = labels[np.argsort(-scores)]
    precision = np.cumsum(sorted_labels == 1) / (np.arange(len(labels)) + 1)
    return float((precision * (sorted_labels == 1)).sum() / positives)


def sensitivity_at_fpr(labels: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1], -np.inf]
    positives = max(1, int(labels.sum()))
    negatives = max(1, int(len(labels) - labels.sum()))
    best = 0.0
    for threshold in thresholds:
        pred = scores >= threshold
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        if fp / negatives <= max_fpr:
            best = max(best, tp / positives)
    return float(best)


def classification_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    pred = scores >= 0.5
    positives = max(1, int(labels.sum()))
    negatives = max(1, int(len(labels) - labels.sum()))
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    recall, fpr, specificity = tp / positives, fp / negatives, tn / negatives
    return {
        "val_auc": float(auc(labels, scores)),
        "val_average_precision": float(average_precision(labels, scores)),
        "val_accuracy_at_0_5": float((tp + tn) / len(labels)),
        "val_balanced_accuracy_at_0_5": float((recall + specificity) / 2.0),
        "val_recall_at_0_5": float(recall),
        "val_specificity_at_0_5": float(specificity),
        "val_precision_at_0_5": float(tp / max(1, tp + fp)),
        "val_fpr_at_0_5": float(fpr),
        "val_normal_patch_fp_rate_at_0_5": float(fpr),
        "val_sensitivity_at_fpr_1pct": sensitivity_at_fpr(labels, scores, 0.01),
        "val_sensitivity_at_fpr_5pct": sensitivity_at_fpr(labels, scores, 0.05),
        "val_sensitivity_at_fpr_10pct": sensitivity_at_fpr(labels, scores, 0.10),
        "val_positive_mean_prob": float(scores[labels == 1].mean()),
        "val_negative_mean_prob": float(scores[labels == 0].mean()),
        "val_tp_at_0_5": float(tp), "val_fp_at_0_5": float(fp),
        "val_tn_at_0_5": float(tn), "val_fn_at_0_5": float(fn),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, float], list[dict[str, object]]]:
    model.eval()
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    for batch in loader:
        image = batch["image"].to(device)
        label = batch["label"].cpu().numpy().astype(np.int64)
        score = torch.sigmoid(model(image)).detach().cpu().numpy()
        labels.append(label)
        scores.append(score)
        for sample_id, source, y, probability in zip(
            batch["sample_id"], batch["source"], label, score, strict=True
        ):
            rows.append({"sample_id": str(sample_id), "source": str(source),
                "label": int(y), "probability": float(probability)})
    return classification_metrics(np.concatenate(labels), np.concatenate(scores)), rows
