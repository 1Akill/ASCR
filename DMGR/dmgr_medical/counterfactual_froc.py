"""Pure utilities for scoring ASCR intervention pairs before FROC filtering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PAIR_COLUMNS = {
    "sample_id",
    "patient_id",
    "image_path",
    "background_path",
    "mask_path",
    "support_mask_path",
}


def load_intervention_pairs(manifest: Path, *, fold_column: str) -> pd.DataFrame:
    """Load paired rows and reject duplicate samples or cross-fold patients."""
    manifest = Path(manifest)
    frame = pd.read_csv(manifest)
    required = PAIR_COLUMNS | {fold_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Intervention manifest missing columns: {sorted(missing)}")
    if frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
        raise ValueError("Intervention manifest must contain unique sample_id values")
    if frame[fold_column].isna().any() or (frame[fold_column].astype(str).str.strip() == "").any():
        raise ValueError(f"Intervention manifest has empty {fold_column} values")
    if frame["patient_id"].isna().any() or (frame["patient_id"].astype(str).str.strip() == "").any():
        raise ValueError("Intervention manifest has empty patient_id values")
    patient_folds = frame.groupby(frame["patient_id"].astype(str))[fold_column].nunique()
    if (patient_folds > 1).any():
        patients = patient_folds[patient_folds > 1].index.tolist()
        raise ValueError(f"Patients assigned to multiple folds: {patients[:10]}")
    result = frame.copy()
    for column in ("image_path", "background_path", "mask_path", "support_mask_path"):
        result[column] = result[column].map(
            lambda value: str((manifest.parent / Path(str(value))).resolve())
            if not Path(str(value)).is_absolute()
            else str(Path(str(value)).resolve())
        )
    result["fold"] = result[fold_column].astype(str)
    return result


def candidate_partition(boxes: np.ndarray, lesion_mask: np.ndarray) -> np.ndarray:
    """Return flags identifying fixed-grid boxes that overlap the lesion mask."""
    flags: list[bool] = []
    for box in boxes:
        left, top, right, bottom = box.astype(int)
        flags.append(bool(lesion_mask[top:bottom, left:right].any()))
    result = np.asarray(flags, dtype=bool)
    if not result.any() or result.all():
        raise ValueError("Candidate grid must contain both lesion and background candidates")
    return result


def candidate_regions(
    boxes: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition boxes into lesion, support-only ring, and far background."""
    lesion = np.asarray(lesion_mask, dtype=bool)
    support = np.asarray(support_mask, dtype=bool)
    if lesion.shape != support.shape or lesion.ndim != 2:
        raise ValueError("lesion_mask and support_mask must have matching 2D shapes")
    if np.any(lesion & ~support):
        raise ValueError("support_mask must contain lesion_mask")

    lesion_flags: list[bool] = []
    support_flags: list[bool] = []
    for box in boxes:
        left, top, right, bottom = box.astype(int)
        lesion_flags.append(bool(lesion[top:bottom, left:right].any()))
        support_flags.append(bool(support[top:bottom, left:right].any()))

    lesion_array = np.asarray(lesion_flags, dtype=bool)
    support_array = np.asarray(support_flags, dtype=bool)
    ring_array = support_array & ~lesion_array
    far_array = ~support_array
    if not lesion_array.any():
        raise ValueError("Candidate grid must contain lesion candidates")
    if not ring_array.any():
        raise ValueError("Candidate grid must contain support-only ring candidates")
    if not far_array.any():
        raise ValueError("Candidate grid must contain far-background candidates")
    return lesion_array, ring_array, far_array


def counterfactual_utility(
    *,
    plus_logits: np.ndarray,
    minus_logits: np.ndarray,
    lesion_flags: np.ndarray,
    ring_flags: np.ndarray,
    far_background_flags: np.ndarray,
    eta: float,
    lesion_quantile: float = 0.75,
    background_quantile: float = 0.90,
) -> dict[str, float]:
    """Aggregate paired logits into lesion benefit and lesion-adjacent drift."""
    plus = np.asarray(plus_logits, dtype=np.float64)
    minus = np.asarray(minus_logits, dtype=np.float64)
    flags = np.asarray(lesion_flags, dtype=bool)
    ring = np.asarray(ring_flags, dtype=bool)
    far = np.asarray(far_background_flags, dtype=bool)
    if plus.shape != minus.shape or plus.ndim != 2:
        raise ValueError("plus_logits and minus_logits must have matching [checkpoint, candidate] shape")
    if plus.shape[1] != len(flags) or flags.shape != ring.shape or flags.shape != far.shape:
        raise ValueError("candidate flags must match the candidate count")
    if eta < 0:
        raise ValueError("eta must be non-negative")
    if not 0 <= lesion_quantile <= 1 or not 0 <= background_quantile <= 1:
        raise ValueError("utility quantiles must be in [0, 1]")
    if np.any(flags & ring) or np.any(flags & far) or np.any(ring & far):
        raise ValueError("lesion, ring, and far-background flags must be disjoint")
    if not flags.any() or not ring.any() or not far.any():
        raise ValueError("Utility requires lesion, ring, and far-background candidates")
    delta = np.median(plus - minus, axis=0)
    lesion_margin = float(np.quantile(delta[flags], lesion_quantile))
    ring_drift = float(np.quantile(np.abs(delta[ring]), background_quantile))
    far_background_drift = float(np.quantile(np.abs(delta[far]), background_quantile))
    return {
        "lesion_margin": lesion_margin,
        "ring_drift": ring_drift,
        "background_drift": ring_drift,
        "far_background_drift": far_background_drift,
        "utility": lesion_margin - float(eta) * ring_drift,
    }


def select_by_stratum(frame: pd.DataFrame, *, select_fraction: float) -> pd.DataFrame:
    """Select a deterministic top fraction independently in each clinical stratum."""
    if not 0 < select_fraction <= 1:
        raise ValueError("select_fraction must be in (0, 1]")
    required = {"sample_id", "assessment", "pathology", "utility"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Utility frame missing columns: {sorted(missing)}")
    result = frame.copy()
    result["assessment"] = result["assessment"].fillna("missing").astype(str).replace("", "missing")
    result["pathology"] = result["pathology"].fillna("missing").astype(str).replace("", "missing")
    result["selected"] = False
    for _, group in result.groupby(["assessment", "pathology"], sort=True, dropna=False):
        count = int(np.ceil(len(group) * select_fraction))
        chosen = group.sort_values(["utility", "sample_id"], ascending=[False, True]).head(count).index
        result.loc[chosen, "selected"] = True
    return result
