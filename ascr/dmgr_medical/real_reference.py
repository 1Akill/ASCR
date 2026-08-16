"""Real-reference residual projection used by frozen ASCR v3."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.composition import lesion_mask, soft_alpha


def read_gray(path: object, *, base: Path | None = None) -> np.ndarray:
    value = Path(str(path))
    if base is not None and not value.is_absolute():
        value = base / value
    with Image.open(value) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def project_carrier_residual(
    image: np.ndarray,
    carrier: np.ndarray,
    support_mask: np.ndarray,
    strength: float,
) -> np.ndarray:
    selected = support_mask > 0
    result = image.copy()
    blended = carrier.astype(np.float32) + float(strength) * (
        image.astype(np.float32) - carrier.astype(np.float32)
    )
    result[selected] = np.rint(np.clip(blended[selected], 0.0, 255.0)).astype(
        np.uint8
    )
    return result


def carrier_residual_features(
    image: np.ndarray,
    carrier: np.ndarray,
    lesion_mask_array: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[float, float]:
    lesion = lesion_mask_array > 0
    support = support_mask > 0
    residual = (
        image.astype(np.float32) - carrier.astype(np.float32)
    ) / 255.0
    positive_core = np.maximum(residual[lesion], 0.0)
    count = min(
        len(positive_core),
        max(1, min(64, max(8, round(len(positive_core) * 0.01)))),
    )
    core_signal = float(np.partition(positive_core, -count)[-count:].mean())
    support_mae = float(np.abs(residual[support]).mean())
    return core_signal, support_mae


def conditional_reference_target(
    core_signal: float,
    reference_core: np.ndarray,
    reference_mae: np.ndarray,
    *,
    neighbors: int,
    quantile: float,
) -> float:
    indices = np.argsort(
        np.abs(reference_core - float(core_signal)), kind="stable"
    )[:neighbors]
    return float(np.quantile(reference_mae[indices], quantile))


def solve_real_reference_strength(
    image: np.ndarray,
    carrier: np.ndarray,
    lesion: np.ndarray,
    support: np.ndarray,
    reference_core: np.ndarray,
    reference_mae: np.ndarray,
    *,
    neighbors: int,
    quantile: float,
    min_strength: float,
    max_strength: float,
    grid_step: float,
) -> dict[str, float]:
    steps = int(np.ceil((max_strength - min_strength) / grid_step))
    grid = np.linspace(min_strength, max_strength, steps + 1)
    best: tuple[float, float, float, float, float] | None = None
    for strength in grid:
        projected = project_carrier_residual(image, carrier, support, strength)
        core_signal, support_mae = carrier_residual_features(
            projected, carrier, lesion, support
        )
        target = conditional_reference_target(
            core_signal,
            reference_core,
            reference_mae,
            neighbors=neighbors,
            quantile=quantile,
        )
        relative_error = abs(support_mae - target) / max(target, 1e-8)
        candidate = (
            relative_error,
            -float(strength),
            core_signal,
            support_mae,
            target,
        )
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        raise ValueError("strength grid is empty")
    error, negative_strength, core_signal, support_mae, target = best
    return {
        "strength": -negative_strength,
        "projected_core_signal": core_signal,
        "projected_support_mae": support_mae,
        "reference_target_mae": target,
        "relative_target_error": error,
    }


def balanced_conditional_strengths(
    reference_strengths: np.ndarray,
    *,
    offset: int = 0,
    fixed_levels: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50),
) -> tuple[np.ndarray, np.ndarray]:
    reference = np.asarray(reference_strengths, dtype=np.float64)
    anchors = np.asarray(fixed_levels, dtype=np.float64)
    component_count = len(anchors) + 1
    components = np.arange(len(reference), dtype=np.int64) % component_count
    components = np.roll(components, -(int(offset) % len(reference)))
    strengths = np.empty_like(reference)
    fixed = components < len(anchors)
    strengths[fixed] = anchors[components[fixed]]
    strengths[~fixed] = reference[~fixed]
    return strengths, components


def build_real_reference(
    manifest: Path,
    *,
    inpaint_radius: int,
    alpha_dilate: int,
    alpha_blur_sigma: float,
) -> pd.DataFrame:
    frame = pd.read_csv(manifest)
    selected = frame[frame["kind"].eq("local") & frame["split"].eq("train")]
    rows: list[dict[str, object]] = []
    for row in selected.itertuples():
        image = read_gray(row.image_path, base=manifest.parent)
        annotation = read_gray(row.mask_path, base=manifest.parent) > 0
        derived = lesion_mask(image)
        constrained = derived & annotation
        lesion = constrained if constrained.any() else derived
        support = soft_alpha(
            lesion, dilate=alpha_dilate, blur_sigma=alpha_blur_sigma
        ) > 0.01
        carrier = cv2.inpaint(
            image,
            support.astype(np.uint8) * 255,
            float(inpaint_radius),
            cv2.INPAINT_TELEA,
        )
        core_signal, support_mae = carrier_residual_features(
            image, carrier, lesion, support
        )
        rows.append(
            {
                "patch_id": str(row.patch_id),
                "core_signal": core_signal,
                "support_mae": support_mae,
                "support_pixels": int(support.sum()),
            }
        )
    return pd.DataFrame(rows)
