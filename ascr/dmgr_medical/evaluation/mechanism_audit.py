"""Three-axis audit for paired ASCR mechanism-ablation manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image


PAIR_COLUMNS = (
    "sample_id",
    "background_path",
    "local_path",
    "top",
    "left",
    "patch_size",
)


def _read(path: object) -> np.ndarray:
    with Image.open(Path(str(path))) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _resolve(value: object, manifest: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def _ssim_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    x = a[mask].astype(np.float64) / 255.0
    y = b[mask].astype(np.float64) / 255.0
    if x.size < 2:
        return 1.0
    ux, uy = float(x.mean()), float(y.mean())
    vx, vy = float(x.var()), float(y.var())
    cov = float(np.mean((x - ux) * (y - uy)))
    c1, c2 = 0.01**2, 0.03**2
    return float(
        ((2 * ux * uy + c1) * (2 * cov + c2))
        / ((ux * ux + uy * uy + c1) * (vx + vy + c2) + 1e-12)
    )


def _gradient(image: np.ndarray) -> np.ndarray:
    normalized = image.astype(np.float32) / 255.0
    gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _pixel_edge_perimeter(component: np.ndarray) -> float:
    """Return a nonzero grid-edge perimeter, including for one-pixel objects."""
    padded = np.pad(component.astype(np.int16), 1, mode="constant")
    vertical = np.abs(np.diff(padded, axis=0)).sum()
    horizontal = np.abs(np.diff(padded, axis=1)).sum()
    return float(vertical + horizontal)


def _actual_calcification_metrics(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    support_mask: np.ndarray,
) -> dict[str, float]:
    normalized = image.astype(np.float32) / 255.0
    lowpass = cv2.GaussianBlur(normalized, (0, 0), sigmaX=1.2, sigmaY=1.2)
    highpass = normalized - lowpass
    kernel = np.ones((11, 11), dtype=np.uint8)
    ring = (cv2.dilate(support_mask.astype(np.uint8), kernel) > 0) & ~support_mask
    reference = highpass[ring]
    if not reference.size:
        reference = highpass[~support_mask]
    median = float(np.median(reference)) if reference.size else 0.0
    mad = float(np.median(np.abs(reference - median))) if reference.size else 0.0
    threshold = max(median + 4.0 * 1.4826 * mad, 1.0 / 255.0)
    candidates = (highpass > threshold) & support_mask

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        candidates.astype(np.uint8), connectivity=8
    )
    areas: list[float] = []
    compactness: list[float] = []
    centers: list[np.ndarray] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not 1 <= area <= 256:
            continue
        component = (labels == label).astype(np.uint8)
        perimeter = _pixel_edge_perimeter(component)
        areas.append(float(area))
        compactness.append(
            float(4.0 * np.pi * area / (perimeter * perimeter + 1e-12))
        )
        centers.append(centroids[label].astype(np.float64))

    lesion_values = normalized[lesion_mask]
    ring_values = normalized[ring]
    background_level = float(np.median(ring_values)) if ring_values.size else 0.0
    if centers:
        center_array = np.stack(centers)
        delta = center_array[:, None, :] - center_array[None, :, :]
        cluster_span = float(np.sqrt(np.square(delta).sum(axis=2)).max())
    else:
        cluster_span = 0.0
    return {
        "calc_component_count": float(len(areas)),
        "calc_total_area": float(sum(areas)),
        "calc_area_p50": float(np.median(areas)) if areas else 0.0,
        "calc_area_p95": float(np.percentile(areas, 95)) if areas else 0.0,
        "calc_compactness_mean": float(np.mean(compactness)) if compactness else 0.0,
        "calc_cluster_span": cluster_span,
        "lesion_peak_contrast": (
            float(np.percentile(lesion_values, 99) - background_level)
            if lesion_values.size
            else 0.0
        ),
        "lesion_mean_contrast": (
            float(np.mean(lesion_values) - background_level)
            if lesion_values.size
            else 0.0
        ),
        "lesion_highpass_mean": (
            float(np.mean(np.abs(highpass[lesion_mask])))
            if lesion_mask.any()
            else 0.0
        ),
        "lesion_highpass_p95": (
            float(np.percentile(np.abs(highpass[lesion_mask]), 95))
            if lesion_mask.any()
            else 0.0
        ),
    }


def sample_metrics(row: pd.Series, manifest: Path) -> dict[str, float | str]:
    image = _read(_resolve(row["image_path"], manifest))
    background = _read(_resolve(row["background_path"], manifest))
    lesion = _read(_resolve(row["mask_path"], manifest)) > 0
    support = _read(_resolve(row["support_mask_path"], manifest)) > 0
    if not (image.shape == background.shape == lesion.shape == support.shape):
        raise ValueError(f"shape mismatch for {row['sample_id']}")
    if not lesion.any() or not support.any() or not np.all(lesion <= support):
        raise ValueError(f"invalid lesion/support mask for {row['sample_id']}")

    pixel_diff = np.abs(image.astype(np.float32) - background.astype(np.float32)) / 255.0
    gradient_diff = np.abs(_gradient(image) - _gradient(background))
    outside_mask = ~lesion
    outside_support = ~support
    support_background = support & ~lesion
    metrics: dict[str, float | str] = {
        "sample_id": str(row["sample_id"]),
        "outside_mask_mae": float(pixel_diff[outside_mask].mean()),
        "outside_mask_max_abs": float(pixel_diff[outside_mask].max()),
        "outside_support_mae": float(pixel_diff[outside_support].mean()),
        "outside_support_max_abs": float(pixel_diff[outside_support].max()),
        "support_background_mae": float(pixel_diff[support_background].mean()),
        "support_background_max_abs": float(pixel_diff[support_background].max()),
        "support_background_edge_mae": float(gradient_diff[support_background].mean()),
        "support_background_edge_max": float(gradient_diff[support_background].max()),
        "support_background_ssim": _ssim_masked(image, background, support_background),
    }
    metrics.update(_actual_calcification_metrics(image, lesion, support))
    return metrics


def _summary(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = [column for column in frame.columns if column not in {"group", "sample_id"}]
    rows: list[dict[str, Any]] = []
    for group, subset in frame.groupby("group", sort=True):
        for metric in numeric:
            values = subset[metric].astype(float)
            rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "count": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "p50": float(values.quantile(0.50)),
                    "p95": float(values.quantile(0.95)),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def _pair_signature(frame: pd.DataFrame) -> list[tuple[str, ...]]:
    if missing := set(PAIR_COLUMNS) - set(frame.columns):
        raise ValueError(f"paired manifest missing columns: {sorted(missing)}")
    return [tuple(str(row[column]) for column in PAIR_COLUMNS) for _, row in frame.iterrows()]


def _real_lesion_reference(manifest: Path) -> pd.DataFrame:
    frame = pd.read_csv(manifest)
    required = {"kind", "split", "image_path", "mask_path"}
    if missing := required - set(frame.columns):
        raise ValueError(f"real Local manifest missing columns: {sorted(missing)}")
    selected = frame[frame["kind"].eq("local") & frame["split"].eq("train")]
    if selected.empty:
        raise ValueError("real Local manifest has no local/train rows")
    rows: list[dict[str, float | str]] = []
    kernel = np.ones((9, 9), dtype=np.uint8)
    for index, row in selected.iterrows():
        image = _read(_resolve(row["image_path"], manifest))
        lesion = _read(_resolve(row["mask_path"], manifest)) > 0
        support = cv2.dilate(lesion.astype(np.uint8), kernel) > 0
        rows.append(
            {
                "sample_id": str(row.get("patch_id", index)),
                **_actual_calcification_metrics(image, lesion, support),
            }
        )
    return pd.DataFrame(rows)


def audit(
    manifests: dict[str, Path],
    pair_reference: Path,
    real_local_manifest: Path,
    output_dir: Path,
    limit: int,
) -> dict[str, Any]:
    reference = pd.read_csv(pair_reference).head(limit)
    signature = _pair_signature(reference)
    rows: list[dict[str, Any]] = []
    for group, manifest in manifests.items():
        frame = pd.read_csv(manifest).head(limit)
        if len(frame) != limit:
            raise ValueError(f"{group} has {len(frame)} rows; expected {limit}")
        if _pair_signature(frame) != signature:
            raise ValueError(f"paired source/coordinate lock failed for {group}")
        for _, row in frame.iterrows():
            rows.append({"group": group, **sample_metrics(row, manifest)})

    row_frame = pd.DataFrame(rows)
    summary = _summary(row_frame)
    real_reference = _real_lesion_reference(real_local_manifest)
    lesion_metrics = [
        column for column in real_reference.columns if column != "sample_id"
    ]
    realism_rows: list[dict[str, Any]] = []
    for metric in lesion_metrics:
        real_values = real_reference[metric].astype(float)
        real_mean = float(real_values.mean())
        real_std = float(real_values.std(ddof=1)) if len(real_values) > 1 else 0.0
        for group, subset in row_frame.groupby("group", sort=True):
            generated_mean = float(subset[metric].astype(float).mean())
            realism_rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "generated_mean": generated_mean,
                    "real_train_mean": real_mean,
                    "real_train_std": real_std,
                    "standardized_shift": (
                        (generated_mean - real_mean) / real_std
                        if real_std > 1e-12
                        else 0.0
                    ),
                }
            )
    realism = pd.DataFrame(realism_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    row_frame.to_csv(output_dir / "three_axis_rows.csv", index=False)
    summary.to_csv(output_dir / "three_axis_summary.csv", index=False)
    real_reference.to_csv(output_dir / "real_lesion_reference_rows.csv", index=False)
    realism.to_csv(output_dir / "lesion_realism_shift.csv", index=False)
    exact = summary[
        summary["metric"].isin({"outside_support_mae", "outside_support_max_abs"})
    ]
    outside_support_exact = bool((exact["max"] <= 1e-12).all())
    result = {
        "groups": sorted(manifests),
        "sample_count_per_group": limit,
        "pair_lock_passed": True,
        "outside_support_exact_all_groups": outside_support_exact,
        "rows": str((output_dir / "three_axis_rows.csv").resolve()),
        "summary": str((output_dir / "three_axis_summary.csv").resolve()),
        "lesion_realism_shift": str(
            (output_dir / "lesion_realism_shift.csv").resolve()
        ),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# ASCR 机制消融三轴质量审计",
        "",
        f"- 每组配对样本数：{limit}",
        "- 背景、Local 来源与插入坐标锁：通过",
        f"- 所有组 support 外像素精确保持：{'是' if outside_support_exact else '否'}",
        "",
        "三轴定义：",
        "",
        "1. 解剖保持：support 内非病灶区域的像素、边缘和 masked SSIM。",
        "2. 病灶真实性：实际亮点数量、面积、紧致度、簇跨度、对比度和高频响应，并与真实 CBIS train Local 分布比较。",
        "3. 区域外保真：mask 外与 support 外的平均/最大绝对误差。",
        "",
        "完整数值见 `three_axis_summary.csv` 和 `lesion_realism_shift.csv`。",
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def parse_named_manifest(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError("manifest must use NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise ValueError("manifest must use non-empty NAME=PATH")
    return name, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--pair-reference", type=Path, required=True)
    parser.add_argument("--real-local-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=66)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifests = dict(parse_named_manifest(value) for value in args.manifest)
    result = audit(
        manifests,
        args.pair_reference,
        args.real_local_manifest,
        args.output_dir,
        args.limit,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
