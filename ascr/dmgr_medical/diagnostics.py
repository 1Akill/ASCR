"""No-GPU diagnostics for CBIS-DDSM generation readiness."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.quality import summarize_distribution


_MANIFEST_COLUMNS = {"kind", "split", "image_path"}


def _load_grayscale(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected grayscale image: {path}")
    return array


def _manifest_paths(manifest: Path, kind: str, split: str) -> list[Path]:
    frame = pd.read_csv(manifest)
    missing = _MANIFEST_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    selected = frame.loc[
        (frame["kind"] == kind) & (frame["split"] == split), "image_path"
    ]
    if selected.empty:
        raise ValueError(f"Manifest has no {kind!r} rows for split {split!r}")
    paths: list[Path] = []
    for value in selected:
        path = Path(str(value))
        if not path.is_absolute():
            path = manifest.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image does not exist: {path}")
        paths.append(path)
    return paths


def _select_paths(paths: list[Path], max_count: int, seed: int) -> list[Path]:
    if isinstance(max_count, bool) or not isinstance(max_count, int) or max_count <= 0:
        raise ValueError("max_count must be a positive int")
    if len(paths) <= max_count:
        return sorted(paths)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(paths), size=max_count, replace=False))
    return [paths[int(index)] for index in indices]


def _jsonable_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "metrics": summary["metrics"],
        "row_count": len(summary["rows"]),
    }


def _write_grid(paths: list[Path], destination: Path, max_images: int = 64) -> None:
    selected = paths[:max_images]
    if not selected:
        return
    images = [Image.open(path).convert("L") for path in selected]
    width, height = images[0].size
    side = math.ceil(math.sqrt(len(images)))
    grid = Image.new("L", (side * width, side * height))
    for index, image in enumerate(images):
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)
        grid.paste(image, ((index % side) * width, (index // side) * height))
        image.close()
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid.save(destination)


def diagnose_local_patches(
    manifest: Path,
    output_dir: Path,
    *,
    max_per_split: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize real Local patch quality without using the GPU."""
    manifest = Path(manifest)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "kind": "local_patch_diagnostics",
        "manifest": str(manifest),
        "max_per_split": max_per_split,
        "seed": seed,
        "splits": {},
    }
    for split_offset, split in enumerate(("train", "val")):
        all_paths = _manifest_paths(manifest, "local", split)
        selected_paths = _select_paths(all_paths, max_per_split, seed + split_offset)
        images = [_load_grayscale(path) for path in selected_paths]
        summary = summarize_distribution(images, "local")
        result["splits"][split] = {
            "available_count": len(all_paths),
            "sample_count": len(selected_paths),
            "example_paths": [str(path) for path in selected_paths[:16]],
            **_jsonable_summary(summary),
        }
        _write_grid(selected_paths, output_dir / f"local_patch_grid_{split}.png")

    report_path = output_dir / "local_patch_diagnostics.json"
    report_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_number}")
        rows.append(value)
    if not rows:
        raise ValueError(f"Training log is empty: {path}")
    return rows


def _series_stats(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    pairs = [
        (int(row["step"]), float(row[key]))
        for row in rows
        if key in row and row[key] is not None
    ]
    if not pairs:
        return {"count": 0}
    steps = [step for step, _ in pairs]
    values = np.array([value for _, value in pairs], dtype=np.float64)
    best_index = int(np.argmin(values))
    first = float(values[0])
    last = float(values[-1])
    return {
        "count": len(pairs),
        "first": first,
        "last": last,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean_last_10": float(np.mean(values[-10:])),
        "last_over_first": float(last / first) if first != 0.0 else None,
        "best_step": steps[best_index],
        "best": float(values[best_index]),
    }


def summarize_training_log(path: Path, branch: str) -> dict[str, Any]:
    """Summarize train/validation loss trends from metrics.jsonl."""
    path = Path(path)
    rows = _read_jsonl(path)
    steps = [int(row["step"]) for row in rows if "step" in row]
    if not steps:
        raise ValueError(f"Training log has no step values: {path}")
    return {
        "branch": branch,
        "path": str(path),
        "steps": {
            "first": steps[0],
            "last": steps[-1],
            "count": len(steps),
        },
        "train_loss": _series_stats(rows, "train_loss"),
        "val_loss": _series_stats(rows, "val_loss"),
    }


def build_gpu_comparison_commands(
    checkpoint: Path,
    output_root: Path,
    branch: str,
    num_samples: int,
    batch_size: int,
    seed: int,
) -> dict[str, str]:
    """Return commands for a later GPU DDIM-vs-DDPM sampling comparison."""
    checkpoint = Path(checkpoint)
    output_root = Path(output_root)
    common = (
        "python scripts/sample_medical.py "
        f"--checkpoint {checkpoint} "
        "--num-samples {num_samples} "
        f"--batch-size {batch_size} "
        f"--seed {seed} "
        "--device cuda:0 --overwrite"
    )
    return {
        "ddim100": (
            common.format(num_samples=num_samples)
            + f" --output-dir {output_root / f'{branch}-ddim100'} "
            "--sampler ddim --ddim-steps 100"
        ),
        "ddpm1000": (
            common.format(num_samples=num_samples)
            + f" --output-dir {output_root / f'{branch}-ddpm1000'} "
            "--sampler ddpm"
        ),
    }


def _normalize_grayscale(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("image must be a non-empty grayscale array")
    if np.issubdtype(array.dtype, np.integer):
        normalized = array.astype(np.float64) / float(np.iinfo(array.dtype).max)
    else:
        normalized = array.astype(np.float64)
    if not np.isfinite(normalized).all() or np.min(normalized) < 0 or np.max(normalized) > 1:
        raise ValueError("image values must normalize to [0, 1]")
    return normalized


def extract_bright_components(
    image: np.ndarray,
    *,
    min_area: int = 1,
    max_area: int = 256,
) -> list[dict[str, Any]]:
    """Extract bright connected components and morphology descriptors."""
    import cv2

    normalized = _normalize_grayscale(image)
    median = float(np.median(normalized))
    mad = float(np.median(np.abs(normalized - median)))
    max_value = float(np.max(normalized))
    if max_value <= median + 1e-8:
        return []
    robust_threshold = median + 4.0 * 1.4826 * mad
    percentile_threshold = float(np.percentile(normalized, 99))
    threshold_candidates = [
        value for value in (robust_threshold, percentile_threshold) if value < max_value
    ]
    threshold = max(threshold_candidates) if threshold_candidates else max_value - 1e-8
    mask = (normalized > threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    gradient_x = cv2.Sobel(normalized, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(normalized, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.hypot(gradient_x, gradient_y)
    components: list[dict[str, Any]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        component_mask = labels == label
        contours, _ = cv2.findContours(
            component_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        perimeter = float(sum(cv2.arcLength(contour, True) for contour in contours))
        circularity = min(
            1.0, float(4.0 * np.pi * area / (perimeter * perimeter + 1e-8))
        )
        pad = 3
        y0 = max(0, top - pad)
        y1 = min(normalized.shape[0], top + height + pad)
        x0 = max(0, left - pad)
        x1 = min(normalized.shape[1], left + width + pad)
        local = normalized[y0:y1, x0:x1]
        local_mask = component_mask[y0:y1, x0:x1]
        background = local[~local_mask]
        background_median = float(np.median(background)) if background.size else median
        component_values = normalized[component_mask]
        peak = float(np.max(component_values))
        components.append(
            {
                "area": area,
                "equivalent_diameter": float(np.sqrt(4.0 * area / np.pi)),
                "bbox": [left, top, width, height],
                "aspect_ratio": float(width / max(height, 1)),
                "circularity": circularity,
                "peak_intensity": peak,
                "mean_intensity": float(np.mean(component_values)),
                "local_background_median": background_median,
                "local_contrast": float(peak - background_median),
                "edge_gradient": float(np.mean(gradient[component_mask])),
            }
        )
    return components


def _component_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0, "metrics": {}}
    keys = (
        "area",
        "equivalent_diameter",
        "aspect_ratio",
        "circularity",
        "peak_intensity",
        "mean_intensity",
        "local_contrast",
        "edge_gradient",
    )
    metrics: dict[str, dict[str, float]] = {}
    for key in keys:
        values = np.array([float(row[key]) for row in rows], dtype=np.float64)
        metrics[key] = {
            "mean": float(np.mean(values)),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
    return {"count": len(rows), "metrics": metrics}


def _image_component_rows(
    paths: list[Path], group: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    image_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    for path in paths:
        image = _load_grayscale(path)
        components = extract_bright_components(image)
        image_rows.append(
            {
                "group": group,
                "image_path": str(path),
                "component_count": len(components),
                "max_area": max((row["area"] for row in components), default=0),
                "total_area": int(sum(row["area"] for row in components)),
            }
        )
        image_height, image_width = image.shape
        for index, component in enumerate(components):
            left, top, width, height = component["bbox"]
            touches_border = (
                left <= 0
                or top <= 0
                or left + width >= image_width
                or top + height >= image_height
            )
            component_rows.append(
                {
                    "group": group,
                    "image_path": str(path),
                    "component_index": index,
                    "touches_border": bool(touches_border),
                    **component,
                }
            )
    return image_rows, component_rows


def _write_component_grid(
    rows: list[dict[str, Any]], destination: Path, max_items: int = 16
) -> None:
    selected = rows[:max_items]
    if not selected:
        return
    tiles = []
    for row in selected:
        image = Image.open(row["image_path"]).convert("L")
        left, top, width, height = row["bbox"]
        pad = 8
        crop = image.crop((left - pad, top - pad, left + width + pad, top + height + pad))
        crop = crop.resize((64, 64), Image.Resampling.NEAREST)
        tiles.append(crop)
        image.close()
    side = math.ceil(math.sqrt(len(tiles)))
    grid = Image.new("L", (side * 64, side * 64))
    for index, tile in enumerate(tiles):
        grid.paste(tile, ((index % side) * 64, (index // side) * 64))
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid.save(destination)


def compare_local_morphology(
    *,
    manifest: Path,
    generated_samples: Path,
    output_dir: Path,
    max_real: int = 256,
    max_generated: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare real validation and generated Local bright-spot morphology."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    real_paths = _select_paths(_manifest_paths(Path(manifest), "local", "val"), max_real, seed)
    generated_paths = _select_paths(sorted(Path(generated_samples).glob("*.png")), max_generated, seed + 1)
    if not generated_paths:
        raise ValueError(f"No generated PNG files found in {generated_samples}")

    real_images, real_components = _image_component_rows(real_paths, "real")
    generated_images, generated_components = _image_component_rows(generated_paths, "generated")
    real_summary = _component_summary(real_components)
    generated_summary = _component_summary(generated_components)
    real_area_p95 = float(real_summary["metrics"].get("area", {}).get("p95", 0.0))
    generated_area_p95 = float(generated_summary["metrics"].get("area", {}).get("p95", 0.0))
    largest_real_area = float(real_summary["metrics"].get("area", {}).get("max", 0.0))
    largest_generated_area = float(generated_summary["metrics"].get("area", {}).get("max", 0.0))
    generated_largest = sorted(
        generated_components,
        key=lambda row: (row["area"], row["local_contrast"]),
        reverse=True,
    )
    real_circularity_p05 = float(real_summary["metrics"].get("circularity", {}).get("p50", 0.0))
    real_edge_p05 = float(real_summary["metrics"].get("edge_gradient", {}).get("p50", 0.0))
    suspicious = [row for row in generated_largest if row["area"] > real_area_p95]
    low_circularity = [row for row in generated_components if row["circularity"] < 0.6]
    low_edge = [row for row in generated_components if row["edge_gradient"] < real_edge_p05]
    border_touching = [row for row in generated_components if row["touches_border"]]
    result = {
        "real": {
            "image_count": len(real_paths),
            "component_summary": real_summary,
            "image_component_counts": real_images,
        },
        "generated": {
            "image_count": len(generated_paths),
            "component_summary": generated_summary,
            "image_component_counts": generated_images,
        },
        "generated_vs_real": {
            "largest_area_ratio": float(largest_generated_area / (largest_real_area + 1e-8)),
            "real_area_p95": real_area_p95,
            "generated_area_p95": generated_area_p95,
            "generated_over_real_area_p95": float(generated_area_p95 / (real_area_p95 + 1e-8)),
            "real_circularity_reference": real_circularity_p05,
            "real_edge_gradient_reference": real_edge_p05,
        },
        "flags": {
            "large_blob_count": len(suspicious),
            "low_circularity_count": len(low_circularity),
            "low_edge_count": len(low_edge),
            "border_touching_count": len(border_touching),
            "generated_zero_component_images": int(sum(row["component_count"] == 0 for row in generated_images)),
            "real_zero_component_images": int(sum(row["component_count"] == 0 for row in real_images)),
        },
        "top_generated_components": generated_largest[:16],
    }
    (output_dir / "morphology_metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_component_grid(generated_largest, output_dir / "suspicious_generated_blobs.png")
    real_largest = sorted(real_components, key=lambda row: row["area"], reverse=True)
    _write_component_grid(real_largest, output_dir / "largest_real_blobs.png")
    lines = [
        "# Local Morphology Comparison",
        "",
        f"- Real images: {len(real_paths)}",
        f"- Generated images: {len(generated_paths)}",
        f"- Real components: {real_summary['count']}",
        f"- Generated components: {generated_summary['count']}",
        f"- Real area p95: {real_area_p95:.6g}",
        f"- Generated area p95: {generated_area_p95:.6g}",
        f"- Area p95 ratio: {result['generated_vs_real']['generated_over_real_area_p95']:.6g}",
        f"- Largest area ratio: {result['generated_vs_real']['largest_area_ratio']:.6g}",
        f"- Large generated blob count: {len(suspicious)}",
        f"- Low circularity generated components: {len(low_circularity)}",
        f"- Low edge-gradient generated components: {len(low_edge)}",
        f"- Border-touching generated components: {len(border_touching)}",
        f"- Generated zero-component images: {result['flags']['generated_zero_component_images']}",
        "",
        "## Interpretation",
        "",
        "Use this report to judge lesion morphology only. It does not prove clinical realism or downstream utility.",
    ]
    (output_dir / "morphology_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
