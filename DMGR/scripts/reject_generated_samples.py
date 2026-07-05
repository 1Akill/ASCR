#!/usr/bin/env python
"""Filter generated samples with nearest-neighbor and duplicate rejection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401
from dmgr_medical.diagnostics import extract_bright_components
from dmgr_medical.quality import screen_nearest_neighbors


_MANIFEST_COLUMNS = {"kind", "split", "image_path"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a grayscale image: {path}")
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


def _samples_dir(candidate_dir: Path) -> Path:
    nested = candidate_dir / "samples"
    if nested.is_dir():
        return nested
    return candidate_dir


def _load_metadata(candidate_dir: Path, samples_dir: Path) -> dict[str, Any]:
    for root in (candidate_dir, samples_dir.parent):
        metadata_path = root / "metadata.json"
        if metadata_path.is_file():
            value = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError(f"metadata.json must be an object: {metadata_path}")
            return value
    return {}


def _write_grid(paths: list[Path], destination: Path) -> None:
    if not paths:
        raise ValueError("Cannot write a grid with no samples")
    with Image.open(paths[0]) as first:
        width, height = first.size
    side = math.ceil(math.sqrt(len(paths)))
    grid = Image.new("L", (side * width, side * height))
    for index, path in enumerate(paths):
        with Image.open(path).convert("L") as image:
            if image.size != (width, height):
                raise ValueError(f"Sample size mismatch: {path}")
            grid.paste(image, ((index % side) * width, (index // side) * height))
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid.save(destination)


def _morphology_metrics(image: np.ndarray) -> dict[str, float]:
    components = extract_bright_components(image)
    height, width = image.shape
    border_count = 0
    offsets: list[float] = []
    areas: list[float] = []
    for component in components:
        left, top, component_width, component_height = component["bbox"]
        if (
            left <= 0
            or top <= 0
            or left + component_width >= width
            or top + component_height >= height
        ):
            border_count += 1
        center_y = top + (component_height - 1) / 2.0
        center_x = left + (component_width - 1) / 2.0
        offsets.append(
            float(
                np.hypot(
                    center_y - (height - 1) / 2.0,
                    center_x - (width - 1) / 2.0,
                )
            )
        )
        areas.append(float(component["area"]))
    return {
        "component_count": float(len(components)),
        "border_count": float(border_count),
        "nearest_offset": float(min(offsets)) if offsets else float("inf"),
        "max_area": float(max(areas)) if areas else 0.0,
    }


def _morphology_limits(
    validation_images: list[np.ndarray],
    *,
    component_count_percentile: float,
    border_count_percentile: float,
    nearest_offset_percentile: float,
    max_area_percentile: float,
) -> dict[str, float]:
    rows = [_morphology_metrics(image) for image in validation_images]
    return {
        "component_count": float(
            np.percentile(
                [row["component_count"] for row in rows],
                component_count_percentile,
            )
        ),
        "border_count": float(
            np.percentile(
                [row["border_count"] for row in rows],
                border_count_percentile,
            )
        ),
        "nearest_offset": float(
            np.percentile(
                [row["nearest_offset"] for row in rows],
                nearest_offset_percentile,
            )
        ),
        "max_area": float(
            np.percentile(
                [row["max_area"] for row in rows],
                max_area_percentile,
            )
        ),
    }


def reject_samples(
    *,
    manifest: Path,
    candidate_dir: Path,
    output_dir: Path,
    kind: str,
    target_count: int,
    train_split: str,
    validation_split: str,
    morphology_aware: bool,
    morphology_component_count_percentile: float,
    morphology_border_count_percentile: float,
    morphology_nearest_offset_percentile: float,
    morphology_max_area_percentile: float,
    overwrite: bool,
) -> dict[str, Any]:
    if kind not in {"global", "local"}:
        raise ValueError("kind must be 'global' or 'local'")
    if isinstance(target_count, bool) or not isinstance(target_count, int):
        raise ValueError("target_count must be a positive int")
    if target_count <= 0:
        raise ValueError("target_count must be a positive int")

    manifest = Path(manifest)
    candidate_dir = Path(candidate_dir)
    output_dir = Path(output_dir)
    samples_dir = _samples_dir(candidate_dir)
    candidate_paths = sorted(samples_dir.glob("*.png"))
    if len(candidate_paths) < target_count:
        raise ValueError(
            f"Need at least {target_count} candidates, found {len(candidate_paths)}"
        )

    output_samples = output_dir / "samples"
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_samples.mkdir(parents=True)

    training_paths = _manifest_paths(manifest, kind, train_split)
    validation_paths = _manifest_paths(manifest, kind, validation_split)
    generated_images = [_load_image(path) for path in candidate_paths]
    training_images = [_load_image(path) for path in training_paths]
    validation_images = [_load_image(path) for path in validation_paths]
    generated_names = [str(path) for path in candidate_paths]
    training_names = [str(path) for path in training_paths]

    screening = screen_nearest_neighbors(
        generated_images,
        validation_images,
        training_images,
        generated_names,
        training_names,
    )

    rejected: set[str] = set()
    reasons: dict[str, list[str]] = {}
    for match in screening["matches"]:
        if match["suspicious"]:
            name = str(match["generated_name"])
            rejected.add(name)
            reasons.setdefault(name, []).append("training_nearest_neighbor_suspicious")
    for pair in screening["duplicate_pairs"]:
        first = str(pair["first_name"])
        second = str(pair["second_name"])
        if first not in rejected and second not in rejected:
            rejected.add(second)
            reasons.setdefault(second, []).append("generated_duplicate_pair")

    morphology_limit_values: dict[str, float] | None = None
    if morphology_aware:
        morphology_limit_values = _morphology_limits(
            validation_images,
            component_count_percentile=morphology_component_count_percentile,
            border_count_percentile=morphology_border_count_percentile,
            nearest_offset_percentile=morphology_nearest_offset_percentile,
            max_area_percentile=morphology_max_area_percentile,
        )
        for path, image in zip(candidate_paths, generated_images, strict=True):
            name = str(path)
            if name in rejected:
                continue
            row = _morphology_metrics(image)
            for metric_name, limit_value in morphology_limit_values.items():
                if row[metric_name] > limit_value:
                    rejected.add(name)
                    reasons.setdefault(name, []).append(
                        f"morphology_{metric_name}_above_reference"
                    )

    accepted = [path for path in candidate_paths if str(path) not in rejected]
    if len(accepted) < target_count:
        raise RuntimeError(
            f"Only {len(accepted)} accepted samples after rejection; "
            f"need {target_count}"
        )
    selected = accepted[:target_count]

    sample_sha256: dict[str, str] = {}
    for index, source in enumerate(selected):
        filename = f"sample_{index:05d}.png"
        destination = output_samples / filename
        shutil.copy2(source, destination)
        sample_sha256[filename] = _sha256(destination)
    grid_path = output_dir / "grid.png"
    _write_grid(selected, grid_path)

    source_metadata = _load_metadata(candidate_dir, samples_dir)
    metadata = dict(source_metadata)
    metadata.update(
        {
            "num_samples": target_count,
            "sample_sha256": sample_sha256,
            "grid_sha256": _sha256(grid_path),
            "candidate_num_samples": len(candidate_paths),
            "candidate_source_dir": str(candidate_dir),
            "rejection": {
                "method": (
                    "screen_nearest_neighbors_suspicious_plus_"
                    "generated_duplicate_pairs"
                ),
                "kind": kind,
                "train_split": train_split,
                "validation_split": validation_split,
                "target_count": target_count,
                "candidate_count": len(candidate_paths),
                "rejected_count": len(rejected),
                "accepted_count": len(accepted),
                "selected_count": len(selected),
                "baseline_percentile_01": screening["baseline_percentile_01"],
                "morphology_aware": morphology_aware,
                "morphology_reference_percentiles": {
                    "component_count": morphology_component_count_percentile,
                    "border_count": morphology_border_count_percentile,
                    "nearest_offset": morphology_nearest_offset_percentile,
                    "max_area": morphology_max_area_percentile,
                },
                "morphology_reference_limits": morphology_limit_values,
                "rejected_by_reason": {
                    "training_nearest_neighbor_suspicious": sum(
                        "training_nearest_neighbor_suspicious" in item
                        for item in reasons.values()
                    ),
                    "generated_duplicate_pair": sum(
                        "generated_duplicate_pair" in item
                        for item in reasons.values()
                    ),
                    "morphology_component_count_above_reference": sum(
                        "morphology_component_count_above_reference" in item
                        for item in reasons.values()
                    ),
                    "morphology_border_count_above_reference": sum(
                        "morphology_border_count_above_reference" in item
                        for item in reasons.values()
                    ),
                    "morphology_nearest_offset_above_reference": sum(
                        "morphology_nearest_offset_above_reference" in item
                        for item in reasons.values()
                    ),
                    "morphology_max_area_above_reference": sum(
                        "morphology_max_area_above_reference" in item
                        for item in reasons.values()
                    ),
                },
                "selected_original_names": [path.name for path in selected],
            },
        }
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rejected_rows = [
        {"name": Path(name).name, "reasons": reasons.get(name, [])}
        for name in sorted(rejected)
    ]
    (output_dir / "rejected_samples.json").write_text(
        json.dumps({"rejected": rejected_rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = {
        "candidate_count": len(candidate_paths),
        "target_count": target_count,
        "rejected_count": len(rejected),
        "accepted_count": len(accepted),
        "selected_count": len(selected),
        "output_dir": str(output_dir),
        "rejected_by_reason": metadata["rejection"]["rejected_by_reason"],
    }
    (output_dir / "rejection_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kind", choices=("global", "local"), default="local")
    parser.add_argument("--target-count", type=int, default=256)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--validation-split", default="val")
    parser.add_argument(
        "--morphology-aware",
        action="store_true",
        help="Also reject samples outside validation-image morphology limits.",
    )
    parser.add_argument("--morphology-component-count-percentile", type=float, default=95.0)
    parser.add_argument("--morphology-border-count-percentile", type=float, default=95.0)
    parser.add_argument("--morphology-nearest-offset-percentile", type=float, default=95.0)
    parser.add_argument("--morphology-max-area-percentile", type=float, default=99.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = reject_samples(
        manifest=args.manifest,
        candidate_dir=args.candidate_dir,
        output_dir=args.output_dir,
        kind=args.kind,
        target_count=args.target_count,
        train_split=args.train_split,
        validation_split=args.validation_split,
        morphology_aware=args.morphology_aware,
        morphology_component_count_percentile=args.morphology_component_count_percentile,
        morphology_border_count_percentile=args.morphology_border_count_percentile,
        morphology_nearest_offset_percentile=args.morphology_nearest_offset_percentile,
        morphology_max_area_percentile=args.morphology_max_area_percentile,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
