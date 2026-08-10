"""Export fixed-threshold ASCR false positives for manual stratification."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from dmgr_medical.evaluation.froc import (
    _load_model,
    _predict_candidates,
    _read_gray as _read_froc_gray,
    _seed_from_run_dir,
)
from dmgr_medical.evaluation.fp_stratification import (
    aggregate_consensus,
    appearance_descriptors,
    check_fp_reproduction,
    load_locked_thresholds,
    rank_consensus,
    render_context,
    source_coordinates,
)


VISUAL_CATEGORIES = [
    "overlapping parenchyma",
    "vessel-like linear structure",
    "isolated bright focus",
    "tissue or patch boundary",
    "acquisition artifact",
    "low-contrast texture",
    "other",
    "uncertain",
]


def select_normal_manifest(frame: pd.DataFrame, *, split: str) -> pd.DataFrame:
    """Select lesion-free global rows for one locked data split."""
    required = {"kind", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Normal manifest missing columns: {sorted(missing)}")
    return frame[
        frame["kind"].astype(str).eq("global")
        & frame["split"].astype(str).eq(str(split))
    ].copy()


def validate_normal_manifest(
    frame: pd.DataFrame,
    *,
    expected_images: int,
    expected_split: str = "test",
) -> None:
    """Validate the frozen lesion-free 256x256 test-patch manifest."""
    required = {"kind", "split", "height", "width", "image_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Normal manifest missing columns: {sorted(missing)}")
    if len(frame) != int(expected_images):
        raise ValueError(
            f"Normal manifest has {len(frame)} rows; expected {expected_images}"
        )
    if set(frame["kind"].astype(str)) != {"global"}:
        raise ValueError("Normal manifest must contain only kind=global")
    if set(frame["split"].astype(str)) != {str(expected_split)}:
        raise ValueError(
            f"Normal manifest must contain only split={expected_split}"
        )
    if not ((frame["height"] == 256) & (frame["width"] == 256)).all():
        raise ValueError("Normal manifest must contain only 256x256 patches")


def prepare_output_dir(path: Path, *, overwrite: bool) -> None:
    """Create an empty output directory without silently deleting artifacts."""
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output directory is not empty: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def annotation_template(
    consensus: pd.DataFrame,
    *,
    review_limit: int,
) -> pd.DataFrame:
    """Return the highest-priority candidates with blank manual labels."""
    result = consensus.head(max(0, int(review_limit))).copy()
    result["visual_category"] = ""
    result["review_confidence"] = ""
    result["review_notes"] = ""
    return result


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "patch"


def _write_contact_sheets(
    reviewed: pd.DataFrame,
    *,
    output_dir: Path,
    per_sheet: int = 25,
) -> None:
    sheet_dir = output_dir / "contact_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    if reviewed.empty:
        return
    cell_width, cell_height = 300, 300
    for start in range(0, len(reviewed), per_sheet):
        page = reviewed.iloc[start : start + per_sheet]
        canvas = Image.new("RGB", (5 * cell_width, 5 * cell_height), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, (_, row) in enumerate(page.iterrows()):
            x = (offset % 5) * cell_width
            y = (offset // 5) * cell_height
            with Image.open(str(row["context_path"])) as context:
                tile = context.convert("RGB").resize((256, 256))
            canvas.paste(tile, (x, y))
            label = (
                f"rank={int(row['consensus_rank'])} seeds={int(row['seed_consensus'])} "
                f"density={row.get('breast_density', '')} view={row.get('view', '')}"
            )
            draw.text((x + 2, y + 260), label, fill="black")
        page_number = start // per_sheet + 1
        canvas.save(sheet_dir / f"contact_sheet_{page_number:03d}.png")


def export_false_positives(
    *,
    manifest: pd.DataFrame,
    thresholds: dict[int, float],
    scorer: Callable[[int, Path], tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
    crop_size: int,
    stride: int,
    nms_iou: float,
    component_filter: str,
    review_limit: int,
) -> pd.DataFrame:
    """Export seed-level candidates and cross-seed manual-review artifacts."""
    output_dir = Path(output_dir)
    prepare_output_dir(output_dir, overwrite=False)
    crop_root = output_dir / "crops"
    crop_root.mkdir(parents=True)
    rows: list[dict[str, object]] = []
    metadata_columns = [
        "patch_id",
        "patient_id",
        "case_id",
        "source_image_path",
        "breast_density",
        "laterality",
        "view",
        "tissue_fraction",
    ]
    for seed, threshold in sorted(thresholds.items()):
        seed_dir = crop_root / f"seed{seed}"
        seed_dir.mkdir(parents=True)
        for _, manifest_row in manifest.iterrows():
            image_path = Path(str(manifest_row["image_path"]))
            image = _read_gray(image_path)
            if image.shape != (256, 256):
                raise ValueError(f"Expected 256x256 patch, got {image.shape}: {image_path}")
            boxes, scores = scorer(int(seed), image_path)
            boxes = np.asarray(boxes)
            scores = np.asarray(scores, dtype=np.float64)
            if len(boxes) != len(scores):
                raise ValueError("scorer returned different box and score counts")
            active_indices = np.flatnonzero(scores >= float(threshold))
            for candidate_index in active_indices:
                box = boxes[int(candidate_index)].astype(int)
                left, top, right, bottom = (int(value) for value in box)
                if not (0 <= left < right <= 256 and 0 <= top < bottom <= 256):
                    raise ValueError(f"Candidate outside source patch: {box.tolist()}")
                crop = image[top:bottom, left:right]
                if crop.shape != (crop_size, crop_size):
                    raise ValueError(
                        f"Candidate crop has shape {crop.shape}; expected {(crop_size, crop_size)}"
                    )
                patch_id = manifest_row.get("patch_id", image_path.stem)
                filename = (
                    f"{_safe_name(patch_id)}_x{left}_y{top}_"
                    f"x{right}_y{bottom}.png"
                )
                crop_path = seed_dir / filename
                Image.fromarray(crop).save(crop_path)
                source_left, source_top, source_right, source_bottom = source_coordinates(
                    manifest_row,
                    box,
                )
                record: dict[str, object] = {
                    "seed": int(seed),
                    "threshold": float(threshold),
                    "image_path": str(image_path),
                    "crop_path": str(crop_path.resolve()),
                    "score": float(scores[int(candidate_index)]),
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    "source_left": source_left,
                    "source_top": source_top,
                    "source_right": source_right,
                    "source_bottom": source_bottom,
                    "patch_edge_distance": min(left, top, 256 - right, 256 - bottom),
                    **appearance_descriptors(crop),
                }
                for column in metadata_columns:
                    if column in manifest_row.index:
                        record[column] = manifest_row[column]
                rows.append(record)
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        raise ValueError("No false-positive candidates met the locked thresholds")
    candidates.to_csv(output_dir / "false_positive_candidates.csv", index=False)

    consensus = rank_consensus(aggregate_consensus(candidates))
    context_dir = output_dir / "contexts"
    context_dir.mkdir()
    context_paths: dict[int, str] = {}
    for _, row in consensus.head(max(0, int(review_limit))).iterrows():
        image = _read_gray(Path(str(row["image_path"])))
        box = np.asarray([row["left"], row["top"], row["right"], row["bottom"]])
        context_path = context_dir / f"rank_{int(row['consensus_rank']):04d}.png"
        render_context(image, box).save(context_path)
        context_paths[int(row["consensus_rank"])] = str(context_path.resolve())
    consensus["context_path"] = consensus["consensus_rank"].map(context_paths).fillna("")
    consensus.to_csv(output_dir / "consensus_false_positives.csv", index=False)

    seed_summary = (
        candidates.groupby("seed", sort=True)
        .agg(
            candidate_count=("score", "size"),
            score_mean=("score", "mean"),
            score_std=("score", "std"),
            unique_patch_count=("image_path", "nunique"),
        )
        .reset_index()
    )
    seed_summary.to_csv(output_dir / "false_positive_summary_by_seed.csv", index=False)
    density_view = (
        candidates.groupby(["breast_density", "view"], dropna=False)
        .agg(
            candidate_count=("score", "size"),
            unique_patch_count=("image_path", "nunique"),
            unique_patient_count=("patient_id", "nunique"),
            score_mean=("score", "mean"),
        )
        .reset_index()
    )
    density_view.to_csv(
        output_dir / "false_positive_summary_by_density_view.csv",
        index=False,
    )
    annotations = annotation_template(consensus, review_limit=review_limit)
    annotations.to_csv(output_dir / "annotation_template.csv", index=False)
    _write_contact_sheets(annotations, output_dir=output_dir)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "crop_size": int(crop_size),
                "stride": int(stride),
                "nms_iou": float(nms_iou),
                "component_filter": component_filter,
                "review_limit": int(review_limit),
                "seeds": sorted(int(seed) for seed in thresholds),
                "thresholds": {str(seed): value for seed, value in thresholds.items()},
                "semantic_labels_are_manual": True,
                "allowed_visual_categories": VISUAL_CATEGORIES,
                "fp_unit": "one lesion-free 256x256 evaluated patch",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-manifest", type=Path, required=True)
    parser.add_argument("--threshold-metrics", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--group", default="ascr")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-images", type=int, default=1136)
    parser.add_argument("--normal-split", default="test")
    parser.add_argument("--fp-target", type=float, default=1.0)
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument(
        "--component-filter",
        choices=("off", "light"),
        default="light",
    )
    parser.add_argument("--review-limit", type=int, default=250)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = sorted({int(seed) for seed in args.seed})
    if len(seeds) != len(args.seed):
        raise ValueError("--seed values must be unique")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    manifest = select_normal_manifest(
        pd.read_csv(args.normal_manifest),
        split=args.normal_split,
    )
    validate_normal_manifest(
        manifest,
        expected_images=args.expected_images,
        expected_split=args.normal_split,
    )
    thresholds = load_locked_thresholds(
        pd.read_csv(args.threshold_metrics),
        seeds=seeds,
        fp_target=args.fp_target,
        group=args.group,
    )
    run_by_seed: dict[int, Path] = {}
    for run_dir in args.run_dir:
        seed = _seed_from_run_dir(run_dir)
        if seed in run_by_seed:
            raise ValueError(f"Multiple run directories supplied for seed {seed}")
        run_by_seed[seed] = run_dir
    if set(run_by_seed) != set(seeds):
        raise ValueError(
            f"Run-directory seeds {sorted(run_by_seed)} do not match requested seeds {seeds}"
        )
    for seed, run_dir in run_by_seed.items():
        model_path = run_dir / args.group / "model.pt"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Missing {args.group} checkpoint for seed {seed}: {model_path}"
            )

    prepare_output_dir(args.output_dir, overwrite=args.overwrite)
    component_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
    model_cache: dict[int, torch.nn.Module] = {}

    def scorer(seed: int, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        if seed not in model_cache:
            model_cache[seed] = _load_model(
                run_by_seed[seed] / args.group / "model.pt",
                device,
            )
            print(
                f"Loaded {args.group} seed={seed} threshold={thresholds[seed]:.8f}"
            )
        image = _read_froc_gray(image_path)
        return _predict_candidates(
            model_cache[seed],
            image,
            image_key=str(image_path),
            crop_size=args.crop_size,
            stride=args.stride,
            batch_size=args.batch_size,
            nms_iou=args.nms_iou,
            component_filter=args.component_filter,
            component_cache=component_cache,
            device=device,
        )

    candidates = export_false_positives(
        manifest=manifest,
        thresholds=thresholds,
        scorer=scorer,
        output_dir=args.output_dir,
        crop_size=args.crop_size,
        stride=args.stride,
        nms_iou=args.nms_iou,
        component_filter=args.component_filter,
        review_limit=args.review_limit,
    )
    seed_stats = pd.read_csv(args.output_dir / "false_positive_summary_by_seed.csv")
    if args.reference_results is not None:
        reference = pd.read_csv(args.reference_results)
        final_summary = check_fp_reproduction(
            candidates,
            reference,
            normal_images=args.expected_images,
            tolerance=1e-6,
        ).merge(
            seed_stats.drop(columns=["candidate_count"]),
            on="seed",
            how="left",
        )
    else:
        final_summary = seed_stats.copy()
        final_summary["fp_per_image"] = (
            final_summary["candidate_count"] / int(args.expected_images)
        )
    final_summary.to_csv(
        args.output_dir / "false_positive_summary_by_seed.csv",
        index=False,
    )
    config_path = args.output_dir / "config.json"
    config = json.loads(config_path.read_text())
    config.update(
        {
            "normal_manifest": str(args.normal_manifest),
            "group": args.group,
            "threshold_metrics": str(args.threshold_metrics),
            "reference_results": (
                str(args.reference_results) if args.reference_results is not None else None
            ),
            "run_dirs": [str(path) for path in args.run_dir],
            "expected_images": int(args.expected_images),
            "normal_split": args.normal_split,
            "fp_target": float(args.fp_target),
            "batch_size": int(args.batch_size),
            "device_requested": args.device,
            "device_resolved": str(device),
        }
    )
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    heading = "FP/image reproduction" if args.reference_results is not None else "Mining summary"
    print(f"\n{heading}:")
    print(final_summary.to_string(index=False))
    print(f"\nSaved artifacts: {args.output_dir}")
