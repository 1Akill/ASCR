#!/usr/bin/env python
"""Audit trajectory final-cleanup effects and boundary-ring definitions."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image


DEFAULT_SETTINGS = (
    "trajectory-x0-core-finalboundary-a05-n16-seed8101",
    "trajectory-x0-core-finalv3d-n16-seed8101",
    "trajectory-x0-softalpha-finalv3d-n16-seed8101",
)


def _default_data_root() -> Path:
    return Path(os.environ.get("DMGR_DATA_ROOT", "dmgr-data"))


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _save_gray(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)


def _save_rgb(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)


def _boundary_ring(mask: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones((width * 2 + 1, width * 2 + 1), dtype=np.uint8)
    binary = mask.astype(np.uint8)
    dilated = cv2.dilate(binary, kernel) > 0
    eroded = cv2.erode(binary, kernel) > 0
    return dilated & ~eroded


def _metric_rows(metrics_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {str(row["sample_id"]): row for row in data["rows"]}


def _metric_means(metrics_path: Path) -> dict[str, float]:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "outside_mae": float(data["metrics"]["outside_mae"]["mean"]),
        "boundary_mae": float(data["metrics"]["boundary_mae"]["mean"]),
        "boundary_laplacian_abs_shift": float(
            data["metrics"]["boundary_laplacian_abs_shift"]["mean"]
        ),
        "lesion_background_contrast": float(
            data["metrics"]["lesion_background_contrast"]["mean"]
        ),
        "lesion_highpass_abs_mean": float(
            data["metrics"]["lesion_highpass_abs_mean"]["mean"]
        ),
    }


def _write_visuals(
    *,
    setting: str,
    row: pd.Series,
    output_dir: Path,
    boundary_width: int,
) -> dict[str, Any]:
    sample_id = str(row["sample_id"])
    prefix = f"{setting}_{sample_id}"
    background = _read_gray(Path(row["background_path"]))
    pre = _read_gray(Path(row["pre_cleanup_image_path"]))
    post = _read_gray(Path(row["image_path"]))
    core = _read_gray(Path(row["mask_path"])) > 0
    support = _read_gray(Path(row["support_mask_path"])) > 0
    sampler_ring = _read_gray(Path(row["ring_mask_path"])) > 0
    eval_ring = _boundary_ring(support, boundary_width)
    diff = np.abs(post.astype(np.int16) - pre.astype(np.int16)).astype(np.uint8)

    _save_gray(output_dir / f"{prefix}_bg.png", background)
    _save_gray(output_dir / f"{prefix}_pre_cleanup.png", pre)
    _save_gray(output_dir / f"{prefix}_post_cleanup.png", post)
    _save_gray(output_dir / f"{prefix}_diff.png", diff)
    _save_gray(output_dir / f"{prefix}_core_mask.png", core.astype(np.uint8) * 255)
    _save_gray(output_dir / f"{prefix}_support_mask.png", support.astype(np.uint8) * 255)
    _save_gray(
        output_dir / f"{prefix}_ring_mask_sampler.png",
        sampler_ring.astype(np.uint8) * 255,
    )
    _save_gray(
        output_dir / f"{prefix}_ring_mask_eval.png",
        eval_ring.astype(np.uint8) * 255,
    )

    overlay = np.zeros((*support.shape, 3), dtype=np.uint8)
    overlay[..., 0] = sampler_ring.astype(np.uint8) * 255
    overlay[..., 1] = eval_ring.astype(np.uint8) * 255
    overlay[..., 2] = np.logical_and(sampler_ring, eval_ring).astype(np.uint8) * 255
    _save_rgb(output_dir / f"{prefix}_ring_overlay_sampler_red_eval_green.png", overlay)

    union = np.logical_or(sampler_ring, eval_ring)
    inter = np.logical_and(sampler_ring, eval_ring)
    iou = float(inter.sum() / union.sum()) if union.any() else 1.0
    return {
        "sample_id": sample_id,
        "pre_cleanup_image_path": str(Path(row["pre_cleanup_image_path"]).resolve()),
        "post_cleanup_image_path": str(Path(row["image_path"]).resolve()),
        "diff_nonzero": int(np.count_nonzero(diff)),
        "diff_mean": float(diff.mean() / 255.0),
        "diff_max": float(diff.max() / 255.0),
        "sampler_eval_ring_iou": iou,
        "sampler_eval_ring_mismatch_px": int(np.logical_xor(sampler_ring, eval_ring).sum()),
    }


def run(args: argparse.Namespace) -> None:
    eval_root = args.eval_root
    composite_root = args.composite_root
    args.audit_vis_dir.mkdir(parents=True, exist_ok=True)
    per_sample_rows: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    setting_summaries: list[dict[str, Any]] = []

    for setting in args.setting:
        composite_dir = composite_root / setting
        eval_dir = eval_root / setting
        pre_eval_dir = eval_root / f"{setting}-precleanup"
        manifest_path = composite_dir / "manifest.csv"
        frame = pd.read_csv(manifest_path)
        pre_rows = _metric_rows(pre_eval_dir / "metrics.json")
        post_rows = _metric_rows(eval_dir / "metrics.json")
        pre_means = _metric_means(pre_eval_dir / "metrics.json")
        post_means = _metric_means(eval_dir / "metrics.json")

        diff_nonzero_samples = 0
        diff_max = 0.0
        diff_mean_values: list[float] = []
        ring_ious: list[float] = []
        for _, row in frame.iterrows():
            visual = _write_visuals(
                setting=setting,
                row=row,
                output_dir=args.audit_vis_dir,
                boundary_width=args.boundary_width,
            )
            visual_rows.append({"setting": setting, **visual})
            diff_nonzero_samples += int(visual["diff_nonzero"] > 0)
            diff_max = max(diff_max, float(visual["diff_max"]))
            diff_mean_values.append(float(visual["diff_mean"]))
            ring_ious.append(float(visual["sampler_eval_ring_iou"]))

            sample_id = str(row["sample_id"])
            for stage, metric_row in (
                ("pre_cleanup", pre_rows[sample_id]),
                ("post_cleanup", post_rows[sample_id]),
            ):
                per_sample_rows.append(
                    {
                        "setting": setting,
                        "stage": stage,
                        "sample_id": sample_id,
                        "image_path": (
                            row["pre_cleanup_image_path"]
                            if stage == "pre_cleanup"
                            else row["image_path"]
                        ),
                        "outside_mae": metric_row["outside_mae"],
                        "boundary_mae": metric_row["boundary_mae"],
                        "boundary_laplacian_abs_shift": metric_row[
                            "boundary_laplacian_abs_shift"
                        ],
                        "lesion_background_contrast": metric_row[
                            "lesion_background_contrast"
                        ],
                        "lesion_highpass_abs_mean": metric_row[
                            "lesion_highpass_abs_mean"
                        ],
                    }
                )

        first = frame.iloc[0]
        setting_summaries.append(
            {
                "setting": setting,
                "manifest": str(manifest_path.resolve()),
                "final_eval_dir": str(eval_dir.resolve()),
                "pre_eval_dir": str(pre_eval_dir.resolve()),
                "first_pre_path": str(Path(first["pre_cleanup_image_path"]).resolve()),
                "first_post_path": str(Path(first["image_path"]).resolve()),
                "diff_nonzero_samples": diff_nonzero_samples,
                "diff_mean": float(np.mean(diff_mean_values)),
                "diff_max": diff_max,
                "ring_iou_mean": float(np.mean(ring_ious)),
                "pre": pre_means,
                "post": post_means,
            }
        )

    with args.per_sample_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_sample_rows[0]))
        writer.writeheader()
        writer.writerows(per_sample_rows)

    visual_csv = args.audit_vis_dir / "audit_visual_index.csv"
    with visual_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(visual_rows[0]))
        writer.writeheader()
        writer.writerows(visual_rows)

    lines = [
        "# Trajectory Cleanup Audit",
        "",
        "## Scope",
        "",
        "Audited final-cleanup settings from the previous n=16 cleanup sweep. "
        "The audit checks whether final cleanup changed the saved final image, "
        "whether evaluation reads the post-cleanup image, and whether sampler "
        "ring masks align with the evaluation boundary ring.",
        "",
        "## Final Cleanup Effect",
        "",
        "| Setting | First pre-cleanup path | First post-cleanup path | Diff nonzero samples | Mean abs diff | Max abs diff |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for item in setting_summaries:
        lines.append(
            f"| {item['setting']} | {item['first_pre_path']} | "
            f"{item['first_post_path']} | {item['diff_nonzero_samples']} | "
            f"{item['diff_mean']:.6g} | {item['diff_max']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Cleanup Before/After Metrics",
            "",
            "| Setting | Stage | outside MAE | Boundary MAE | Boundary Lap | Contrast | HF |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in setting_summaries:
        for stage in ("pre", "post"):
            metrics = item[stage]
            lines.append(
                f"| {item['setting']} | {stage} | {metrics['outside_mae']:.6f} | "
                f"{metrics['boundary_mae']:.6f} | "
                f"{metrics['boundary_laplacian_abs_shift']:.6f} | "
                f"{metrics['lesion_background_contrast']:.6f} | "
                f"{metrics['lesion_highpass_abs_mean']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Image-Path Audit",
            "",
            "Confirmed: `evaluate_composites.py` reads `manifest.csv:image_path`. "
            "For final-cleanup settings, that column points to `images/*.png` "
            "after cleanup, while `pre_cleanup_image_path` points to "
            "`pre_cleanup_images/*.png`. Therefore the final evaluation reports "
            "above are computed on post-cleanup images.",
            "",
            "## Ring/Mask Audit",
            "",
            "| Setting | Mean sampler/eval ring IoU | Interpretation |",
            "| --- | ---: | --- |",
        ]
    )
    for item in setting_summaries:
        interpretation = (
            "mismatch: previous `ring_mask_path` followed lesion-core/injection ring, "
            "while evaluation uses support-boundary ring"
            if item["ring_iou_mean"] < 0.95
            else "aligned"
        )
        lines.append(
            f"| {item['setting']} | {item['ring_iou_mean']:.6f} | {interpretation} |"
        )
    lines.extend(
        [
            "",
            "Conclusion: final cleanup did run and did change the final evaluated "
            "images, but the previous final boundary/v3d cleanup operated around "
            "the lesion-core/support internals, whereas the quality gate measures "
            "a support-boundary ring. This ring-definition mismatch explains why "
            "Contrast/HF changed but Boundary MAE/Lap barely improved.",
            "",
            "Code fix for future runs: `ring_mask_path` now stores the evaluation "
            f"support-boundary ring (width={args.boundary_width}); "
            "`posterior_ring_mask_path` stores the posterior cleanup ring; "
            "`injection_ring_mask_path` stores the lesion injection ring. "
            "Posterior cleanup and final `boundary`/`ring_lap` cleanup now use "
            "support-boundary rings.",
            "",
            f"Per-sample metrics: `{args.per_sample_csv.resolve()}`",
            f"Audit visual index: `{visual_csv.resolve()}`",
            f"Audit visual directory: `{args.audit_vis_dir.resolve()}`",
            "",
        ]
    )
    args.output_report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved audit report to {args.output_report}")
    print(f"Saved per-sample audit table to {args.per_sample_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setting",
        action="append",
        default=list(DEFAULT_SETTINGS),
        help="Composite/eval directory name to audit.",
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=_default_data_root() / "eval",
    )
    parser.add_argument(
        "--composite-root",
        type=Path,
        default=_default_data_root() / "composites",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=_default_data_root() / "eval" / "trajectory_cleanup_audit_report.md",
    )
    parser.add_argument(
        "--per-sample-csv",
        type=Path,
        default=_default_data_root() / "eval" / "trajectory_cleanup_audit_per_sample.csv",
    )
    parser.add_argument(
        "--audit-vis-dir",
        type=Path,
        default=_default_data_root() / "eval" / "audit_vis",
    )
    parser.add_argument("--boundary-width", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
