#!/usr/bin/env python
"""ASCR trajectory-level Global/Local synthesis."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dmgr_medical.sampling import build_ema_model, load_ema_package
from dmgr_medical.ascr import (
    _anatomical_complexity_map,
    _boundary_ring,
    _rectified_ddpm_batch,
    _local_repaint_batch,
    _soft_ring,
)
from dmgr_medical.composition import (
    bbox,
    file_sha256,
    generated_source_records,
    lesion_mask,
    match_local_intensity,
    read_gray,
    save_gray,
    soft_alpha,
    valid_insert_locations,
)
from dmgr_medical.stratification import (
    CLINICAL_METADATA_COLUMNS,
    clinical_metadata_from_row,
)


EVAL_BOUNDARY_WIDTH = 5


def _ascr_config_hash(config: dict[str, Any]) -> str:
    """Return a stable fingerprint for the generation configuration."""
    payload = json.dumps(config, default=str, sort_keys=True, separators=(",", ":"))
    return __import__("hashlib").sha256(payload.encode("utf-8")).hexdigest()


def _pair_id(background_path: Path, sample_id: str) -> str:
    """Identify one composite/background intervention pair deterministically."""
    payload = f"{background_path.resolve()}:{sample_id}".encode("utf-8")
    return __import__("hashlib").sha256(payload).hexdigest()


def _trajectory_clinical_metadata(
    *,
    background_metadata: dict[str, str],
    local_metadata: dict[str, str],
) -> dict[str, str]:
    metadata = {name: local_metadata.get(name, "") for name in CLINICAL_METADATA_COLUMNS}
    for name in ("breast_density", "laterality", "view"):
        metadata[name] = background_metadata.get(name, "") or local_metadata.get(name, "")
    return metadata


def _to_tensor(images: list[np.ndarray], device: torch.device) -> torch.Tensor:
    arrays = np.stack(images).astype(np.float32)
    tensor = torch.from_numpy(arrays[:, None] / 127.5 - 1.0)
    return tensor.to(device)


def _to_uint8(tensor: torch.Tensor) -> np.ndarray:
    pixels = ((tensor.detach().cpu() + 1.0) * 127.5).round().clamp(0, 255)
    return pixels.to(torch.uint8).numpy()


def _mask_tensor(masks: list[np.ndarray], device: torch.device) -> torch.Tensor:
    arrays = np.stack(masks).astype(np.float32)
    return torch.from_numpy(arrays[:, None]).to(device)


def _write_grid(paths: list[Path], destination: Path) -> None:
    if not paths:
        return
    with Image.open(paths[0]) as first:
        width, height = first.size
    side = math.ceil(math.sqrt(len(paths)))
    grid = Image.new("L", (side * width, side * height))
    for index, path in enumerate(paths):
        with Image.open(path).convert("L") as image:
            grid.paste(image, ((index % side) * width, (index // side) * height))
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid.save(destination)


def _prepare_records(
    *,
    background_records: list[dict[str, Any]],
    local_records: list[dict[str, Any]],
    count: int,
    seed: int,
    tissue_threshold: int,
    min_tissue_fraction: float,
    max_location_attempts: int,
    alpha_dilate: int,
    alpha_blur_sigma: float,
    ring_width: int,
    anatomy_complexity_window: int,
    anatomy_complexity_tissue_mask: bool,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for index in range(count):
        background_record = background_records[index % len(background_records)]
        local_record = local_records[int(rng.integers(0, len(local_records)))]
        background_path = Path(background_record["path"])
        local_path = Path(local_record["path"])
        background = read_gray(background_path)
        tissue_mask = background > tissue_threshold if anatomy_complexity_tissue_mask else None
        anatomy_rho_full = _anatomical_complexity_map(
            background,
            tissue_mask=tissue_mask,
            window_size=anatomy_complexity_window,
        )
        local = read_gray(local_path)
        lesion = lesion_mask(local)
        alpha = soft_alpha(lesion, dilate=alpha_dilate, blur_sigma=alpha_blur_sigma)
        support = alpha > 0.01
        injection_ring = _soft_ring(lesion, support, ring_width)
        eval_ring = _boundary_ring(support, EVAL_BOUNDARY_WIDTH)
        top, left = valid_insert_locations(
            background,
            local.shape[0],
            rng,
            tissue_threshold=tissue_threshold,
            min_tissue_fraction=min_tissue_fraction,
            attempts=max_location_attempts,
        )
        region = background[top : top + local.shape[0], left : left + local.shape[1]]
        anatomy_rho = anatomy_rho_full[top : top + local.shape[0], left : left + local.shape[1]]
        adjusted_local = match_local_intensity(local, region, lesion)
        records.append(
            {
                "index": index,
                "background_path": background_path,
                "local_path": local_path,
                "background": background,
                "region": region,
                "adjusted_local": adjusted_local.astype(np.uint8),
                "lesion": lesion,
                "alpha": alpha.astype(np.float32),
                "core": lesion.astype(np.float32),
                "ring": injection_ring.astype(np.float32),
                "eval_ring": eval_ring.astype(np.float32),
                "anatomy_rho": anatomy_rho.astype(np.float32),
                "support": support,
                "top": int(top),
                "left": int(left),
                "background_metadata": background_record.get("metadata", {}),
                "local_metadata": local_record.get("metadata", {}),
            }
        )
    return records


def _manifest_path(value: object, manifest: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def _prepare_locked_records(
    *,
    pair_manifest: Path,
    count: int,
    anatomy_complexity_window: int,
    anatomy_complexity_tissue_mask: bool,
) -> list[dict[str, Any]]:
    frame = pd.read_csv(pair_manifest)
    required = {
        "sample_id",
        "background_path",
        "local_path",
        "mask_path",
        "support_mask_path",
        "top",
        "left",
        "patch_size",
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"pair manifest missing columns: {sorted(missing)}")
    if len(frame) < count:
        raise ValueError(
            f"pair manifest has {len(frame)} rows but count={count} was requested"
        )
    records: list[dict[str, Any]] = []
    for index, row in frame.head(count).iterrows():
        background_path = _manifest_path(row["background_path"], pair_manifest)
        local_path = _manifest_path(row["local_path"], pair_manifest)
        background = read_gray(background_path)
        local = read_gray(local_path)
        top, left, size = int(row["top"]), int(row["left"]), int(row["patch_size"])
        if local.shape != (size, size):
            raise ValueError(f"locked Local patch size mismatch: {local_path}")
        region = background[top : top + size, left : left + size]
        if region.shape != (size, size):
            raise ValueError(f"locked insertion is out of bounds: {row['sample_id']}")

        mask_canvas = read_gray(_manifest_path(row["mask_path"], pair_manifest))
        support_canvas = read_gray(
            _manifest_path(row["support_mask_path"], pair_manifest)
        )
        lesion = mask_canvas[top : top + size, left : left + size] > 0
        support = support_canvas[top : top + size, left : left + size] > 0
        if not lesion.any() or not support.any():
            raise ValueError(f"locked pair has an empty mask: {row['sample_id']}")
        if not np.all(lesion <= support):
            raise ValueError(f"lesion mask exceeds support: {row['sample_id']}")

        if "alpha_mask_path" in frame.columns and pd.notna(row.get("alpha_mask_path")):
            alpha_canvas = read_gray(
                _manifest_path(row["alpha_mask_path"], pair_manifest)
            )
            alpha = (
                alpha_canvas[top : top + size, left : left + size].astype(np.float32)
                / 255.0
            )
        else:
            alpha = support.astype(np.float32)
        if (
            "injection_ring_mask_path" in frame.columns
            and pd.notna(row.get("injection_ring_mask_path"))
        ):
            ring_canvas = read_gray(
                _manifest_path(row["injection_ring_mask_path"], pair_manifest)
            )
            injection_ring = (
                ring_canvas[top : top + size, left : left + size].astype(np.float32)
                / 255.0
            )
        else:
            injection_ring = np.zeros((size, size), dtype=np.float32)
        eval_ring = _boundary_ring(support, EVAL_BOUNDARY_WIDTH).astype(np.float32)

        tissue_mask = background > 5 if anatomy_complexity_tissue_mask else None
        anatomy_rho_full = _anatomical_complexity_map(
            background,
            tissue_mask=tissue_mask,
            window_size=anatomy_complexity_window,
        )
        anatomy_rho = anatomy_rho_full[top : top + size, left : left + size]
        adjusted_local = match_local_intensity(local, region, lesion)
        metadata = clinical_metadata_from_row(row)
        records.append(
            {
                "index": int(index),
                "sample_id": str(row["sample_id"]),
                "background_path": background_path,
                "local_path": local_path,
                "background": background,
                "region": region,
                "adjusted_local": adjusted_local.astype(np.uint8),
                "lesion": lesion,
                "alpha": alpha.astype(np.float32),
                "core": lesion.astype(np.float32),
                "ring": injection_ring.astype(np.float32),
                "eval_ring": eval_ring,
                "anatomy_rho": anatomy_rho.astype(np.float32),
                "support": support,
                "top": top,
                "left": left,
                "background_metadata": metadata,
                "local_metadata": metadata,
            }
        )
    return records


def run(args: argparse.Namespace) -> dict[str, Any]:
    supported_modes = {
        "ascr_score_rect",
        "global_local_no_grad",
        "global_only_repaint",
        "single_local_repaint",
        "local_posthoc",
    }
    if args.injection_mode not in supported_modes:
        raise ValueError(f"injection_mode must be one of {sorted(supported_modes)}")
    if args.anatomy_gate_gamma < 0:
        raise ValueError("anatomy_gate_gamma must be non-negative")
    if args.anatomy_complexity_window < 1:
        raise ValueError("anatomy_complexity_window must be >= 1")
    if args.count <= 0:
        raise ValueError("count must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    trust_quantile = float(getattr(args, "ascr_trust_region_scale_quantile", 0.75))
    if not 0.0 <= trust_quantile <= 1.0:
        raise ValueError("ascr_trust_region_scale_quantile must be in [0, 1]")
    trust_scale_mode = str(
        getattr(args, "ascr_trust_region_scale_mode", "quantile")
    )
    if trust_scale_mode not in {"quantile", "mean_floor"}:
        raise ValueError(
            "ascr_trust_region_scale_mode must be quantile or mean_floor"
        )
    for name, default in (
        ("ascr_confidence_start_frac", 0.80),
        ("ascr_confidence_full_frac", 0.98),
        ("ascr_confidence_floor", 0.25),
        ("ascr_agreement_floor", 0.25),
    ):
        value = float(getattr(args, name, default))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if (
        str(getattr(args, "ascr_confidence_schedule", "constant")) == "late_cosine"
        and float(getattr(args, "ascr_confidence_full_frac", 0.98))
        <= float(getattr(args, "ascr_confidence_start_frac", 0.80))
    ):
        raise ValueError(
            "ascr_confidence_full_frac must exceed ascr_confidence_start_frac"
        )
    for name, default in (
        ("ascr_trust_region_scale_floor", 0.05),
        ("ascr_trust_region_mean_cap", 0.20),
        ("ascr_trust_region_max_cap", 0.35),
        ("ascr_missing_component_weight", 0.0),
    ):
        if float(getattr(args, name, default)) < 0:
            raise ValueError(f"{name} must be non-negative")
    missing_component_floor = float(
        getattr(args, "ascr_missing_component_floor", 0.6)
    )
    if not 0.0 <= missing_component_floor <= 1.0:
        raise ValueError("ascr_missing_component_floor must be in [0, 1]")
    output_dir = Path(args.output_dir)
    ascr_config_hash = _ascr_config_hash(vars(args))
    if output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    if output_dir.exists():
        for path in sorted(output_dir.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
    images_dir = output_dir / "images"
    masks_dir = output_dir / "masks"
    support_dir = output_dir / "support_masks"
    alpha_dir = output_dir / "alpha_masks"
    ring_dir = output_dir / "ring_masks"
    injection_ring_dir = output_dir / "injection_ring_masks"
    anatomy_rho_dir = output_dir / "anatomy_rho_maps"
    directories = [
        images_dir,
        masks_dir,
        support_dir,
        alpha_dir,
        ring_dir,
        injection_ring_dir,
        anatomy_rho_dir,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    global_model = global_diffusion = None
    local_model = local_diffusion = None
    if args.injection_mode in {
        "ascr_score_rect",
        "global_local_no_grad",
        "global_only_repaint",
    }:
        global_model, global_diffusion = build_ema_model(
            load_ema_package(args.global_checkpoint), device, None
        )
    if args.injection_mode in {
        "ascr_score_rect",
        "global_local_no_grad",
        "single_local_repaint",
    }:
        local_model, local_diffusion = build_ema_model(
            load_ema_package(args.local_checkpoint), device, None
        )

    pair_manifest = getattr(args, "pair_manifest", None)
    if pair_manifest is not None:
        records = _prepare_locked_records(
            pair_manifest=Path(pair_manifest),
            count=args.count,
            anatomy_complexity_window=args.anatomy_complexity_window,
            anatomy_complexity_tissue_mask=bool(args.anatomy_complexity_tissue_mask),
        )
    else:
        background_records = generated_source_records(
            directory=args.background_dir,
            manifest=args.background_manifest,
            kind=args.background_kind,
            split=args.background_split,
        )
        local_records = generated_source_records(
            directory=args.local_dir,
            manifest=args.local_manifest,
            kind=args.local_kind,
            split=args.local_split,
        )
        records = _prepare_records(
            background_records=background_records,
            local_records=local_records,
            count=args.count,
            seed=args.seed,
            tissue_threshold=args.tissue_threshold,
            min_tissue_fraction=args.min_tissue_fraction,
            max_location_attempts=args.max_location_attempts,
            alpha_dilate=args.alpha_dilate,
            alpha_blur_sigma=args.alpha_blur_sigma,
            ring_width=args.ring_width,
            anatomy_complexity_window=args.anatomy_complexity_window,
            anatomy_complexity_tissue_mask=bool(args.anatomy_complexity_tissue_mask),
        )

    manifest_rows: list[dict[str, Any]] = []
    image_paths: list[Path] = []
    rectification_trace_rows: list[dict[str, Any]] = []
    for batch_start in range(0, len(records), args.batch_size):
        batch_records = records[batch_start : batch_start + args.batch_size]
        backgrounds = _to_tensor([row["background"] for row in batch_records], device)
        locals_x0 = _to_tensor([row["adjusted_local"] for row in batch_records], device)
        core_crops = _mask_tensor([row["core"] for row in batch_records], device)
        ring_crops = _mask_tensor([row["ring"] for row in batch_records], device)
        anatomy_rho_crops = _mask_tensor([row["anatomy_rho"] for row in batch_records], device)
        support_canvases_np = []
        for row in batch_records:
            canvas = np.zeros(row["background"].shape, dtype=np.float32)
            size = row["adjusted_local"].shape[0]
            top, left = row["top"], row["left"]
            canvas[top : top + size, left : left + size] = row["support"].astype(np.float32)
            support_canvases_np.append(canvas)
        support_canvases = _mask_tensor(support_canvases_np, device)
        top_left = [(row["top"], row["left"]) for row in batch_records]
        if args.injection_mode in {
            "ascr_score_rect",
            "global_local_no_grad",
            "global_only_repaint",
        }:
            coupling_mode = {
                "ascr_score_rect": "gradient_rectification",
                "global_local_no_grad": "local_x0_blend",
                "global_only_repaint": "global_only",
            }[args.injection_mode]
            batch_trace_rows: list[dict[str, Any]] = []
            trace_timesteps = {
                int(value) for value in getattr(args, "diagnostic_timesteps", [])
            }
            samples = _rectified_ddpm_batch(
                global_model=global_model,
                local_model=local_model,
                global_diffusion=global_diffusion,
                local_diffusion=local_diffusion,
                backgrounds=backgrounds,
                locals_x0=locals_x0,
                core_crops=core_crops,
                ring_crops=ring_crops,
                anatomy_rho_crops=anatomy_rho_crops,
                support_canvases=support_canvases,
                top_left=top_left,
                seed=args.seed + batch_start,
            anatomy_gate_gamma=args.anatomy_gate_gamma,
            ring_alpha=args.ring_alpha,
            lambda_min=args.lambda_min,
            lambda_max=args.lambda_max,
            lambda_power=args.lambda_power,
            lambda_schedule=args.lambda_schedule,
            lambda_switch_frac=args.lambda_switch_frac,
            ascr_step_size=args.ascr_step_size,
            ascr_hf_weight=args.ascr_hf_weight,
            ascr_sparse_boost=args.ascr_sparse_boost,
            ascr_dc_weight=args.ascr_dc_weight,
            ascr_x0_target_weight=float(getattr(args, "ascr_x0_target_weight", 0.0)),
            ascr_topk_fraction=float(getattr(args, "ascr_topk_fraction", 0.05)),
            ascr_topk_min_pixels=int(getattr(args, "ascr_topk_min_pixels", 8)),
            ascr_topk_max_pixels=int(getattr(args, "ascr_topk_max_pixels", 64)),
            ascr_topk_temperature=float(getattr(args, "ascr_topk_temperature", 0.05)),
            ascr_componentwise_topk=bool(
                getattr(args, "ascr_componentwise_topk", False)
            ),
            ascr_component_coverage_weight=float(
                getattr(args, "ascr_component_coverage_weight", 0.0)
            ),
            ascr_missing_component_weight=float(
                getattr(args, "ascr_missing_component_weight", 0.0)
            ),
            ascr_missing_component_floor=float(
                getattr(args, "ascr_missing_component_floor", 0.6)
            ),
            ascr_adaptive_topk=bool(getattr(args, "ascr_adaptive_topk", False)),
            ascr_topk_small_area_threshold=float(
                getattr(args, "ascr_topk_small_area_threshold", 100.0)
            ),
            ascr_topk_large_area_threshold=float(
                getattr(args, "ascr_topk_large_area_threshold", 400.0)
            ),
            ascr_topk_small_fraction=float(
                getattr(args, "ascr_topk_small_fraction", 0.10)
            ),
            ascr_topk_medium_fraction=float(
                getattr(args, "ascr_topk_medium_fraction", 0.05)
            ),
            ascr_topk_large_fraction=float(
                getattr(args, "ascr_topk_large_fraction", 0.03)
            ),
            ascr_count_weight=float(getattr(args, "ascr_count_weight", 0.25)),
            ascr_trust_region_enabled=bool(
                getattr(args, "ascr_trust_region_enabled", False)
            ),
            ascr_trust_region_scale_mode=str(
                getattr(args, "ascr_trust_region_scale_mode", "quantile")
            ),
            ascr_trust_region_scale_quantile=float(
                getattr(args, "ascr_trust_region_scale_quantile", 0.75)
            ),
            ascr_trust_region_scale_floor=float(
                getattr(args, "ascr_trust_region_scale_floor", 0.05)
            ),
            ascr_trust_region_mean_cap=float(
                getattr(args, "ascr_trust_region_mean_cap", 0.20)
            ),
            ascr_trust_region_max_cap=float(
                getattr(args, "ascr_trust_region_max_cap", 0.35)
            ),
            ascr_confidence_schedule=str(
                getattr(args, "ascr_confidence_schedule", "constant")
            ),
            ascr_confidence_start_frac=float(
                getattr(args, "ascr_confidence_start_frac", 0.80)
            ),
            ascr_confidence_full_frac=float(
                getattr(args, "ascr_confidence_full_frac", 0.98)
            ),
            ascr_confidence_floor=float(
                getattr(args, "ascr_confidence_floor", 0.25)
            ),
            ascr_agreement_threshold=float(
                getattr(args, "ascr_agreement_threshold", 0.0)
            ),
            ascr_agreement_floor=float(
                getattr(args, "ascr_agreement_floor", 0.25)
            ),
            ascr_calibrated_x0_weight=float(
                getattr(args, "ascr_calibrated_x0_weight", 0.0)
            ),
            ascr_contrast_weight=float(getattr(args, "ascr_contrast_weight", 0.0)),
            ascr_contrast_target=getattr(args, "ascr_contrast_target", None),
            ascr_contrast_conditioning_weight=float(
                getattr(args, "ascr_contrast_conditioning_weight", 0.0)
            ),
            ascr_contrast_conditioning_min=getattr(
                args, "ascr_contrast_conditioning_min", None
            ),
            ascr_contrast_conditioning_max=getattr(
                args, "ascr_contrast_conditioning_max", None
            ),
            ascr_boundary_preserve_weight=float(
                getattr(args, "ascr_boundary_preserve_weight", 0.0)
            ),
            ascr_core_erode=int(getattr(args, "ascr_core_erode", 0)),
            ascr_boundary_guard_width=int(getattr(args, "ascr_boundary_guard_width", 0)),
            ascr_boundary_blend=float(getattr(args, "ascr_boundary_blend", 0.0)),
            ascr_boundary_blend_distance_width=int(
                getattr(args, "ascr_boundary_blend_distance_width", 0)
            ),
            ascr_boundary_blend_distance_power=float(
                getattr(args, "ascr_boundary_blend_distance_power", 1.0)
            ),
            ascr_soft_update_width=int(getattr(args, "ascr_soft_update_width", 0)),
            ascr_soft_update_floor=float(getattr(args, "ascr_soft_update_floor", 1.0)),
            ascr_soft_update_power=float(getattr(args, "ascr_soft_update_power", 1.0)),
            ascr_boundary_trajectory_lock_width=int(
                getattr(args, "ascr_boundary_trajectory_lock_width", 0)
            ),
            ascr_boundary_trajectory_lock_weight=float(
                getattr(args, "ascr_boundary_trajectory_lock_weight", 0.0)
            ),
            ascr_boundary_trajectory_lock_distance_width=int(
                getattr(args, "ascr_boundary_trajectory_lock_distance_width", 0)
            ),
            ascr_boundary_trajectory_lock_distance_power=float(
                getattr(args, "ascr_boundary_trajectory_lock_distance_power", 1.0)
            ),
            ascr_edge_preserve_weight=float(
                getattr(args, "ascr_edge_preserve_weight", 0.0)
            ),
            ascr_edge_laplacian_weight=float(
                getattr(args, "ascr_edge_laplacian_weight", 0.0)
            ),
            ascr_dark_halo_weight=float(getattr(args, "ascr_dark_halo_weight", 0.0)),
            ascr_dark_halo_margin=float(getattr(args, "ascr_dark_halo_margin", 0.0)),
            ascr_step_schedule=str(getattr(args, "ascr_step_schedule", "constant")),
            diagnostic_timesteps=trace_timesteps,
            diagnostic_rows=batch_trace_rows,
                coupling_mode=coupling_mode,
            )
            for diagnostic in batch_trace_rows:
                item = int(diagnostic["batch_item"])
                diagnostic["sample_id"] = str(
                    batch_records[item].get(
                        "sample_id", f"sample_{batch_records[item]['index']:05d}"
                    )
                )
                diagnostic["sample_index"] = int(batch_records[item]["index"])
                rectification_trace_rows.append(diagnostic)
            pre_pixels = _to_uint8(samples)
        elif args.injection_mode == "single_local_repaint":
            background_crops = _to_tensor(
                [row["region"] for row in batch_records], device
            )
            support_crops = _mask_tensor(
                [row["support"].astype(np.float32) for row in batch_records],
                device,
            )
            local_samples = _local_repaint_batch(
                local_model=local_model,
                local_diffusion=local_diffusion,
                background_crops=background_crops,
                support_masks=support_crops,
                seed=args.seed + batch_start,
            )
            local_pixels = _to_uint8(local_samples)
            full_images: list[np.ndarray] = []
            for item, row in enumerate(batch_records):
                full = row["background"].copy()
                top, left = row["top"], row["left"]
                size = row["adjusted_local"].shape[0]
                crop = full[top : top + size, left : left + size]
                crop[row["support"]] = local_pixels[item, 0][row["support"]]
                full_images.append(full)
            pre_pixels = np.stack(full_images)[:, None]
        else:
            full_images = []
            for row in batch_records:
                full = row["background"].astype(np.float32).copy()
                top, left = row["top"], row["left"]
                size = row["adjusted_local"].shape[0]
                alpha = row["alpha"].astype(np.float32)
                composed = (
                    row["region"].astype(np.float32) * (1.0 - alpha)
                    + row["adjusted_local"].astype(np.float32) * alpha
                )
                full[top : top + size, left : left + size] = composed
                full_images.append(np.rint(full).clip(0, 255).astype(np.uint8))
            pre_pixels = np.stack(full_images)[:, None]
        for item, row in enumerate(batch_records):
            index = row["index"]
            sample_id = str(row.get("sample_id", f"sample_{index:05d}"))
            filename = f"{sample_id}.png"
            image_path = images_dir / filename
            mask_path = masks_dir / filename
            support_path = support_dir / filename
            alpha_path = alpha_dir / filename
            ring_path = ring_dir / filename
            injection_ring_path = injection_ring_dir / filename
            anatomy_rho_path = anatomy_rho_dir / filename
            hard_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            support_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            alpha_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            ring_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            injection_ring_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            anatomy_rho_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            size = row["adjusted_local"].shape[0]
            top, left = row["top"], row["left"]
            hard_canvas[top : top + size, left : left + size] = row["lesion"].astype(np.uint8) * 255
            support_canvas[top : top + size, left : left + size] = row["support"].astype(np.uint8) * 255
            alpha_canvas[top : top + size, left : left + size] = np.round(row["alpha"] * 255).astype(np.uint8)
            ring_canvas[top : top + size, left : left + size] = np.round(row["eval_ring"] * 255).astype(np.uint8)
            injection_ring_canvas[top : top + size, left : left + size] = np.round(row["ring"] * 255).astype(np.uint8)
            anatomy_rho_canvas[top : top + size, left : left + size] = np.round(
                np.clip(row["anatomy_rho"], 0.0, 1.0) * 255
            ).astype(np.uint8)
            final_image = pre_pixels[item, 0]
            save_gray(image_path, final_image)
            save_gray(mask_path, hard_canvas)
            save_gray(support_path, support_canvas)
            save_gray(alpha_path, alpha_canvas)
            save_gray(ring_path, ring_canvas)
            save_gray(injection_ring_path, injection_ring_canvas)
            save_gray(anatomy_rho_path, anatomy_rho_canvas)
            image_paths.append(image_path)
            bbox_values = bbox(hard_canvas > 0)
            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "pair_id": _pair_id(Path(row["background_path"]), sample_id),
                    "ascr_config_hash": ascr_config_hash,
                    "mode": f"trajectory_x0_{args.injection_mode}",
                    "seed": args.seed,
                    "image_path": str(image_path.resolve()),
                    "mask_path": str(mask_path.resolve()),
                    "support_mask_path": str(support_path.resolve()),
                    "alpha_mask_path": str(alpha_path.resolve()),
                    "ring_mask_path": str(ring_path.resolve()),
                    "injection_ring_mask_path": str(injection_ring_path.resolve()),
                    "anatomy_rho_map_path": str(anatomy_rho_path.resolve()),
                    "background_path": str(Path(row["background_path"]).resolve()),
                    "local_path": str(Path(row["local_path"]).resolve()),
                    "top": top,
                    "left": left,
                    "patch_size": size,
                    "bbox_left": bbox_values[0],
                    "bbox_top": bbox_values[1],
                    "bbox_width": bbox_values[2],
                    "bbox_height": bbox_values[3],
                    "image_sha256": file_sha256(image_path),
                    "background_sha256": file_sha256(Path(row["background_path"])),
                    "mask_sha256": file_sha256(mask_path),
                    "injection_mode": args.injection_mode,
                    "anatomy_gate_gamma": args.anatomy_gate_gamma,
                    "anatomy_complexity_window": args.anatomy_complexity_window,
                    "anatomy_complexity_tissue_mask": int(args.anatomy_complexity_tissue_mask),
                    "anatomy_rho_mean": float(np.mean(row["anatomy_rho"])),
                    "anatomy_rho_max": float(np.max(row["anatomy_rho"])),
                    "ring_width": args.ring_width,
                    "ring_alpha": args.ring_alpha,
                    "ascr_step_size": args.ascr_step_size,
                    "ascr_hf_weight": args.ascr_hf_weight,
                    "ascr_sparse_boost": args.ascr_sparse_boost,
                    "ascr_dc_weight": args.ascr_dc_weight,
                    "ascr_x0_target_weight": float(
                        getattr(args, "ascr_x0_target_weight", 0.0)
                    ),
                    "ascr_topk_fraction": float(getattr(args, "ascr_topk_fraction", 0.05)),
                    "ascr_topk_min_pixels": int(getattr(args, "ascr_topk_min_pixels", 8)),
                    "ascr_topk_max_pixels": int(getattr(args, "ascr_topk_max_pixels", 64)),
                    "ascr_topk_temperature": float(
                        getattr(args, "ascr_topk_temperature", 0.05)
                    ),
                    "ascr_componentwise_topk": int(
                        bool(getattr(args, "ascr_componentwise_topk", False))
                    ),
                    "ascr_component_coverage_weight": float(
                        getattr(args, "ascr_component_coverage_weight", 0.0)
                    ),
                    "ascr_missing_component_weight": float(
                        getattr(args, "ascr_missing_component_weight", 0.0)
                    ),
                    "ascr_missing_component_floor": float(
                        getattr(args, "ascr_missing_component_floor", 0.6)
                    ),
                    "ascr_adaptive_topk": int(
                        bool(getattr(args, "ascr_adaptive_topk", False))
                    ),
                    "ascr_topk_small_area_threshold": float(
                        getattr(args, "ascr_topk_small_area_threshold", 100.0)
                    ),
                    "ascr_topk_large_area_threshold": float(
                        getattr(args, "ascr_topk_large_area_threshold", 400.0)
                    ),
                    "ascr_topk_small_fraction": float(
                        getattr(args, "ascr_topk_small_fraction", 0.10)
                    ),
                    "ascr_topk_medium_fraction": float(
                        getattr(args, "ascr_topk_medium_fraction", 0.05)
                    ),
                    "ascr_topk_large_fraction": float(
                        getattr(args, "ascr_topk_large_fraction", 0.03)
                    ),
                    "ascr_count_weight": float(getattr(args, "ascr_count_weight", 0.25)),
                    "ascr_trust_region_enabled": int(
                        bool(getattr(args, "ascr_trust_region_enabled", False))
                    ),
                    "ascr_trust_region_scale_mode": str(
                        getattr(args, "ascr_trust_region_scale_mode", "quantile")
                    ),
                    "ascr_trust_region_scale_quantile": float(
                        getattr(args, "ascr_trust_region_scale_quantile", 0.75)
                    ),
                    "ascr_trust_region_scale_floor": float(
                        getattr(args, "ascr_trust_region_scale_floor", 0.05)
                    ),
                    "ascr_trust_region_mean_cap": float(
                        getattr(args, "ascr_trust_region_mean_cap", 0.20)
                    ),
                    "ascr_trust_region_max_cap": float(
                        getattr(args, "ascr_trust_region_max_cap", 0.35)
                    ),
                    "ascr_confidence_schedule": str(
                        getattr(args, "ascr_confidence_schedule", "constant")
                    ),
                    "ascr_confidence_start_frac": float(
                        getattr(args, "ascr_confidence_start_frac", 0.80)
                    ),
                    "ascr_confidence_full_frac": float(
                        getattr(args, "ascr_confidence_full_frac", 0.98)
                    ),
                    "ascr_confidence_floor": float(
                        getattr(args, "ascr_confidence_floor", 0.25)
                    ),
                    "ascr_agreement_threshold": float(
                        getattr(args, "ascr_agreement_threshold", 0.0)
                    ),
                    "ascr_agreement_floor": float(
                        getattr(args, "ascr_agreement_floor", 0.25)
                    ),
                    "ascr_calibrated_x0_weight": float(
                        getattr(args, "ascr_calibrated_x0_weight", 0.0)
                    ),
                    "ascr_contrast_weight": float(
                        getattr(args, "ascr_contrast_weight", 0.0)
                    ),
                    "ascr_contrast_target": getattr(args, "ascr_contrast_target", None),
                    "ascr_contrast_conditioning_weight": float(
                        getattr(args, "ascr_contrast_conditioning_weight", 0.0)
                    ),
                    "ascr_contrast_conditioning_min": getattr(
                        args, "ascr_contrast_conditioning_min", None
                    ),
                    "ascr_contrast_conditioning_max": getattr(
                        args, "ascr_contrast_conditioning_max", None
                    ),
                    "ascr_boundary_preserve_weight": float(
                        getattr(args, "ascr_boundary_preserve_weight", 0.0)
                    ),
                    "ascr_core_erode": int(getattr(args, "ascr_core_erode", 0)),
                    "ascr_boundary_guard_width": int(
                        getattr(args, "ascr_boundary_guard_width", 0)
                    ),
                    "ascr_boundary_blend": float(
                        getattr(args, "ascr_boundary_blend", 0.0)
                    ),
                    "ascr_boundary_blend_distance_width": int(
                        getattr(args, "ascr_boundary_blend_distance_width", 0)
                    ),
                    "ascr_boundary_blend_distance_power": float(
                        getattr(args, "ascr_boundary_blend_distance_power", 1.0)
                    ),
                    "ascr_soft_update_width": int(
                        getattr(args, "ascr_soft_update_width", 0)
                    ),
                    "ascr_soft_update_floor": float(
                        getattr(args, "ascr_soft_update_floor", 1.0)
                    ),
                    "ascr_soft_update_power": float(
                        getattr(args, "ascr_soft_update_power", 1.0)
                    ),
                    "ascr_boundary_trajectory_lock_width": int(
                        getattr(args, "ascr_boundary_trajectory_lock_width", 0)
                    ),
                    "ascr_boundary_trajectory_lock_weight": float(
                        getattr(args, "ascr_boundary_trajectory_lock_weight", 0.0)
                    ),
                    "ascr_boundary_trajectory_lock_distance_width": int(
                        getattr(args, "ascr_boundary_trajectory_lock_distance_width", 0)
                    ),
                    "ascr_boundary_trajectory_lock_distance_power": float(
                        getattr(args, "ascr_boundary_trajectory_lock_distance_power", 1.0)
                    ),
                    "ascr_edge_preserve_weight": float(
                        getattr(args, "ascr_edge_preserve_weight", 0.0)
                    ),
                    "ascr_edge_laplacian_weight": float(
                        getattr(args, "ascr_edge_laplacian_weight", 0.0)
                    ),
                    "ascr_dark_halo_weight": float(
                        getattr(args, "ascr_dark_halo_weight", 0.0)
                    ),
                    "ascr_dark_halo_margin": float(
                        getattr(args, "ascr_dark_halo_margin", 0.0)
                    ),
                    **_trajectory_clinical_metadata(
                        background_metadata=row.get("background_metadata", {}),
                        local_metadata=row.get("local_metadata", {}),
                    ),
                }
            )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    _write_grid(image_paths, output_dir / "grid.png")
    trace_path = output_dir / "rectification_trace.csv"
    if rectification_trace_rows:
        pd.DataFrame(rectification_trace_rows).to_csv(trace_path, index=False)
    metadata = {
        "mode": f"trajectory_x0_{args.injection_mode}",
        "count": args.count,
        "seed": args.seed,
        "global_checkpoint": str(args.global_checkpoint.resolve()),
        "local_checkpoint": str(args.local_checkpoint.resolve()),
        "background_dir": str(args.background_dir.resolve()),
        "local_dir": str(args.local_dir.resolve()),
        "background_manifest": (
            str(args.background_manifest.resolve()) if args.background_manifest else ""
        ),
        "background_kind": args.background_kind,
        "background_split": args.background_split,
        "local_manifest": str(args.local_manifest.resolve()) if args.local_manifest else "",
        "pair_manifest": (
            str(Path(pair_manifest).resolve()) if pair_manifest is not None else ""
        ),
        "local_kind": args.local_kind,
        "local_split": args.local_split,
        "lambda_max": args.lambda_max,
        "lambda_min": args.lambda_min,
        "lambda_power": args.lambda_power,
        "lambda_schedule": args.lambda_schedule,
        "lambda_switch_frac": args.lambda_switch_frac,
        "injection_mode": args.injection_mode,
        "anatomy_gate_gamma": args.anatomy_gate_gamma,
        "anatomy_complexity_window": args.anatomy_complexity_window,
        "anatomy_complexity_tissue_mask": int(args.anatomy_complexity_tissue_mask),
        "ring_width": args.ring_width,
        "ring_alpha": args.ring_alpha,
        "ascr_step_size": args.ascr_step_size,
        "ascr_step_schedule": str(
            getattr(args, "ascr_step_schedule", "constant")
        ),
        "diagnostic_timesteps": [
            int(value) for value in getattr(args, "diagnostic_timesteps", [])
        ],
        "rectification_trace": (
            str(trace_path.resolve()) if rectification_trace_rows else None
        ),
        "ascr_hf_weight": args.ascr_hf_weight,
        "ascr_sparse_boost": args.ascr_sparse_boost,
        "ascr_dc_weight": args.ascr_dc_weight,
        "ascr_x0_target_weight": float(getattr(args, "ascr_x0_target_weight", 0.0)),
        "ascr_topk_fraction": float(getattr(args, "ascr_topk_fraction", 0.05)),
        "ascr_topk_min_pixels": int(getattr(args, "ascr_topk_min_pixels", 8)),
        "ascr_topk_max_pixels": int(getattr(args, "ascr_topk_max_pixels", 64)),
        "ascr_topk_temperature": float(getattr(args, "ascr_topk_temperature", 0.05)),
        "ascr_componentwise_topk": int(
            bool(getattr(args, "ascr_componentwise_topk", False))
        ),
        "ascr_component_coverage_weight": float(
            getattr(args, "ascr_component_coverage_weight", 0.0)
        ),
        "ascr_missing_component_weight": float(
            getattr(args, "ascr_missing_component_weight", 0.0)
        ),
        "ascr_missing_component_floor": float(
            getattr(args, "ascr_missing_component_floor", 0.6)
        ),
        "ascr_adaptive_topk": int(bool(getattr(args, "ascr_adaptive_topk", False))),
        "ascr_topk_small_area_threshold": float(
            getattr(args, "ascr_topk_small_area_threshold", 100.0)
        ),
        "ascr_topk_large_area_threshold": float(
            getattr(args, "ascr_topk_large_area_threshold", 400.0)
        ),
        "ascr_topk_small_fraction": float(
            getattr(args, "ascr_topk_small_fraction", 0.10)
        ),
        "ascr_topk_medium_fraction": float(
            getattr(args, "ascr_topk_medium_fraction", 0.05)
        ),
        "ascr_topk_large_fraction": float(
            getattr(args, "ascr_topk_large_fraction", 0.03)
        ),
        "ascr_count_weight": float(getattr(args, "ascr_count_weight", 0.25)),
        "ascr_trust_region_enabled": int(
            bool(getattr(args, "ascr_trust_region_enabled", False))
        ),
        "ascr_trust_region_scale_mode": str(
            getattr(args, "ascr_trust_region_scale_mode", "quantile")
        ),
        "ascr_trust_region_scale_quantile": float(
            getattr(args, "ascr_trust_region_scale_quantile", 0.75)
        ),
        "ascr_trust_region_scale_floor": float(
            getattr(args, "ascr_trust_region_scale_floor", 0.05)
        ),
        "ascr_trust_region_mean_cap": float(
            getattr(args, "ascr_trust_region_mean_cap", 0.20)
        ),
        "ascr_trust_region_max_cap": float(
            getattr(args, "ascr_trust_region_max_cap", 0.35)
        ),
        "ascr_confidence_schedule": str(
            getattr(args, "ascr_confidence_schedule", "constant")
        ),
        "ascr_confidence_start_frac": float(
            getattr(args, "ascr_confidence_start_frac", 0.80)
        ),
        "ascr_confidence_full_frac": float(
            getattr(args, "ascr_confidence_full_frac", 0.98)
        ),
        "ascr_confidence_floor": float(
            getattr(args, "ascr_confidence_floor", 0.25)
        ),
        "ascr_agreement_threshold": float(
            getattr(args, "ascr_agreement_threshold", 0.0)
        ),
        "ascr_agreement_floor": float(
            getattr(args, "ascr_agreement_floor", 0.25)
        ),
        "ascr_calibrated_x0_weight": float(
            getattr(args, "ascr_calibrated_x0_weight", 0.0)
        ),
        "ascr_contrast_weight": float(getattr(args, "ascr_contrast_weight", 0.0)),
        "ascr_contrast_target": getattr(args, "ascr_contrast_target", None),
        "ascr_contrast_conditioning_weight": float(
            getattr(args, "ascr_contrast_conditioning_weight", 0.0)
        ),
        "ascr_contrast_conditioning_min": getattr(
            args, "ascr_contrast_conditioning_min", None
        ),
        "ascr_contrast_conditioning_max": getattr(
            args, "ascr_contrast_conditioning_max", None
        ),
        "ascr_boundary_preserve_weight": float(
            getattr(args, "ascr_boundary_preserve_weight", 0.0)
        ),
        "ascr_core_erode": int(getattr(args, "ascr_core_erode", 0)),
        "ascr_boundary_guard_width": int(getattr(args, "ascr_boundary_guard_width", 0)),
        "ascr_boundary_blend": float(getattr(args, "ascr_boundary_blend", 0.0)),
        "ascr_boundary_blend_distance_width": int(
            getattr(args, "ascr_boundary_blend_distance_width", 0)
        ),
        "ascr_boundary_blend_distance_power": float(
            getattr(args, "ascr_boundary_blend_distance_power", 1.0)
        ),
        "ascr_soft_update_width": int(getattr(args, "ascr_soft_update_width", 0)),
        "ascr_soft_update_floor": float(getattr(args, "ascr_soft_update_floor", 1.0)),
        "ascr_soft_update_power": float(getattr(args, "ascr_soft_update_power", 1.0)),
        "ascr_boundary_trajectory_lock_width": int(
            getattr(args, "ascr_boundary_trajectory_lock_width", 0)
        ),
        "ascr_boundary_trajectory_lock_weight": float(
            getattr(args, "ascr_boundary_trajectory_lock_weight", 0.0)
        ),
        "ascr_boundary_trajectory_lock_distance_width": int(
            getattr(args, "ascr_boundary_trajectory_lock_distance_width", 0)
        ),
        "ascr_boundary_trajectory_lock_distance_power": float(
            getattr(args, "ascr_boundary_trajectory_lock_distance_power", 1.0)
        ),
        "ascr_edge_preserve_weight": float(
            getattr(args, "ascr_edge_preserve_weight", 0.0)
        ),
        "ascr_edge_laplacian_weight": float(
            getattr(args, "ascr_edge_laplacian_weight", 0.0)
        ),
        "ascr_dark_halo_weight": float(getattr(args, "ascr_dark_halo_weight", 0.0)),
        "ascr_dark_halo_margin": float(getattr(args, "ascr_dark_halo_margin", 0.0)),
        "eval_boundary_width": EVAL_BOUNDARY_WIDTH,
        "alpha_dilate": args.alpha_dilate,
        "alpha_blur_sigma": args.alpha_blur_sigma,
        "tissue_threshold": args.tissue_threshold,
        "min_tissue_fraction": args.min_tissue_fraction,
        "manifest": str(manifest_path.resolve()),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-checkpoint", type=Path, required=True)
    parser.add_argument("--local-checkpoint", type=Path, required=True)
    parser.add_argument("--background-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--background-manifest", type=Path)
    parser.add_argument("--background-kind", default="global")
    parser.add_argument("--background-split", default="train")
    parser.add_argument("--local-manifest", type=Path)
    parser.add_argument(
        "--pair-manifest",
        type=Path,
        help="Lock background, Local source, masks, and insertion coordinates.",
    )
    parser.add_argument("--local-kind", default="local")
    parser.add_argument("--local-split", default="train")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--injection-mode",
        choices=(
            "ascr_score_rect",
            "global_local_no_grad",
            "global_only_repaint",
            "single_local_repaint",
            "local_posthoc",
        ),
        default="ascr_score_rect",
    )
    parser.add_argument("--ring-width", type=int, default=2)
    parser.add_argument("--ring-alpha", type=float, default=0.5)
    parser.add_argument(
        "--lambda-schedule",
        choices=("power", "constant", "late", "cosine"),
        default="power",
    )
    parser.add_argument("--lambda-min", type=float, default=0.3)
    parser.add_argument("--lambda-max", type=float, default=1.0)
    parser.add_argument("--lambda-power", type=float, default=0.7)
    parser.add_argument("--lambda-switch-frac", type=float, default=0.7)
    parser.add_argument("--anatomy-gate-gamma", type=float, default=0.0)
    parser.add_argument("--anatomy-complexity-window", type=int, default=9)
    parser.add_argument("--anatomy-complexity-tissue-mask", type=int, choices=(0, 1), default=1)
    parser.add_argument("--ascr-step-size", type=float, default=0.25)
    parser.add_argument(
        "--ascr-step-schedule",
        choices=("constant", "late_linear_decay"),
        default="constant",
    )
    parser.add_argument(
        "--diagnostic-timestep",
        dest="diagnostic_timesteps",
        type=int,
        action="append",
        default=[],
        help="Record rectification component gradients at this diffusion timestep.",
    )
    parser.add_argument("--ascr-hf-weight", type=float, default=0.5)
    parser.add_argument("--ascr-sparse-boost", type=float, default=1.0)
    parser.add_argument("--ascr-dc-weight", type=float, default=1.0)
    parser.add_argument("--ascr-x0-target-weight", type=float, default=0.0)
    parser.add_argument("--ascr-topk-fraction", type=float, default=0.05)
    parser.add_argument("--ascr-topk-min-pixels", type=int, default=8)
    parser.add_argument("--ascr-topk-max-pixels", type=int, default=64)
    parser.add_argument("--ascr-topk-temperature", type=float, default=0.05)
    parser.add_argument("--ascr-componentwise-topk", action="store_true")
    parser.add_argument("--ascr-component-coverage-weight", type=float, default=0.0)
    parser.add_argument("--ascr-missing-component-weight", type=float, default=0.0)
    parser.add_argument("--ascr-missing-component-floor", type=float, default=0.6)
    parser.add_argument("--ascr-adaptive-topk", action="store_true")
    parser.add_argument("--ascr-topk-small-area-threshold", type=float, default=100.0)
    parser.add_argument("--ascr-topk-large-area-threshold", type=float, default=400.0)
    parser.add_argument("--ascr-topk-small-fraction", type=float, default=0.10)
    parser.add_argument("--ascr-topk-medium-fraction", type=float, default=0.05)
    parser.add_argument("--ascr-topk-large-fraction", type=float, default=0.03)
    parser.add_argument("--ascr-count-weight", type=float, default=0.25)
    parser.add_argument("--ascr-trust-region-enabled", action="store_true")
    parser.add_argument(
        "--ascr-trust-region-scale-mode",
        choices=("quantile", "mean_floor"),
        default="quantile",
    )
    parser.add_argument("--ascr-trust-region-scale-quantile", type=float, default=0.75)
    parser.add_argument("--ascr-trust-region-scale-floor", type=float, default=0.05)
    parser.add_argument("--ascr-trust-region-mean-cap", type=float, default=0.20)
    parser.add_argument("--ascr-trust-region-max-cap", type=float, default=0.35)
    parser.add_argument(
        "--ascr-confidence-schedule",
        choices=("constant", "late_cosine"),
        default="constant",
    )
    parser.add_argument("--ascr-confidence-start-frac", type=float, default=0.80)
    parser.add_argument("--ascr-confidence-full-frac", type=float, default=0.98)
    parser.add_argument("--ascr-confidence-floor", type=float, default=0.25)
    parser.add_argument("--ascr-agreement-threshold", type=float, default=0.0)
    parser.add_argument("--ascr-agreement-floor", type=float, default=0.25)
    parser.add_argument("--ascr-calibrated-x0-weight", type=float, default=0.0)
    parser.add_argument("--ascr-contrast-weight", type=float, default=0.0)
    parser.add_argument("--ascr-contrast-target", type=float)
    parser.add_argument("--ascr-contrast-conditioning-weight", type=float, default=0.0)
    parser.add_argument("--ascr-contrast-conditioning-min", type=float)
    parser.add_argument("--ascr-contrast-conditioning-max", type=float)
    parser.add_argument("--ascr-boundary-preserve-weight", type=float, default=0.0)
    parser.add_argument("--ascr-core-erode", type=int, default=0)
    parser.add_argument("--ascr-boundary-guard-width", type=int, default=0)
    parser.add_argument("--ascr-boundary-blend", type=float, default=0.0)
    parser.add_argument("--ascr-boundary-blend-distance-width", type=int, default=0)
    parser.add_argument("--ascr-boundary-blend-distance-power", type=float, default=1.0)
    parser.add_argument("--ascr-boundary-trajectory-lock-width", type=int, default=0)
    parser.add_argument("--ascr-boundary-trajectory-lock-weight", type=float, default=0.0)
    parser.add_argument("--ascr-boundary-trajectory-lock-distance-width", type=int, default=0)
    parser.add_argument("--ascr-boundary-trajectory-lock-distance-power", type=float, default=1.0)
    parser.add_argument("--ascr-edge-preserve-weight", type=float, default=0.0)
    parser.add_argument("--ascr-edge-laplacian-weight", type=float, default=0.0)
    parser.add_argument("--ascr-dark-halo-weight", type=float, default=0.0)
    parser.add_argument("--ascr-dark-halo-margin", type=float, default=0.0)
    parser.add_argument("--tissue-threshold", type=int, default=5)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.70)
    parser.add_argument("--max-location-attempts", type=int, default=500)
    parser.add_argument("--alpha-dilate", type=int, default=4)
    parser.add_argument("--alpha-blur-sigma", type=float, default=2.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    metadata = run(parse_args())
    print(f"Saved {metadata['count']} rectified samples to {metadata['manifest']}")


if __name__ == "__main__":
    main()
