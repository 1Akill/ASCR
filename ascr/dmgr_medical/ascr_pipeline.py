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
from dmgr_medical.fp_critic import load_fp_critic
from dmgr_medical.contrastive_critic import load_contrastive_critic
from dmgr_medical.tail_gradient_control import load_tail_gradient_controller
from dmgr_medical.residual_transport import (
    apply_margin_repaired_residual_envelope,
    build_harmonic_extension_operator,
    lesion_support_envelope,
    nearest_support_source_indices,
    repair_support_margin,
    taper_harmonic_extension_operator,
)
from dmgr_medical.strc import (
    STRC_GENERATION_METADATA_FIELDS,
    STRC_MIDDLE_TRACE_TIMESTEPS,
    build_strc_generation_metadata,
    load_strc_predictor,
)
from dmgr_medical.rccp import RCCP_MODES, RCCPReferenceBank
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


def _validate_tail_gradient_configuration(args: argparse.Namespace) -> bool:
    weight = float(getattr(args, "ascr_tail_gradient_weight", 0.0))
    projection_step = float(
        getattr(args, "ascr_tail_gradient_projection_step", 0.0)
    )
    checkpoint = getattr(args, "ascr_tail_gradient_controller_checkpoint", None)
    if weight < 0.0 or projection_step < 0.0:
        raise ValueError("Tail-gradient weight and projection step must be non-negative")
    enabled = weight > 0.0 or projection_step > 0.0
    if enabled and checkpoint is None:
        raise ValueError(
            "ascr_tail_gradient_controller_checkpoint is required when "
            "tail-gradient control is enabled"
        )
    if checkpoint is not None and args.injection_mode != "ascr_score_rect":
        raise ValueError(
            "Tail-gradient control is only supported with ascr_score_rect"
        )
    return enabled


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


def _load_carrier_projection_strengths(
    manifest: Path,
    *,
    sample_ids: list[str],
    strength_column: str = "ascr_carrier_residual_strength",
) -> dict[str, float]:
    """Load one locked carrier strength for every requested sample ID."""
    frame = pd.read_csv(manifest)
    required = {"sample_id", strength_column}
    if missing := required - set(frame.columns):
        raise ValueError(f"carrier strength manifest missing columns: {sorted(missing)}")
    ids = frame["sample_id"].astype(str)
    duplicated = sorted(ids[ids.duplicated(keep=False)].unique().tolist())
    if duplicated:
        raise ValueError(
            "carrier strength manifest has duplicate sample IDs: "
            f"{duplicated[:5]}"
        )
    values = pd.to_numeric(frame[strength_column], errors="coerce")
    if values.isna().any() or ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("carrier projection strengths must be finite values in [0, 1]")
    lookup = dict(zip(ids, values.astype(float), strict=True))
    missing_ids = sorted(set(map(str, sample_ids)) - set(lookup))
    if missing_ids:
        raise ValueError(
            "carrier strength manifest is missing sample IDs: " f"{missing_ids[:5]}"
        )
    return {sample_id: lookup[sample_id] for sample_id in map(str, sample_ids)}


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
    tail_gradient_enabled = _validate_tail_gradient_configuration(args)
    if args.anatomy_gate_gamma < 0:
        raise ValueError("anatomy_gate_gamma must be non-negative")
    if args.anatomy_complexity_window < 1:
        raise ValueError("anatomy_complexity_window must be >= 1")
    if args.count <= 0:
        raise ValueError("count must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    emit_counterfactual_twins = bool(
        getattr(args, "emit_counterfactual_twins", False)
    )
    if emit_counterfactual_twins and args.injection_mode != "ascr_score_rect":
        raise ValueError(
            "counterfactual twins are only supported for ascr_score_rect"
        )
    if float(getattr(args, "counterfactual_identity_tolerance", 1e-6)) < 0.0:
        raise ValueError("counterfactual_identity_tolerance must be non-negative")
    carrier_projection_enabled = bool(
        getattr(args, "carrier_projection_enabled", False)
    )
    carrier_projection_mode = str(
        getattr(
            args,
            "carrier_projection_mode",
            "real_reference_conditional_distribution",
        )
    )
    carrier_residual_strength = float(
        getattr(args, "carrier_residual_strength", 1.0)
    )
    carrier_strength_manifest = getattr(
        args, "carrier_projection_strength_manifest", None
    )
    carrier_strength_column = str(
        getattr(
            args,
            "carrier_projection_strength_column",
            "ascr_carrier_residual_strength",
        )
    )
    rccp_mode = str(getattr(args, "rccp_mode", "off"))
    rccp_reference_bank_path = getattr(args, "rccp_reference_bank", None)
    rccp_amplitude_min = float(getattr(args, "rccp_amplitude_min", 0.8))
    rccp_amplitude_max = float(getattr(args, "rccp_amplitude_max", 1.2))
    rccp_quantile_min = float(getattr(args, "rccp_quantile_min", 0.05))
    rccp_quantile_max = float(getattr(args, "rccp_quantile_max", 0.95))
    continuation_diagnostic_enabled = bool(
        getattr(args, "continuation_diagnostic_enabled", False)
    )
    continuation_probe_timesteps = {
        int(value)
        for value in getattr(args, "continuation_probe_timesteps", [])
    }
    continuation_probe_sets = int(getattr(args, "continuation_probe_sets", 2))
    continuation_probes_per_set = int(
        getattr(args, "continuation_probes_per_set", 4)
    )
    continuation_probe_angle = float(
        getattr(args, "continuation_probe_angle", 0.05)
    )
    continuation_probe_seed = int(getattr(args, "continuation_probe_seed", 3101))
    continuation_probe_mode = str(
        getattr(args, "continuation_probe_mode", "random_sets")
    )
    continuation_repair_mode = str(getattr(args, "continuation_repair_mode", "off"))
    continuation_repair_angles = tuple(
        float(value)
        for value in getattr(
            args, "continuation_repair_angles", [0.05, 0.025, 0.0125]
        )
    )
    continuation_repair_relative_improvement = float(
        getattr(args, "continuation_repair_relative_improvement", 1e-3)
    )
    continuation_repair_absolute_improvement = float(
        getattr(args, "continuation_repair_absolute_improvement", 1e-12)
    )
    continuation_transport_enabled = bool(
        getattr(args, "continuation_transport_enabled", False)
    )
    continuation_transport_state_space = str(
        getattr(args, "continuation_transport_state_space", "pre_calibration_target")
    )
    continuation_transport_relative_tolerance = float(
        getattr(args, "continuation_transport_relative_tolerance", 1e-4)
    )
    continuation_transport_absolute_tolerance = float(
        getattr(args, "continuation_transport_absolute_tolerance", 1e-12)
    )
    continuation_transport_reverse_audit_enabled = bool(
        getattr(args, "continuation_transport_reverse_audit_enabled", False)
    )
    if carrier_projection_mode != "real_reference_conditional_distribution":
        raise ValueError("Unsupported carrier_projection_mode")
    if not 0.0 <= carrier_residual_strength <= 1.0:
        raise ValueError("carrier_residual_strength must be in [0, 1]")
    if carrier_projection_enabled and args.injection_mode != "ascr_score_rect":
        raise ValueError("Carrier projection is only supported with ascr_score_rect")
    if carrier_strength_manifest is not None and not carrier_projection_enabled:
        raise ValueError("A carrier strength manifest requires carrier projection")
    if rccp_mode not in RCCP_MODES:
        raise ValueError(f"Unsupported rccp_mode: {rccp_mode}")
    if rccp_mode != "off":
        if args.injection_mode != "ascr_score_rect":
            raise ValueError("RCCP is only supported with ascr_score_rect")
        if emit_counterfactual_twins:
            raise ValueError(
                "RCCP cannot share the lesion-null counterfactual-twin path: "
                "the affine real-reference mean would make the null branch non-null"
            )
        if rccp_reference_bank_path is None:
            raise ValueError("active RCCP requires rccp_reference_bank")
        if not 0.0 < rccp_amplitude_min <= rccp_amplitude_max:
            raise ValueError("RCCP amplitude bounds must satisfy 0 < min <= max")
        if not 0.0 <= rccp_quantile_min <= rccp_quantile_max <= 1.0:
            raise ValueError("RCCP quantile bounds must lie in [0, 1]")
    elif rccp_reference_bank_path is not None:
        raise ValueError("rccp_reference_bank requires an active rccp_mode")
    if continuation_diagnostic_enabled:
        if rccp_mode != "norm_only" or args.injection_mode != "ascr_score_rect":
            raise ValueError(
                "continuation diagnostic requires ascr_score_rect with RCCP norm_only"
            )
        if emit_counterfactual_twins:
            raise ValueError("continuation diagnostic does not support counterfactual twins")
        if continuation_probe_mode not in {"random_sets", "full_basis"}:
            raise ValueError("unsupported continuation_probe_mode")
        if continuation_repair_mode not in {
            "off", "local_only", "global_only", "joint_pareto"
        }:
            raise ValueError("unsupported continuation_repair_mode")
        if continuation_repair_mode != "off" and continuation_probe_mode != "full_basis":
            raise ValueError("continuation repair requires full_basis mode")
        if continuation_transport_enabled and continuation_repair_mode != "joint_pareto":
            raise ValueError(
                "persistent continuation transport requires joint_pareto repair"
            )
        if continuation_transport_state_space not in {
            "pre_calibration_target",
            "post_calibration_integrated_tangent",
            "post_calibration_feedback_tangent",
        }:
            raise ValueError("unsupported continuation transport state space")
        if continuation_transport_reverse_audit_enabled and (
            continuation_transport_state_space
            != "post_calibration_feedback_tangent"
        ):
            raise ValueError(
                "reverse audit requires post_calibration_feedback_tangent"
            )
        if continuation_probe_mode == "random_sets" and (
            continuation_probe_sets < 2 or continuation_probes_per_set < 2
        ):
            raise ValueError(
                "continuation diagnostic requires at least two sets and two probes per set"
            )
        if not continuation_probe_timesteps:
            raise ValueError("continuation diagnostic requires probe timesteps")
    residual_transition_mode = str(
        getattr(args, "ascr_residual_transition_mode", "none")
    )
    if residual_transition_mode not in {
        "none",
        "margin_repaired_smootherstep_v1",
        "trajectory_x0_smootherstep_v2",
        "trajectory_residual_extension_v3",
        "trajectory_harmonic_extension_v4",
        "trajectory_harmonic_quintic_v5",
    }:
        raise ValueError("Unsupported ascr_residual_transition_mode")
    residual_transition_margin = float(
        getattr(args, "ascr_residual_transition_margin", 3.0)
    )
    if residual_transition_mode != "none" and args.injection_mode != "ascr_score_rect":
        raise ValueError("Residual transition state is only supported with ascr_score_rect")
    if residual_transition_mode != "none" and residual_transition_margin != 3.0:
        raise ValueError("residual transition margin is structurally fixed at 3 pixels")
    if continuation_diagnostic_enabled and residual_transition_mode != "none":
        raise ValueError("continuation diagnostic requires residual transition mode none")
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
        ("ascr_fp_critic_start_fraction", 0.20),
        ("ascr_tail_gradient_start_fraction", 0.20),
        ("ascr_contrastive_start_fraction", 0.20),
        ("ascr_strc_start_fraction", 0.25),
        ("ascr_strc_end_fraction", 0.75),
    ):
        value = float(getattr(args, name, default))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if float(getattr(args, "ascr_strc_end_fraction", 0.75)) < float(
        getattr(args, "ascr_strc_start_fraction", 0.25)
    ):
        raise ValueError("ascr_strc_end_fraction must not precede start_fraction")
    hard_negative_probability = getattr(
        args, "ascr_fp_critic_hard_negative_probability", None
    )
    if hard_negative_probability is not None and not (
        0.0 <= float(hard_negative_probability) <= 1.0
    ):
        raise ValueError(
            "ascr_fp_critic_hard_negative_probability must be in [0, 1]"
        )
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
        ("ascr_strc_guidance_scale", 0.0),
        ("ascr_strc_gradient_clip", 1.0),
        ("ascr_tail_gradient_weight", 0.0),
        ("ascr_tail_gradient_projection_step", 0.0),
    ):
        if float(getattr(args, name, default)) < 0:
            raise ValueError(f"{name} must be non-negative")
    missing_component_floor = float(
        getattr(args, "ascr_missing_component_floor", 0.6)
    )
    if not 0.0 <= missing_component_floor <= 1.0:
        raise ValueError("ascr_missing_component_floor must be in [0, 1]")
    output_dir = Path(args.output_dir)
    if output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    device = torch.device(args.device)
    fp_critic = None
    fp_critic_metadata: dict[str, Any] = {}
    fp_critic_checkpoint = getattr(args, "ascr_fp_critic_checkpoint", None)
    if fp_critic_checkpoint is not None:
        fp_critic, fp_critic_metadata = load_fp_critic(
            Path(fp_critic_checkpoint), device
        )
    tail_gradient_controller = None
    tail_gradient_metadata: dict[str, Any] = {}
    tail_gradient_checkpoint = getattr(
        args, "ascr_tail_gradient_controller_checkpoint", None
    )
    tail_gradient_checkpoint_sha256 = None
    if tail_gradient_checkpoint is not None:
        tail_gradient_checkpoint = Path(tail_gradient_checkpoint)
        tail_gradient_checkpoint_sha256 = file_sha256(tail_gradient_checkpoint)
        tail_gradient_controller, tail_gradient_metadata = (
            load_tail_gradient_controller(tail_gradient_checkpoint, device)
        )
    if tail_gradient_enabled and tail_gradient_controller is None:  # defensive
        raise RuntimeError("Tail-gradient controller loading unexpectedly failed")
    contrastive_encoder = None
    contrastive_positive_prototype = None
    contrastive_negative_prototypes = None
    contrastive_metadata: dict[str, Any] = {}
    contrastive_checkpoint = getattr(args, "ascr_contrastive_checkpoint", None)
    if contrastive_checkpoint is not None:
        (
            contrastive_encoder,
            contrastive_positive_prototype,
            contrastive_negative_prototypes,
            contrastive_metadata,
        ) = load_contrastive_critic(Path(contrastive_checkpoint), device)
    strc_predictor = None
    strc_metadata: dict[str, Any] = {}
    strc_checkpoint = getattr(args, "ascr_strc_checkpoint", None)
    strc_checkpoint_sha256 = None
    if strc_checkpoint is not None:
        strc_checkpoint_sha256 = file_sha256(Path(strc_checkpoint))
        strc_predictor, strc_metadata = load_strc_predictor(
            Path(strc_checkpoint), device
        )
        if strc_predictor.metadata_dim != len(STRC_GENERATION_METADATA_FIELDS):
            raise ValueError(
                "STRC predictor metadata dimension does not match the locked "
                "generation metadata schema"
            )
        if strc_predictor.input_channels not in {1, 2}:
            raise ValueError("STRC predictor must accept x_t with optional support channel")
    if (
        float(getattr(args, "ascr_strc_guidance_scale", 0.0)) > 0.0
        and strc_predictor is None
    ):
        raise ValueError(
            "ascr_strc_checkpoint is required when STRC guidance is enabled"
        )
    if (
        float(getattr(args, "ascr_strc_guidance_scale", 0.0)) > 0.0
        and args.injection_mode != "ascr_score_rect"
    ):
        raise ValueError("STRC guidance is only supported with ascr_score_rect")
    if (
        strc_predictor is not None
        and strc_predictor.input_channels == 2
        and not bool(getattr(args, "ascr_strc_support_only", True))
    ):
        raise ValueError(
            "A support-conditioned STRC predictor requires support-only guidance"
        )
    config_hash_payload = dict(vars(args))
    config_hash_payload.update(
        {
            "ascr_strc_checkpoint_sha256": strc_checkpoint_sha256,
            "ascr_strc_checkpoint_metadata": strc_metadata,
            "ascr_tail_gradient_controller_checkpoint_sha256": (
                tail_gradient_checkpoint_sha256
            ),
            "ascr_tail_gradient_controller_metadata": tail_gradient_metadata,
        }
    )
    ascr_config_hash = _ascr_config_hash(config_hash_payload)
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

    carrier_strength_lookup: dict[str, float] | None = None
    if carrier_strength_manifest is not None:
        carrier_strength_manifest = Path(carrier_strength_manifest)
        carrier_strength_lookup = _load_carrier_projection_strengths(
            carrier_strength_manifest,
            sample_ids=[
                str(row.get("sample_id", f"sample_{row['index']:05d}"))
                for row in records
            ],
            strength_column=carrier_strength_column,
        )

    rccp_bank: RCCPReferenceBank | None = None
    if rccp_mode != "off":
        rccp_reference_bank_path = Path(rccp_reference_bank_path)
        rccp_bank = RCCPReferenceBank.load(rccp_reference_bank_path)
        for row in records:
            density = (
                row.get("background_metadata", {}).get("breast_density", "")
                or row.get("local_metadata", {}).get("breast_density", "")
            )
            outside = row["region"][~row["support"]]
            background_std = float(np.std(outside)) if outside.size else 0.0
            row["rccp_group_key"] = rccp_bank.select_key(
                breast_density=density,
                lesion_area=float(np.count_nonzero(row["lesion"])),
                background_std=background_std,
            )

    # Destructive output preparation happens only after every checkpoint,
    # manifest, source image, mask, and locked insertion has been validated.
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
    transition_envelope_dir = output_dir / "residual_transition_envelopes"
    counterfactual_dir = output_dir / "counterfactual_images"
    directories = [
        images_dir,
        masks_dir,
        support_dir,
        alpha_dir,
        ring_dir,
        injection_ring_dir,
        anatomy_rho_dir,
    ]
    if emit_counterfactual_twins:
        directories.append(counterfactual_dir)
    if residual_transition_mode != "none":
        directories.append(transition_envelope_dir)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    counterfactual_rows: list[dict[str, Any]] = []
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
        transition_envelopes_np: list[np.ndarray] | None = None
        transition_source_indices_np: list[np.ndarray] | None = None
        harmonic_operators_np: list[Any] | None = None
        repaired_support_canvases_np: list[np.ndarray] | None = None
        if residual_transition_mode in {
            "trajectory_x0_smootherstep_v2",
            "trajectory_residual_extension_v3",
            "trajectory_harmonic_extension_v4",
            "trajectory_harmonic_quintic_v5",
        }:
            transition_envelopes_np = []
            transition_source_indices_np = []
            harmonic_operators_np = []
            repaired_support_canvases_np = []
            for row in batch_records:
                size = row["adjusted_local"].shape[0]
                top, left = row["top"], row["left"]
                lesion_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
                support_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
                lesion_canvas[top : top + size, left : left + size] = row[
                    "lesion"
                ]
                support_canvas[top : top + size, left : left + size] = row[
                    "support"
                ]
                if residual_transition_mode in {
                    "trajectory_residual_extension_v3",
                    "trajectory_harmonic_extension_v4",
                    "trajectory_harmonic_quintic_v5",
                }:
                    repaired = repair_support_margin(
                        support_canvas,
                        support_canvas,
                        required_margin=residual_transition_margin,
                    )
                    if residual_transition_mode in {
                        "trajectory_harmonic_extension_v4",
                        "trajectory_harmonic_quintic_v5",
                    }:
                        operator = build_harmonic_extension_operator(
                            support_canvas, repaired
                        )
                        if residual_transition_mode == "trajectory_harmonic_quintic_v5":
                            taper = lesion_support_envelope(support_canvas, repaired)
                            operator = taper_harmonic_extension_operator(
                                operator, taper
                            )
                        harmonic_operators_np.append(operator)
                        envelope = np.zeros_like(support_canvas, dtype=np.float32)
                        envelope.flat[operator.original_indices] = 1.0
                        envelope.flat[operator.transition_indices] = (
                            operator.weights.sum(axis=1)
                        )
                    else:
                        envelope = lesion_support_envelope(support_canvas, repaired)
                        transition_source_indices_np.append(
                            nearest_support_source_indices(support_canvas)
                        )
                else:
                    repaired = repair_support_margin(
                        lesion_canvas,
                        support_canvas,
                        required_margin=residual_transition_margin,
                    )
                    envelope = lesion_support_envelope(lesion_canvas, repaired)
                repaired_support_canvases_np.append(repaired.astype(np.float32))
                transition_envelopes_np.append(envelope)
            support_canvases_np = repaired_support_canvases_np
        support_canvases = _mask_tensor(support_canvases_np, device)
        residual_transition_envelopes = (
            _mask_tensor(transition_envelopes_np, device)
            if transition_envelopes_np is not None
            and residual_transition_mode != "trajectory_harmonic_extension_v4"
            and residual_transition_mode != "trajectory_harmonic_quintic_v5"
            else None
        )
        residual_transition_source_indices = (
            torch.from_numpy(np.stack(transition_source_indices_np))
            .to(device=device, dtype=torch.long)
            if transition_source_indices_np
            else None
        )
        residual_transition_harmonic_operators = (
            [
                (
                    torch.from_numpy(operator.original_indices).to(device),
                    torch.from_numpy(operator.transition_indices).to(device),
                    torch.from_numpy(operator.source_indices).to(device),
                    torch.from_numpy(operator.weights).to(device),
                )
                for operator in harmonic_operators_np
            ]
            if harmonic_operators_np
            else None
        )
        batch_carrier_strength_values = [
            (
                carrier_strength_lookup[
                    str(row.get("sample_id", f"sample_{row['index']:05d}"))
                ]
                if carrier_strength_lookup is not None
                else carrier_residual_strength
            )
            for row in batch_records
        ]
        carrier_residual_strengths = (
            torch.tensor(
                batch_carrier_strength_values,
                device=device,
                dtype=backgrounds.dtype,
            )
            if carrier_strength_lookup is not None
            else None
        )
        rccp_groups = (
            rccp_bank.materialize(
                [str(row["rccp_group_key"]) for row in batch_records],
                device=device,
                dtype=backgrounds.dtype,
            )
            if rccp_bank is not None
            else None
        )
        rccp_reference_quantiles = (
            torch.tensor(
                [
                    min(
                        max(float(value), rccp_quantile_min),
                        rccp_quantile_max,
                    )
                    for value in batch_carrier_strength_values
                ],
                device=device,
                dtype=backgrounds.dtype,
            )
            if rccp_bank is not None
            else None
        )
        top_left = [(row["top"], row["left"]) for row in batch_records]
        strc_generation_metadata = None
        if bool(getattr(args, "ascr_strc_export_features", False)) or (
            strc_predictor is not None
            and float(getattr(args, "ascr_strc_guidance_scale", 0.0)) > 0.0
        ):
            strc_generation_metadata = build_strc_generation_metadata(
                backgrounds=backgrounds,
                locals_x0=locals_x0,
                core_crops=core_crops,
                support_canvases=support_canvases,
                anatomy_rho_crops=anatomy_rho_crops,
                top_left=top_left,
                clinical_metadata=[
                    _trajectory_clinical_metadata(
                        background_metadata=row.get("background_metadata", {}),
                        local_metadata=row.get("local_metadata", {}),
                    )
                    for row in batch_records
                ],
                carrier_projection_enabled=carrier_projection_enabled,
                carrier_residual_strength=carrier_residual_strength,
            )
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
            strc_feature_timesteps = (
                set(STRC_MIDDLE_TRACE_TIMESTEPS)
                if bool(getattr(args, "ascr_strc_export_features", False))
                else set()
            )
            trace_timesteps.update(strc_feature_timesteps)
            sampler_backgrounds = backgrounds
            sampler_locals_x0 = locals_x0
            sampler_core_crops = core_crops
            sampler_ring_crops = ring_crops
            sampler_anatomy_rho_crops = anatomy_rho_crops
            sampler_support_canvases = support_canvases
            sampler_top_left = top_left
            sampler_strc_metadata = strc_generation_metadata
            sampler_transition_envelopes = residual_transition_envelopes
            sampler_transition_source_indices = residual_transition_source_indices
            sampler_harmonic_operators = residual_transition_harmonic_operators
            sampler_carrier_strengths = carrier_residual_strengths
            sampler_rccp_groups = rccp_groups
            sampler_rccp_quantiles = rccp_reference_quantiles
            stochastic_pairing_factor = 1
            if emit_counterfactual_twins:
                null_locals_x0 = _to_tensor(
                    [row["region"] for row in batch_records], device
                )
                sampler_backgrounds = torch.cat([backgrounds, backgrounds], dim=0)
                sampler_locals_x0 = torch.cat([locals_x0, null_locals_x0], dim=0)
                sampler_core_crops = torch.cat([core_crops, core_crops], dim=0)
                sampler_ring_crops = torch.cat([ring_crops, ring_crops], dim=0)
                sampler_anatomy_rho_crops = torch.cat(
                    [anatomy_rho_crops, anatomy_rho_crops], dim=0
                )
                sampler_support_canvases = torch.cat(
                    [support_canvases, support_canvases], dim=0
                )
                sampler_top_left = [*top_left, *top_left]
                if strc_generation_metadata is not None:
                    sampler_strc_metadata = torch.cat(
                        [strc_generation_metadata, strc_generation_metadata], dim=0
                    )
                if sampler_transition_envelopes is not None:
                    sampler_transition_envelopes = torch.cat(
                        [
                            sampler_transition_envelopes,
                            sampler_transition_envelopes,
                        ],
                        dim=0,
                    )
                if sampler_transition_source_indices is not None:
                    sampler_transition_source_indices = torch.cat(
                        [
                            sampler_transition_source_indices,
                            sampler_transition_source_indices,
                        ],
                        dim=0,
                    )
                if sampler_harmonic_operators is not None:
                    sampler_harmonic_operators = [
                        *sampler_harmonic_operators,
                        *sampler_harmonic_operators,
                    ]
                if sampler_carrier_strengths is not None:
                    sampler_carrier_strengths = torch.cat(
                        [sampler_carrier_strengths, sampler_carrier_strengths], dim=0
                    )
                if sampler_rccp_groups is not None:
                    sampler_rccp_groups = [
                        *sampler_rccp_groups,
                        *sampler_rccp_groups,
                    ]
                if sampler_rccp_quantiles is not None:
                    sampler_rccp_quantiles = torch.cat(
                        [sampler_rccp_quantiles, sampler_rccp_quantiles], dim=0
                    )
                stochastic_pairing_factor = 2
            samples = _rectified_ddpm_batch(
                global_model=global_model,
                local_model=local_model,
                global_diffusion=global_diffusion,
                local_diffusion=local_diffusion,
                backgrounds=sampler_backgrounds,
                locals_x0=sampler_locals_x0,
                core_crops=sampler_core_crops,
                ring_crops=sampler_ring_crops,
                anatomy_rho_crops=sampler_anatomy_rho_crops,
                support_canvases=sampler_support_canvases,
                top_left=sampler_top_left,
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
            fp_critic=fp_critic,
            ascr_fp_critic_weight=float(
                getattr(args, "ascr_fp_critic_weight", 0.0)
            ),
            ascr_fp_critic_target_probability=float(
                getattr(args, "ascr_fp_critic_target_probability", 0.75)
            ),
            ascr_fp_critic_relative_margin=float(
                getattr(args, "ascr_fp_critic_relative_margin", 0.15)
            ),
            ascr_fp_critic_relative_weight=float(
                getattr(args, "ascr_fp_critic_relative_weight", 1.0)
            ),
            ascr_fp_critic_hard_negative_probability=getattr(
                args, "ascr_fp_critic_hard_negative_probability", None
            ),
            ascr_fp_critic_hard_negative_margin=float(
                getattr(args, "ascr_fp_critic_hard_negative_margin", 0.0)
            ),
            ascr_fp_critic_hard_negative_weight=float(
                getattr(args, "ascr_fp_critic_hard_negative_weight", 0.0)
            ),
            ascr_fp_critic_projection_step=float(
                getattr(args, "ascr_fp_critic_projection_step", 0.0)
            ),
            ascr_fp_critic_start_fraction=float(
                getattr(args, "ascr_fp_critic_start_fraction", 0.20)
            ),
            tail_gradient_controller=tail_gradient_controller,
            ascr_tail_gradient_weight=float(
                getattr(args, "ascr_tail_gradient_weight", 0.0)
            ),
            ascr_tail_gradient_projection_step=float(
                getattr(args, "ascr_tail_gradient_projection_step", 0.0)
            ),
            ascr_tail_gradient_start_fraction=float(
                getattr(args, "ascr_tail_gradient_start_fraction", 0.20)
            ),
            contrastive_encoder=contrastive_encoder,
            contrastive_positive_prototype=contrastive_positive_prototype,
            contrastive_negative_prototypes=contrastive_negative_prototypes,
            ascr_contrastive_weight=float(
                getattr(args, "ascr_contrastive_weight", 0.0)
            ),
            ascr_contrastive_margin=float(
                getattr(args, "ascr_contrastive_margin", 0.15)
            ),
            ascr_contrastive_positive_weight=float(
                getattr(args, "ascr_contrastive_positive_weight", 1.0)
            ),
            ascr_contrastive_negative_weight=float(
                getattr(args, "ascr_contrastive_negative_weight", 1.0)
            ),
            ascr_contrastive_projection_step=float(
                getattr(args, "ascr_contrastive_projection_step", 0.0)
            ),
            ascr_contrastive_start_fraction=float(
                getattr(args, "ascr_contrastive_start_fraction", 0.20)
            ),
            strc_predictor=strc_predictor,
            ascr_strc_guidance_scale=float(
                getattr(args, "ascr_strc_guidance_scale", 0.0)
            ),
            ascr_strc_start_fraction=float(
                getattr(args, "ascr_strc_start_fraction", 0.25)
            ),
            ascr_strc_end_fraction=float(
                getattr(args, "ascr_strc_end_fraction", 0.75)
            ),
            ascr_strc_gradient_clip=float(
                getattr(args, "ascr_strc_gradient_clip", 1.0)
            ),
            ascr_strc_support_only=bool(
                getattr(args, "ascr_strc_support_only", True)
            ),
            ascr_strc_metadata=sampler_strc_metadata,
            carrier_projection_enabled=carrier_projection_enabled,
            carrier_projection_mode=carrier_projection_mode,
            carrier_residual_strength=carrier_residual_strength,
            carrier_residual_strengths=sampler_carrier_strengths,
            rccp_mode=rccp_mode,
            rccp_groups=sampler_rccp_groups,
            rccp_reference_quantiles=sampler_rccp_quantiles,
            rccp_amplitude_min=rccp_amplitude_min,
            rccp_amplitude_max=rccp_amplitude_max,
            residual_transition_envelopes=sampler_transition_envelopes,
            residual_transition_source_indices=sampler_transition_source_indices,
            residual_transition_harmonic_operators=sampler_harmonic_operators,
            ascr_step_schedule=str(getattr(args, "ascr_step_schedule", "constant")),
            diagnostic_timesteps=trace_timesteps,
            strc_feature_timesteps=strc_feature_timesteps,
            diagnostic_rows=batch_trace_rows,
            continuation_diagnostic_enabled=continuation_diagnostic_enabled,
            continuation_probe_timesteps=continuation_probe_timesteps,
            continuation_probe_sets=continuation_probe_sets,
            continuation_probes_per_set=continuation_probes_per_set,
            continuation_probe_angle=continuation_probe_angle,
            continuation_probe_seed=continuation_probe_seed,
            continuation_probe_mode=continuation_probe_mode,
            continuation_repair_mode=continuation_repair_mode,
            continuation_repair_angles=continuation_repair_angles,
            continuation_repair_relative_improvement=continuation_repair_relative_improvement,
            continuation_repair_absolute_improvement=continuation_repair_absolute_improvement,
            continuation_transport_enabled=continuation_transport_enabled,
            continuation_transport_state_space=continuation_transport_state_space,
            continuation_transport_relative_tolerance=(
                continuation_transport_relative_tolerance
            ),
            continuation_transport_absolute_tolerance=(
                continuation_transport_absolute_tolerance
            ),
            continuation_transport_reverse_audit_enabled=(
                continuation_transport_reverse_audit_enabled
            ),
            coupling_mode=coupling_mode,
            stochastic_pairing_factor=stochastic_pairing_factor,
            )
            batch_rccp_summary_by_item = {
                int(row["batch_item"]): dict(row)
                for row in batch_trace_rows
                if row.get("trace_type") == "rccp_summary"
                and int(row["batch_item"]) < len(batch_records)
            }
            for diagnostic in batch_trace_rows:
                item = int(diagnostic["batch_item"])
                branch = "lesion_positive"
                if emit_counterfactual_twins and item >= len(batch_records):
                    item -= len(batch_records)
                    branch = "lesion_null"
                diagnostic["sample_id"] = str(
                    batch_records[item].get(
                        "sample_id", f"sample_{batch_records[item]['index']:05d}"
                    )
                )
                diagnostic["sample_index"] = int(batch_records[item]["index"])
                diagnostic["lesion_reference_id"] = str(
                    Path(batch_records[item]["local_path"]).resolve()
                )
                diagnostic["counterfactual_branch"] = branch
                rectification_trace_rows.append(diagnostic)
            if emit_counterfactual_twins:
                carrier_count = len(batch_records)
                positive_samples = samples[:carrier_count]
                null_samples = samples[carrier_count:]
                outside_difference = (
                    (positive_samples - null_samples).abs()
                    * (1.0 - support_canvases)
                )
                if not bool(torch.isfinite(outside_difference).all()):
                    raise RuntimeError(
                        "counterfactual twin identity check produced non-finite values"
                    )
                per_item_max = outside_difference.flatten(1).amax(dim=1)
                tolerance = float(
                    getattr(args, "counterfactual_identity_tolerance", 1e-6)
                )
                if bool((per_item_max > tolerance).any()):
                    failing = int(torch.argmax(per_item_max).item())
                    failing_id = batch_records[failing].get("sample_id", failing)
                    raise RuntimeError(
                        "counterfactual twin identity check failed for "
                        f"{failing_id}: outside_support_max_abs="
                        f"{float(per_item_max[failing]):.8g} > "
                        f"tolerance={tolerance:.8g}"
                    )
                counterfactual_pixels = _to_uint8(null_samples)
                pre_pixels = _to_uint8(positive_samples)
            else:
                per_item_max = torch.zeros(len(batch_records), device=device)
                counterfactual_pixels = None
                pre_pixels = _to_uint8(samples)
        elif args.injection_mode == "single_local_repaint":
            batch_rccp_summary_by_item = {}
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
            batch_rccp_summary_by_item = {}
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
            transition_envelope_path = transition_envelope_dir / filename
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
            transition_added_pixels = 0
            if residual_transition_mode == "margin_repaired_smootherstep_v1":
                original_support = support_canvas > 0
                final_image, transition_envelope, repaired_support = (
                    apply_margin_repaired_residual_envelope(
                        final_image,
                        row["background"],
                        hard_canvas,
                        support_canvas,
                        required_margin=residual_transition_margin,
                    )
                )
                transition_added_pixels = int(
                    np.count_nonzero(repaired_support & ~original_support)
                )
                support_canvas = repaired_support.astype(np.uint8) * 255
                save_gray(
                    transition_envelope_path,
                    np.rint(transition_envelope * 255.0).astype(np.uint8),
                )
            elif residual_transition_mode in {
                "trajectory_x0_smootherstep_v2",
                "trajectory_residual_extension_v3",
                "trajectory_harmonic_extension_v4",
                "trajectory_harmonic_quintic_v5",
            }:
                assert repaired_support_canvases_np is not None
                assert transition_envelopes_np is not None
                original_support = support_canvas > 0
                repaired_support = repaired_support_canvases_np[item] > 0
                transition_added_pixels = int(
                    np.count_nonzero(repaired_support & ~original_support)
                )
                support_canvas = repaired_support.astype(np.uint8) * 255
                transition_envelope = transition_envelopes_np[item]
                save_gray(
                    transition_envelope_path,
                    np.rint(transition_envelope * 255.0).astype(np.uint8),
                )
            save_gray(image_path, final_image)
            save_gray(mask_path, hard_canvas)
            save_gray(support_path, support_canvas)
            save_gray(alpha_path, alpha_canvas)
            save_gray(ring_path, ring_canvas)
            save_gray(injection_ring_path, injection_ring_canvas)
            save_gray(anatomy_rho_path, anatomy_rho_canvas)
            if emit_counterfactual_twins:
                assert counterfactual_pixels is not None
                counterfactual_path = counterfactual_dir / filename
                save_gray(counterfactual_path, counterfactual_pixels[item, 0])
                counterfactual_rows.append(
                    {
                        "sample_id": f"{sample_id}__null",
                        "positive_sample_id": sample_id,
                        "pair_id": _pair_id(
                            Path(row["background_path"]), sample_id
                        ),
                        "image_path": str(counterfactual_path.resolve()),
                        "background_path": str(
                            Path(row["background_path"]).resolve()
                        ),
                        "top": top,
                        "left": left,
                        "patch_size": size,
                        "label": 0,
                        "branch": "lesion_null",
                        "seed": args.seed,
                        "ascr_config_hash": ascr_config_hash,
                        "outside_support_max_abs": float(per_item_max[item]),
                        "identity_tolerance": float(
                            getattr(
                                args, "counterfactual_identity_tolerance", 1e-6
                            )
                        ),
                        "image_sha256": file_sha256(counterfactual_path),
                        "background_sha256": file_sha256(
                            Path(row["background_path"])
                        ),
                    }
                )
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
                    "residual_transition_envelope_path": (
                        str(transition_envelope_path.resolve())
                        if residual_transition_mode != "none"
                        else ""
                    ),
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
                    "carrier_projection_enabled": int(carrier_projection_enabled),
                    "carrier_projection_mode": carrier_projection_mode,
                    "carrier_residual_strength": batch_carrier_strength_values[item],
                    "carrier_projection_strength_manifest": (
                        str(carrier_strength_manifest.resolve())
                        if carrier_strength_manifest is not None
                        else ""
                    ),
                    "carrier_projection_strength_column": carrier_strength_column,
                    "rccp_mode": rccp_mode,
                    "rccp_reference_bank": (
                        str(rccp_reference_bank_path.resolve())
                        if rccp_reference_bank_path is not None
                        else ""
                    ),
                    "rccp_group_key": str(row.get("rccp_group_key", "")),
                    "rccp_reference_quantile": (
                        min(
                            max(
                                float(batch_carrier_strength_values[item]),
                                rccp_quantile_min,
                            ),
                            rccp_quantile_max,
                        )
                        if rccp_mode != "off"
                        else ""
                    ),
                    "rccp_amplitude_min": rccp_amplitude_min,
                    "rccp_amplitude_max": rccp_amplitude_max,
                    "rccp_rho_perp_mean": batch_rccp_summary_by_item.get(
                        item, {}
                    ).get("rccp_rho_perp_mean", ""),
                    "rccp_output_norm_mean": batch_rccp_summary_by_item.get(
                        item, {}
                    ).get("rccp_output_norm_mean", ""),
                    "ascr_residual_transition_mode": residual_transition_mode,
                    "ascr_residual_transition_margin": residual_transition_margin,
                    "ascr_residual_transition_added_pixels": transition_added_pixels,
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
                    "ascr_fp_critic_weight": float(
                        getattr(args, "ascr_fp_critic_weight", 0.0)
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
    counterfactual_manifest_path = output_dir / "counterfactual_manifest.csv"
    if counterfactual_rows:
        with counterfactual_manifest_path.open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(counterfactual_rows[0])
            )
            writer.writeheader()
            writer.writerows(counterfactual_rows)
    _write_grid(image_paths, output_dir / "grid.png")
    trace_path = output_dir / "rectification_trace.csv"
    if rectification_trace_rows:
        pd.DataFrame(rectification_trace_rows).to_csv(trace_path, index=False)
    continuation_trace_path = output_dir / "continuation_diagnostic.csv"
    continuation_trace_rows = [
        row
        for row in rectification_trace_rows
        if str(row.get("trace_type", "")).startswith("continuation_")
    ]
    if continuation_trace_rows:
        pd.DataFrame(continuation_trace_rows).to_csv(
            continuation_trace_path,
            index=False,
        )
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
        "emit_counterfactual_twins": emit_counterfactual_twins,
        "counterfactual_manifest": (
            str(counterfactual_manifest_path.resolve())
            if counterfactual_rows
            else None
        ),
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
        "ascr_strc_export_features": int(
            bool(getattr(args, "ascr_strc_export_features", False))
        ),
        "ascr_strc_feature_timesteps": (
            list(STRC_MIDDLE_TRACE_TIMESTEPS)
            if bool(getattr(args, "ascr_strc_export_features", False))
            else []
        ),
        "carrier_projection_enabled": int(carrier_projection_enabled),
        "carrier_projection_mode": carrier_projection_mode,
        "carrier_residual_strength": carrier_residual_strength,
        "carrier_projection_strength_manifest": (
            str(carrier_strength_manifest.resolve())
            if carrier_strength_manifest is not None
            else None
        ),
        "carrier_projection_strength_column": carrier_strength_column,
        "rccp_mode": rccp_mode,
        "rccp_reference_bank": (
            str(rccp_reference_bank_path.resolve())
            if rccp_reference_bank_path is not None
            else None
        ),
        "rccp_amplitude_min": rccp_amplitude_min,
        "rccp_amplitude_max": rccp_amplitude_max,
        "rccp_quantile_min": rccp_quantile_min,
        "rccp_quantile_max": rccp_quantile_max,
        "continuation_diagnostic_enabled": int(continuation_diagnostic_enabled),
        "continuation_probe_timesteps": sorted(continuation_probe_timesteps),
        "continuation_probe_sets": continuation_probe_sets,
        "continuation_probes_per_set": continuation_probes_per_set,
        "continuation_probe_angle": continuation_probe_angle,
        "continuation_probe_seed": continuation_probe_seed,
        "continuation_probe_mode": continuation_probe_mode,
        "continuation_repair_mode": continuation_repair_mode,
        "continuation_repair_angles": list(continuation_repair_angles),
        "continuation_repair_relative_improvement": continuation_repair_relative_improvement,
        "continuation_repair_absolute_improvement": continuation_repair_absolute_improvement,
        "continuation_transport_enabled": continuation_transport_enabled,
        "continuation_transport_state_space": continuation_transport_state_space,
        "continuation_transport_relative_tolerance": (
            continuation_transport_relative_tolerance
        ),
        "continuation_transport_absolute_tolerance": (
            continuation_transport_absolute_tolerance
        ),
        "continuation_transport_reverse_audit_enabled": (
            continuation_transport_reverse_audit_enabled
        ),
        "continuation_diagnostic": (
            str(continuation_trace_path.resolve())
            if continuation_trace_rows
            else None
        ),
        "ascr_residual_transition_mode": residual_transition_mode,
        "ascr_residual_transition_margin": residual_transition_margin,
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
        "ascr_fp_critic_checkpoint": (
            str(Path(fp_critic_checkpoint).resolve())
            if fp_critic_checkpoint is not None else None
        ),
        "ascr_fp_critic_metadata": fp_critic_metadata,
        "ascr_fp_critic_weight": float(
            getattr(args, "ascr_fp_critic_weight", 0.0)
        ),
        "ascr_fp_critic_target_probability": float(
            getattr(args, "ascr_fp_critic_target_probability", 0.75)
        ),
        "ascr_fp_critic_relative_margin": float(
            getattr(args, "ascr_fp_critic_relative_margin", 0.15)
        ),
        "ascr_fp_critic_relative_weight": float(
            getattr(args, "ascr_fp_critic_relative_weight", 1.0)
        ),
        "ascr_fp_critic_hard_negative_probability": getattr(
            args, "ascr_fp_critic_hard_negative_probability", None
        ),
        "ascr_fp_critic_hard_negative_margin": float(
            getattr(args, "ascr_fp_critic_hard_negative_margin", 0.0)
        ),
        "ascr_fp_critic_hard_negative_weight": float(
            getattr(args, "ascr_fp_critic_hard_negative_weight", 0.0)
        ),
        "ascr_fp_critic_projection_step": float(
            getattr(args, "ascr_fp_critic_projection_step", 0.0)
        ),
        "ascr_fp_critic_start_fraction": float(
            getattr(args, "ascr_fp_critic_start_fraction", 0.20)
        ),
        "ascr_tail_gradient_controller_checkpoint": (
            str(tail_gradient_checkpoint.resolve())
            if tail_gradient_checkpoint is not None else None
        ),
        "ascr_tail_gradient_controller_checkpoint_sha256": (
            tail_gradient_checkpoint_sha256
        ),
        "ascr_tail_gradient_controller_metadata": tail_gradient_metadata,
        "ascr_tail_gradient_weight": float(
            getattr(args, "ascr_tail_gradient_weight", 0.0)
        ),
        "ascr_tail_gradient_projection_step": float(
            getattr(args, "ascr_tail_gradient_projection_step", 0.0)
        ),
        "ascr_tail_gradient_start_fraction": float(
            getattr(args, "ascr_tail_gradient_start_fraction", 0.20)
        ),
        "ascr_contrastive_checkpoint": (
            str(Path(contrastive_checkpoint).resolve())
            if contrastive_checkpoint is not None else None
        ),
        "ascr_contrastive_metadata": contrastive_metadata,
        "ascr_contrastive_weight": float(
            getattr(args, "ascr_contrastive_weight", 0.0)
        ),
        "ascr_contrastive_margin": float(
            getattr(args, "ascr_contrastive_margin", 0.15)
        ),
        "ascr_contrastive_positive_weight": float(
            getattr(args, "ascr_contrastive_positive_weight", 1.0)
        ),
        "ascr_contrastive_negative_weight": float(
            getattr(args, "ascr_contrastive_negative_weight", 1.0)
        ),
        "ascr_contrastive_projection_step": float(
            getattr(args, "ascr_contrastive_projection_step", 0.0)
        ),
        "ascr_contrastive_start_fraction": float(
            getattr(args, "ascr_contrastive_start_fraction", 0.20)
        ),
        "ascr_strc_checkpoint": (
            str(Path(strc_checkpoint).resolve())
            if strc_checkpoint is not None else None
        ),
        "ascr_strc_checkpoint_metadata": strc_metadata,
        "ascr_strc_checkpoint_sha256": strc_checkpoint_sha256,
        "ascr_strc_guidance_space": "epsilon_from_xt_gradient",
        "ascr_strc_generation_metadata_fields": list(
            STRC_GENERATION_METADATA_FIELDS
        ),
        "ascr_strc_guidance_scale": float(
            getattr(args, "ascr_strc_guidance_scale", 0.0)
        ),
        "ascr_strc_start_fraction": float(
            getattr(args, "ascr_strc_start_fraction", 0.25)
        ),
        "ascr_strc_end_fraction": float(
            getattr(args, "ascr_strc_end_fraction", 0.75)
        ),
        "ascr_strc_gradient_clip": float(
            getattr(args, "ascr_strc_gradient_clip", 1.0)
        ),
        "ascr_strc_support_only": int(
            bool(getattr(args, "ascr_strc_support_only", True))
        ),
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
        "--emit-counterfactual-twins",
        action="store_true",
        help=(
            "Emit a lesion-null ASCR branch with the same carrier and stochastic "
            "trajectory as each positive sample."
        ),
    )
    parser.add_argument(
        "--counterfactual-identity-tolerance", type=float, default=1e-6
    )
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
    parser.add_argument("--carrier-projection-enabled", action="store_true")
    parser.add_argument(
        "--carrier-projection-mode",
        choices=("real_reference_conditional_distribution",),
        default="real_reference_conditional_distribution",
    )
    parser.add_argument("--carrier-residual-strength", type=float, default=1.0)
    parser.add_argument(
        "--rccp-mode",
        choices=tuple(sorted(RCCP_MODES)),
        default="off",
    )
    parser.add_argument("--rccp-reference-bank", type=Path)
    parser.add_argument("--rccp-amplitude-min", type=float, default=0.8)
    parser.add_argument("--rccp-amplitude-max", type=float, default=1.2)
    parser.add_argument("--rccp-quantile-min", type=float, default=0.05)
    parser.add_argument("--rccp-quantile-max", type=float, default=0.95)
    parser.add_argument("--continuation-diagnostic-enabled", action="store_true")
    parser.add_argument(
        "--continuation-probe-timestep",
        dest="continuation_probe_timesteps",
        type=int,
        action="append",
        default=[],
    )
    parser.add_argument("--continuation-probe-sets", type=int, default=2)
    parser.add_argument("--continuation-probes-per-set", type=int, default=4)
    parser.add_argument("--continuation-probe-angle", type=float, default=0.05)
    parser.add_argument("--continuation-probe-seed", type=int, default=3101)
    parser.add_argument(
        "--continuation-probe-mode",
        choices=("random_sets", "full_basis"),
        default="random_sets",
    )
    parser.add_argument(
        "--continuation-repair-mode",
        choices=("off", "local_only", "global_only", "joint_pareto"),
        default="off",
    )
    parser.add_argument(
        "--continuation-repair-angle",
        dest="continuation_repair_angles",
        type=float,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--continuation-repair-relative-improvement", type=float, default=1e-3
    )
    parser.add_argument(
        "--continuation-repair-absolute-improvement", type=float, default=1e-12
    )
    parser.add_argument("--continuation-transport-enabled", action="store_true")
    parser.add_argument(
        "--continuation-transport-state-space",
        choices=(
            "pre_calibration_target",
            "post_calibration_integrated_tangent",
            "post_calibration_feedback_tangent",
        ),
        default="pre_calibration_target",
    )
    parser.add_argument(
        "--continuation-transport-relative-tolerance", type=float, default=1e-4
    )
    parser.add_argument(
        "--continuation-transport-absolute-tolerance", type=float, default=1e-12
    )
    parser.add_argument(
        "--continuation-transport-reverse-audit-enabled", action="store_true"
    )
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
    parser.add_argument("--ascr-fp-critic-checkpoint", type=Path)
    parser.add_argument("--ascr-fp-critic-weight", type=float, default=0.0)
    parser.add_argument(
        "--ascr-fp-critic-target-probability", type=float, default=0.75
    )
    parser.add_argument("--ascr-fp-critic-relative-margin", type=float, default=0.15)
    parser.add_argument("--ascr-fp-critic-relative-weight", type=float, default=1.0)
    parser.add_argument("--ascr-fp-critic-hard-negative-probability", type=float)
    parser.add_argument("--ascr-fp-critic-hard-negative-margin", type=float, default=0.0)
    parser.add_argument("--ascr-fp-critic-hard-negative-weight", type=float, default=0.0)
    parser.add_argument("--ascr-fp-critic-projection-step", type=float, default=0.0)
    parser.add_argument("--ascr-fp-critic-start-fraction", type=float, default=0.20)
    parser.add_argument("--ascr-tail-gradient-controller-checkpoint", type=Path)
    parser.add_argument("--ascr-tail-gradient-weight", type=float, default=0.0)
    parser.add_argument(
        "--ascr-tail-gradient-projection-step", type=float, default=0.0
    )
    parser.add_argument(
        "--ascr-tail-gradient-start-fraction", type=float, default=0.20
    )
    parser.add_argument("--ascr-contrastive-checkpoint", type=Path)
    parser.add_argument("--ascr-contrastive-weight", type=float, default=0.0)
    parser.add_argument("--ascr-contrastive-margin", type=float, default=0.15)
    parser.add_argument("--ascr-contrastive-positive-weight", type=float, default=1.0)
    parser.add_argument("--ascr-contrastive-negative-weight", type=float, default=1.0)
    parser.add_argument("--ascr-contrastive-projection-step", type=float, default=0.0)
    parser.add_argument("--ascr-contrastive-start-fraction", type=float, default=0.20)
    parser.add_argument("--ascr-strc-checkpoint", type=Path)
    parser.add_argument(
        "--ascr-strc-export-features",
        action="store_true",
        help=(
            "Record pooled middle-trajectory features and locked generation "
            "metadata without enabling STRC guidance."
        ),
    )
    parser.add_argument("--ascr-strc-guidance-scale", type=float, default=0.0)
    parser.add_argument("--ascr-strc-start-fraction", type=float, default=0.25)
    parser.add_argument("--ascr-strc-end-fraction", type=float, default=0.75)
    parser.add_argument("--ascr-strc-gradient-clip", type=float, default=1.0)
    parser.add_argument(
        "--ascr-strc-support-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Project STRC x0 guidance onto the locked lesion support.",
    )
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
