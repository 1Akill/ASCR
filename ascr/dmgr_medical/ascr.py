"""ASCR score-level rectification and trajectory sampling."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dmgr_medical.fp_critic import fp_critic_dual_margin_loss
from dmgr_medical.contrastive_critic import prototype_repulsion_loss
from dmgr_medical.strc import (
    STRC_GENERATION_METADATA_FIELDS,
    apply_strc_epsilon_guidance,
    strc_step_active,
)
from dmgr_medical.rccp import RCCPGroup, RCCP_MODES, project_rccp_residual
from dmgr_medical.continuation_diagnostic import (
    complete_tangent_basis,
    feasibility_feedback_phase,
    geodesic_pair,
    masked_mse_per_item,
    probe_gradient_summary,
    tangent_probe,
    transport_along_tangent,
    transport_toward_direction,
)


def _soft_ring(core: np.ndarray, support: np.ndarray, width: int) -> np.ndarray:
    """Build a soft lesion boundary ring outside the hard lesion core."""
    if width <= 0 or not core.any():
        return np.zeros(core.shape, dtype=np.float32)
    kernel = np.ones((width * 2 + 1, width * 2 + 1), dtype=np.uint8)
    outer = cv2.dilate(core.astype(np.uint8), kernel) > 0
    ring = outer & support & ~core
    if not ring.any():
        return np.zeros(core.shape, dtype=np.float32)
    dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
    weights = 1.0 - np.clip((dist - 1.0) / max(float(width), 1.0), 0.0, 1.0)
    return (weights * ring.astype(np.float32)).astype(np.float32)


def _boundary_ring(mask: np.ndarray, width: int) -> np.ndarray:
    """Build the same support-boundary ring used by composite evaluation."""
    if width <= 0 or not mask.any():
        return np.zeros(mask.shape, dtype=np.float32)
    kernel = np.ones((width * 2 + 1, width * 2 + 1), dtype=np.uint8)
    binary = mask.astype(np.uint8)
    dilated = cv2.dilate(binary, kernel) > 0
    eroded = cv2.erode(binary, kernel) > 0
    return (dilated & ~eroded).astype(np.float32)


def _lambda_factor(
    timestep: int,
    total_steps: int,
    *,
    lambda_min: float,
    lambda_max: float,
    lambda_power: float,
    lambda_schedule: str,
    lambda_switch_frac: float,
) -> float:
    if total_steps <= 1:
        return lambda_max
    progress = 1.0 - float(timestep) / float(total_steps - 1)
    if lambda_schedule == "power":
        return float(lambda_max * (progress**lambda_power))
    if lambda_schedule == "constant":
        return float(lambda_max)
    if lambda_schedule == "late":
        return float(lambda_min if progress < lambda_switch_frac else lambda_max)
    if lambda_schedule == "cosine":
        ramp = 0.5 - 0.5 * math.cos(math.pi * progress)
        return float(lambda_min + (lambda_max - lambda_min) * ramp)
    raise ValueError(f"Unsupported lambda schedule: {lambda_schedule}")


def _rectification_step_size(
    base_step_size: float,
    timestep: int,
    total_steps: int,
    *,
    schedule: str,
    lambda_switch_frac: float,
) -> float:
    """Return the rectification update size without changing the guide schedule."""
    if schedule == "constant":
        return float(base_step_size)
    if schedule == "late_linear_decay":
        active_steps = max(int(math.ceil((1.0 - lambda_switch_frac) * total_steps)), 1)
        return float(base_step_size) * min(max((timestep + 1) / active_steps, 0.0), 1.0)
    raise ValueError(f"Unsupported rectification step schedule: {schedule}")


def _rectification_time_confidence(
    timestep: int,
    total_steps: int,
    *,
    schedule: str,
    start_frac: float,
    full_frac: float,
    floor: float,
) -> float:
    """Gate rectification as the predicted x0 becomes more reliable."""
    floor_value = min(max(float(floor), 0.0), 1.0)
    if schedule == "constant" or total_steps <= 1:
        return 1.0
    if schedule != "late_cosine":
        raise ValueError(f"Unsupported rectification confidence schedule: {schedule}")
    start = min(max(float(start_frac), 0.0), 1.0)
    full = min(max(float(full_frac), 0.0), 1.0)
    if full <= start:
        raise ValueError("rectification confidence full_frac must exceed start_frac")
    progress = 1.0 - float(timestep) / float(total_steps - 1)
    unit = min(max((progress - start) / (full - start), 0.0), 1.0)
    ramp = 0.5 - 0.5 * math.cos(math.pi * unit)
    return float(floor_value + (1.0 - floor_value) * ramp)


def _rectification_agreement_confidence(
    global_crop: torch.Tensor,
    local_pred: torch.Tensor,
    guide_mask: torch.Tensor,
    *,
    threshold: float,
    floor: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a bounded Global–Local high-frequency agreement confidence."""
    guide = (guide_mask > eps).to(dtype=global_crop.dtype)
    global_vector = (_high_pass(global_crop) * guide).flatten()
    local_vector = (_high_pass(local_pred) * guide).flatten()
    denominator = (
        torch.linalg.vector_norm(global_vector)
        * torch.linalg.vector_norm(local_vector)
    )
    floor_value = min(max(float(floor), 0.0), 1.0)
    if float(denominator.detach().cpu()) <= eps:
        agreement = torch.zeros((), device=global_crop.device, dtype=global_crop.dtype)
        confidence = torch.full_like(agreement, floor_value)
        return confidence, agreement
    agreement = torch.dot(global_vector, local_vector) / denominator.clamp_min(eps)
    threshold_value = min(max(float(threshold), -1.0), 1.0 - eps)
    unit = ((agreement - threshold_value) / (1.0 - threshold_value)).clamp(0.0, 1.0)
    confidence = floor_value + (1.0 - floor_value) * unit
    return confidence, agreement


def _high_pass(tensor: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    padding = kernel_size // 2
    low = F.avg_pool2d(
        tensor,
        kernel_size=kernel_size,
        stride=1,
        padding=padding,
        count_include_pad=False,
    )
    return tensor - low


def _ascr_dilate_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    binary = (mask > 0).to(dtype=mask.dtype)
    if radius <= 0:
        return binary
    kernel_size = int(radius) * 2 + 1
    return F.max_pool2d(binary, kernel_size=kernel_size, stride=1, padding=int(radius))


def _ascr_erode_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    binary = (mask > 0).to(dtype=mask.dtype)
    if radius <= 0:
        return binary
    kernel_size = int(radius) * 2 + 1
    return -F.max_pool2d(-binary, kernel_size=kernel_size, stride=1, padding=int(radius))


def _ascr_core_boundary_regions(
    core_mask: torch.Tensor,
    *,
    core_erode: int,
    boundary_guard_width: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    binary_core = (core_mask > eps).to(dtype=core_mask.dtype)
    eroded = _ascr_erode_mask(binary_core, int(core_erode))
    if float(eroded.sum().detach().cpu()) <= eps:
        target_binary = binary_core
    else:
        target_binary = eroded
    target_core = core_mask * target_binary
    dilated = _ascr_dilate_mask(binary_core, int(boundary_guard_width))
    if int(boundary_guard_width) > 0:
        inner = _ascr_erode_mask(binary_core, 1)
    else:
        inner = binary_core
    boundary_guard = (dilated - inner).clamp(0.0, 1.0)
    return target_core, boundary_guard


def _ascr_soft_update_mask(
    core_mask: torch.Tensor,
    *,
    width: int,
    floor: float,
    power: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    binary_core = (core_mask > eps).to(dtype=core_mask.dtype)
    if int(width) <= 0 or float(floor) >= 1.0:
        return binary_core
    if float(binary_core.sum().detach().cpu()) <= eps:
        return torch.zeros_like(binary_core)

    levels = torch.zeros_like(binary_core)
    for radius in range(1, int(width) + 1):
        levels = levels + _ascr_erode_mask(binary_core, radius)

    max_level = levels.amax(dim=(2, 3), keepdim=True)
    if float(max_level.max().detach().cpu()) <= eps:
        return binary_core

    floor_value = min(max(float(floor), 0.0), 1.0)
    power_value = max(float(power), eps)
    normalized = (levels / max_level.clamp_min(eps)).clamp(0.0, 1.0)
    weights = floor_value + (1.0 - floor_value) * (normalized**power_value)
    return (weights * binary_core).clamp(0.0, 1.0)


def _ascr_boundary_blend_mask(
    core_mask: torch.Tensor,
    boundary_mask: torch.Tensor,
    *,
    blend_weight: float,
    distance_width: int = 0,
    distance_power: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    weight = min(max(float(blend_weight), 0.0), 1.0)
    if weight <= 0:
        return torch.zeros_like(core_mask)
    boundary = (boundary_mask > eps).to(dtype=core_mask.dtype)
    if int(distance_width) <= 0:
        return (boundary * weight).clamp(0.0, 1.0)

    binary_core = (core_mask > eps).to(dtype=core_mask.dtype)
    if float(binary_core.sum().detach().cpu()) <= eps:
        return boundary

    width = max(int(distance_width), 1)
    survival = torch.zeros_like(binary_core)
    for radius in range(1, width + 1):
        survival = survival + _ascr_erode_mask(binary_core, radius)

    distance_fraction = (survival / float(width)).clamp(0.0, 1.0)
    power_value = max(float(distance_power), eps)
    core_blend = weight * ((1.0 - distance_fraction).clamp(0.0, 1.0) ** power_value)
    core_blend = core_blend * binary_core
    outer_guard = boundary * (1.0 - binary_core)
    return torch.maximum(core_blend, outer_guard).clamp(0.0, 1.0)


def _ascr_effective_topk_fraction(
    lesion_area: float,
    *,
    base_fraction: float,
    adaptive: bool,
    small_area_threshold: float,
    large_area_threshold: float,
    small_fraction: float,
    medium_fraction: float,
    large_fraction: float,
) -> float:
    if not bool(adaptive):
        return float(base_fraction)
    area = float(lesion_area)
    if area < float(small_area_threshold):
        return float(small_fraction)
    if area < float(large_area_threshold):
        return float(medium_fraction)
    return float(large_fraction)


def _ascr_boundary_trajectory_lock_canvas(
    core_crops: torch.Tensor,
    *,
    top_left: list[tuple[int, int]],
    canvas_shape: torch.Size,
    width: int,
    weight: float,
    distance_width: int = 0,
    distance_power: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    lock_weight = min(max(float(weight), 0.0), 1.0)
    if int(width) <= 0 or lock_weight <= 0:
        return torch.zeros(canvas_shape, device=core_crops.device, dtype=core_crops.dtype)

    canvas = torch.zeros(canvas_shape, device=core_crops.device, dtype=core_crops.dtype)
    for item, (top, left) in enumerate(top_left):
        patch_size = core_crops.shape[-1]
        bottom = top + patch_size
        right = left + patch_size
        core = (core_crops[item : item + 1] > 0).to(dtype=core_crops.dtype)
        dilated = _ascr_dilate_mask(core, int(width))
        outer_guard = (dilated - core).clamp(0.0, 1.0) * lock_weight
        if int(distance_width) > 0 and float(core.sum().detach().cpu()) > eps:
            blend = _ascr_boundary_blend_mask(
                core,
                torch.zeros_like(core),
                blend_weight=lock_weight,
                distance_width=int(distance_width),
                distance_power=float(distance_power),
                eps=eps,
            )
            lock_crop = torch.maximum(outer_guard, blend)
        else:
            lock_crop = outer_guard
        canvas[item : item + 1, :, top:bottom, left:right] = torch.maximum(
            canvas[item : item + 1, :, top:bottom, left:right],
            lock_crop,
        )
    return canvas.clamp(0.0, 1.0)


def _ascr_topk_params(
    active_count: int,
    *,
    topk_fraction: float,
    topk_min_pixels: int,
    topk_max_pixels: int,
) -> int:
    if active_count <= 0:
        return 0
    k = int(math.ceil(active_count * max(float(topk_fraction), 0.0)))
    k = max(int(topk_min_pixels), k)
    k = min(int(topk_max_pixels), k, active_count)
    return max(k, 0)


def _ascr_soft_topk_weights(
    response: torch.Tensor,
    guide: torch.Tensor,
    *,
    topk_fraction: float,
    topk_min_pixels: int,
    topk_max_pixels: int,
    temperature: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    active = guide > eps
    if int(active.sum().item()) == 0:
        zeros = torch.zeros_like(response)
        return zeros, torch.zeros((1, 1, 1, 1), device=response.device, dtype=response.dtype)
    positive_mask = active & (response.detach() > eps)
    if int(positive_mask.sum().item()) == 0:
        zeros = torch.zeros_like(response)
        return zeros, torch.zeros((1, 1, 1, 1), device=response.device, dtype=response.dtype)
    active_values = response.detach()[positive_mask]
    k = _ascr_topk_params(
        int(active_values.numel()),
        topk_fraction=topk_fraction,
        topk_min_pixels=topk_min_pixels,
        topk_max_pixels=topk_max_pixels,
    )
    if k <= 0:
        zeros = torch.zeros_like(response)
        return zeros, torch.zeros((1, 1, 1, 1), device=response.device, dtype=response.dtype)
    if active_values.numel() <= k:
        threshold_value = active_values.min()
    else:
        threshold_value = torch.topk(active_values, k).values[-1]
    threshold = threshold_value.view(1, 1, 1, 1)
    temp = max(float(temperature), eps)
    weights = (
        torch.sigmoid((response - threshold) / temp)
        * guide
        * positive_mask.to(dtype=response.dtype)
    )
    return weights, threshold


def _ascr_connected_component_guides(
    component_mask: torch.Tensor,
    guide: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> list[torch.Tensor]:
    """Split a single lesion core into independently weighted 8-connected guides."""
    if component_mask.shape != guide.shape or component_mask.ndim != 4:
        raise ValueError("component_mask and guide must be matching NCHW tensors")
    if component_mask.shape[0] != 1 or component_mask.shape[1] != 1:
        raise ValueError("component-wise rectification expects one single-channel crop")
    binary = (
        component_mask.detach()[0, 0].gt(eps).to(dtype=torch.uint8).cpu().numpy()
    )
    count, labels = cv2.connectedComponents(binary, connectivity=8)
    components: list[torch.Tensor] = []
    for label in range(1, count):
        region = torch.from_numpy(labels == label).to(
            device=guide.device, dtype=guide.dtype
        )[None, None]
        component_guide = guide * region
        if float(component_guide.sum().detach().cpu()) > eps:
            components.append(component_guide)
    return components


def _ascr_positive_response(
    tensor: torch.Tensor,
    beta: float = 20.0,
) -> torch.Tensor:
    beta_value = float(beta)
    return F.softplus(tensor * beta_value) / beta_value - math.log(2.0) / beta_value


def _ascr_score_rectify(
    global_crop: torch.Tensor,
    local_pred: torch.Tensor,
    guide_mask: torch.Tensor,
    core_mask: torch.Tensor,
    *,
    step_size: float,
    hf_weight: float,
    sparse_boost: float,
    dc_weight: float,
    x0_target_weight: float = 0.0,
    calibrated_x0_weight: float = 0.0,
    contrast_weight: float = 0.0,
    contrast_target: float | None = None,
    contrast_conditioning_weight: float = 0.0,
    contrast_conditioning_min: float | None = None,
    contrast_conditioning_max: float | None = None,
    boundary_preserve_weight: float = 0.0,
    core_erode: int = 0,
    boundary_guard_width: int = 0,
    boundary_blend: float = 0.0,
    boundary_blend_distance_width: int = 0,
    boundary_blend_distance_power: float = 1.0,
    soft_update_width: int = 0,
    soft_update_floor: float = 1.0,
    soft_update_power: float = 1.0,
    edge_preserve_weight: float = 0.0,
    edge_laplacian_weight: float = 0.0,
    dark_halo_weight: float = 0.0,
    dark_halo_margin: float = 0.0,
    fp_critic: torch.nn.Module | None = None,
    fp_critic_weight: float = 0.0,
    fp_critic_target_probability: float = 0.75,
    fp_critic_relative_margin: float = 0.15,
    fp_critic_relative_weight: float = 1.0,
    fp_critic_hard_negative_probability: float | None = None,
    fp_critic_hard_negative_margin: float = 0.0,
    fp_critic_hard_negative_weight: float = 0.0,
    fp_critic_projection_step: float = 0.0,
    tail_gradient_controller: torch.nn.Module | None = None,
    tail_gradient_carrier: torch.Tensor | None = None,
    tail_gradient_weight: float = 0.0,
    tail_gradient_projection_step: float = 0.0,
    contrastive_encoder: torch.nn.Module | None = None,
    contrastive_positive_prototype: torch.Tensor | None = None,
    contrastive_negative_prototypes: torch.Tensor | None = None,
    contrastive_weight: float = 0.0,
    contrastive_margin: float = 0.15,
    contrastive_positive_weight: float = 1.0,
    contrastive_negative_weight: float = 1.0,
    contrastive_projection_step: float = 0.0,
    topk_fraction: float = 0.05,
    topk_min_pixels: int = 8,
    topk_max_pixels: int = 64,
    topk_temperature: float = 0.05,
    adaptive_topk: bool = False,
    componentwise_topk: bool = False,
    component_coverage_weight: float = 0.0,
    missing_component_weight: float = 0.0,
    missing_component_floor: float = 0.6,
    topk_small_area_threshold: float = 100.0,
    topk_large_area_threshold: float = 400.0,
    topk_small_fraction: float = 0.10,
    topk_medium_fraction: float = 0.05,
    topk_large_fraction: float = 0.03,
    count_weight: float = 0.25,
    trust_region_enabled: bool = False,
    trust_region_scale_mode: str = "quantile",
    trust_region_scale_quantile: float = 0.75,
    trust_region_scale_floor: float = 0.05,
    trust_region_mean_cap: float = 0.20,
    trust_region_max_cap: float = 0.35,
    time_confidence: float = 1.0,
    agreement_threshold: float = 0.0,
    agreement_floor: float = 0.25,
    diagnostics: dict[str, float] | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    if step_size <= 0:
        return global_crop
    if float(guide_mask.max().detach().cpu()) <= eps:
        return global_crop

    with torch.inference_mode(False), torch.enable_grad():
        local_target = local_pred.detach().clone()
        guide = guide_mask.detach().clone()
        core = core_mask.detach().clone()
        target_core, boundary_guard = _ascr_core_boundary_regions(
            core,
            core_erode=int(core_erode),
            boundary_guard_width=int(boundary_guard_width),
            eps=eps,
        )
        target_guide = guide * (target_core > eps).to(dtype=guide.dtype)
        core_binary = (core > eps).to(dtype=core.dtype)
        inner_boundary_guard = boundary_guard * core_binary
        active = ((target_guide + inner_boundary_guard) > eps)
        effective_topk_fraction = _ascr_effective_topk_fraction(
            float((target_core > eps).sum().detach().cpu()),
            base_fraction=float(topk_fraction),
            adaptive=bool(adaptive_topk),
            small_area_threshold=float(topk_small_area_threshold),
            large_area_threshold=float(topk_large_area_threshold),
            small_fraction=float(topk_small_fraction),
            medium_fraction=float(topk_medium_fraction),
            large_fraction=float(topk_large_fraction),
        )

        original = global_crop.detach().clone()
        guided = global_crop.detach().clone().requires_grad_(True)

        local_hf = _high_pass(local_target)
        guided_hf = _high_pass(guided)
        guided_response = _ascr_positive_response(guided_hf) * target_guide
        local_response = _ascr_positive_response(local_hf) * target_guide
        if float(local_response.amax().detach().cpu()) <= eps:
            hf_loss = torch.zeros((), device=guided.device, dtype=guided.dtype)
            count_loss = torch.zeros((), device=guided.device, dtype=guided.dtype)
            x0_target_loss = torch.zeros((), device=guided.device, dtype=guided.dtype)
            component_coverage_loss = torch.zeros(
                (), device=guided.device, dtype=guided.dtype
            )
            missing_component_loss = torch.zeros(
                (), device=guided.device, dtype=guided.dtype
            )
        else:
            component_terms: list[tuple[torch.Tensor, torch.Tensor]] = []
            if bool(componentwise_topk):
                component_guides = _ascr_connected_component_guides(
                    target_core, target_guide, eps=eps
                )
                sparse_weight = torch.zeros_like(local_response)
                for component_guide in component_guides:
                    component_area = float(
                        (component_guide > eps).sum().detach().cpu()
                    )
                    component_fraction = _ascr_effective_topk_fraction(
                        component_area,
                        base_fraction=float(topk_fraction),
                        adaptive=bool(adaptive_topk),
                        small_area_threshold=float(topk_small_area_threshold),
                        large_area_threshold=float(topk_large_area_threshold),
                        small_fraction=float(topk_small_fraction),
                        medium_fraction=float(topk_medium_fraction),
                        large_fraction=float(topk_large_fraction),
                    )
                    component_weight, component_threshold = _ascr_soft_topk_weights(
                        local_response,
                        component_guide,
                        topk_fraction=component_fraction,
                        topk_min_pixels=topk_min_pixels,
                        topk_max_pixels=topk_max_pixels,
                        temperature=topk_temperature,
                        eps=eps,
                    )
                    if float(component_weight.sum().detach().cpu()) <= eps:
                        continue
                    component_scale = (
                        local_response * (component_guide > eps)
                    ).amax().clamp_min(eps)
                    component_weight = component_weight * (
                        1.0 + float(sparse_boost) * local_response / component_scale
                    )
                    # Equal component mass prevents one strong calcification from
                    # consuming the complete sparse rectification budget.
                    component_weight = component_weight / component_weight.sum().clamp_min(eps)
                    sparse_weight = sparse_weight + component_weight
                    component_terms.append((component_guide, component_threshold))
                threshold = torch.zeros(
                    (1, 1, 1, 1), device=guided.device, dtype=guided.dtype
                )
            else:
                sparse_weight, threshold = _ascr_soft_topk_weights(
                    local_response,
                    target_guide,
                    topk_fraction=effective_topk_fraction,
                    topk_min_pixels=topk_min_pixels,
                    topk_max_pixels=topk_max_pixels,
                    temperature=topk_temperature,
                    eps=eps,
                )
                local_scale = local_response.amax(dim=(2, 3), keepdim=True).clamp_min(eps)
                sparse_weight = sparse_weight * (
                    1.0 + float(sparse_boost) * local_response / local_scale
                )
            sparse_denom = sparse_weight.sum().clamp_min(eps)
            hf_loss = (
                (sparse_weight * (guided_response - local_response)) ** 2
            ).sum() / sparse_denom
            x0_target_loss = (
                (sparse_weight * (guided - local_target)) ** 2
            ).sum() / sparse_denom
            count_terms: list[torch.Tensor] = []
            regions_and_thresholds = (
                component_terms
                if bool(componentwise_topk)
                else [(target_guide, threshold)]
            )
            for count_guide, count_threshold in regions_and_thresholds:
                guided_count = (
                    torch.sigmoid(
                        (guided_response - count_threshold.detach())
                        / max(float(topk_temperature), eps)
                    )
                    * count_guide
                ).sum()
                target_count = (
                    torch.sigmoid(
                        (local_response - count_threshold.detach())
                        / max(float(topk_temperature), eps)
                    )
                    * count_guide
                ).sum().detach().clamp_min(1.0)
                count_terms.append(((guided_count - target_count) / target_count) ** 2)
            count_loss = (
                torch.stack(count_terms).mean()
                if count_terms
                else torch.zeros((), device=guided.device, dtype=guided.dtype)
            )
            if diagnostics is not None:
                diagnostics["component_guide_count"] = float(
                    len(component_terms) if bool(componentwise_topk) else 1
                )
            component_coverage_terms: list[torch.Tensor] = []
            if float(component_coverage_weight) > 0:
                coverage_guides = _ascr_connected_component_guides(
                    target_core, target_guide, eps=eps
                )
                for component_guide in coverage_guides:
                    coverage_weight, _ = _ascr_soft_topk_weights(
                        local_response,
                        component_guide,
                        topk_fraction=float(topk_fraction),
                        topk_min_pixels=topk_min_pixels,
                        topk_max_pixels=topk_max_pixels,
                        temperature=topk_temperature,
                        eps=eps,
                    )
                    coverage_denom = coverage_weight.sum().clamp_min(eps)
                    if float(coverage_weight.sum().detach().cpu()) <= eps:
                        continue
                    component_coverage_terms.append(
                        (
                            coverage_weight
                            * (guided_response - local_response)
                        ).square().sum()
                        / coverage_denom
                    )
            component_coverage_loss = (
                torch.stack(component_coverage_terms).mean()
                if component_coverage_terms
                else torch.zeros((), device=guided.device, dtype=guided.dtype)
            )
            if diagnostics is not None:
                diagnostics["component_coverage_count"] = float(
                    len(component_coverage_terms)
                )
            missing_component_terms: list[torch.Tensor] = []
            missing_component_count = 0
            if float(missing_component_weight) > 0:
                presence_floor = min(max(float(missing_component_floor), 0.0), 1.0)
                presence_guides = _ascr_connected_component_guides(
                    target_core, target_guide, eps=eps
                )
                for component_guide in presence_guides:
                    component_binary = component_guide > eps
                    local_values = local_response[component_binary]
                    guided_values = guided_response[component_binary]
                    if local_values.numel() == 0:
                        continue
                    # Local-response attention fixes the intended component
                    # location while retaining a differentiable Global response.
                    attention = torch.softmax(
                        local_values.detach() / max(float(topk_temperature), eps),
                        dim=0,
                    )
                    target_presence = (attention * local_values.detach()).sum().clamp_min(eps)
                    guided_presence = (attention * guided_values).sum()
                    required_presence = presence_floor * target_presence
                    deficit = F.relu(required_presence - guided_presence)
                    term = (deficit / target_presence) ** 2
                    missing_component_terms.append(term)
                    missing_component_count += int(
                        float(deficit.detach().cpu()) > eps
                    )
            missing_component_loss = (
                torch.stack(missing_component_terms).mean()
                if missing_component_terms
                else torch.zeros((), device=guided.device, dtype=guided.dtype)
            )
            if diagnostics is not None:
                diagnostics["missing_component_count"] = float(
                    missing_component_count
                )
                diagnostics["missing_component_total"] = float(
                    len(missing_component_terms)
                )

        core_denom = target_core.sum().clamp_min(eps)
        guided_core_mean = (guided * target_core).sum() / core_denom
        local_core_mean = (local_target * target_core).sum().detach() / core_denom
        dc_loss = (guided_core_mean - local_core_mean) ** 2
        background = (1.0 - core_binary).detach()
        background_denom = background.sum().clamp_min(eps)
        guided_background_mean = (guided * background).sum() / background_denom
        local_background_mean = (local_target * background).sum().detach() / background_denom
        local_residual = (local_target - local_background_mean).detach()
        calibrated_target = (guided_background_mean.detach() + local_residual).clamp(-1.0, 1.0)
        calibrated_x0_loss = (
            (target_core * (guided - calibrated_target)) ** 2
        ).sum() / core_denom
        guided_contrast = guided_core_mean - guided_background_mean
        local_contrast = (local_core_mean - local_background_mean).detach()
        if contrast_target is None:
            target_contrast = local_contrast
        else:
            fixed_contrast = torch.as_tensor(
                float(contrast_target),
                device=guided.device,
                dtype=guided.dtype,
            )
            conditional_contrast = local_contrast
            if contrast_conditioning_min is not None:
                conditional_contrast = conditional_contrast.clamp_min(
                    float(contrast_conditioning_min)
                )
            if contrast_conditioning_max is not None:
                conditional_contrast = conditional_contrast.clamp_max(
                    float(contrast_conditioning_max)
                )
            conditioning_weight = min(
                max(float(contrast_conditioning_weight), 0.0), 1.0
            )
            target_contrast = fixed_contrast + conditioning_weight * (
                conditional_contrast - fixed_contrast
            )
        contrast_loss = (guided_contrast - target_contrast) ** 2
        if diagnostics is not None:
            diagnostics["local_contrast"] = float(local_contrast.detach().cpu())
            diagnostics["target_contrast"] = float(target_contrast.detach().cpu())
        boundary = torch.maximum(
            (guide - core).clamp(0.0, 1.0),
            inner_boundary_guard,
        ).detach()
        boundary_denom = boundary.sum().clamp_min(eps)
        boundary_preserve_loss = (
            (boundary * (guided - original)) ** 2
        ).sum() / boundary_denom
        edge_laplacian_loss = (
            (boundary * (_high_pass(guided) - _high_pass(original))) ** 2
        ).sum() / boundary_denom
        dark_halo_loss = (
            boundary
            * F.relu(original - guided - float(dark_halo_margin))
        ).square().sum() / boundary_denom
        if fp_critic is not None and float(fp_critic_weight) > 0.0:
            critic_loss, critic_values = fp_critic_dual_margin_loss(
                fp_critic,
                guided,
                original,
                target_probability=float(fp_critic_target_probability),
                relative_margin=float(fp_critic_relative_margin),
                relative_weight=float(fp_critic_relative_weight),
                hard_negative_probability=fp_critic_hard_negative_probability,
                hard_negative_margin=float(fp_critic_hard_negative_margin),
                hard_negative_weight=float(fp_critic_hard_negative_weight),
            )
            if diagnostics is not None:
                for name, value in critic_values.items():
                    diagnostics[name] = float(value.detach().cpu())
        else:
            critic_loss = torch.zeros((), device=guided.device, dtype=guided.dtype)
        tail_gradient_enabled = (
            tail_gradient_controller is not None
            and (
                float(tail_gradient_weight) > 0.0
                or float(tail_gradient_projection_step) > 0.0
            )
        )
        if tail_gradient_enabled:
            carrier = (
                original
                if tail_gradient_carrier is None
                else tail_gradient_carrier.detach()
            )
            # The optimization variable initially equals the carrier, making
            # its detector parameter-gradient difference identically zero.
            # Evaluate the proposed local-prior candidate in the forward pass
            # while retaining a straight-through derivative to `guided`.
            tail_gradient_candidate = guided + (local_target - guided).detach()
            tail_gradient_loss, tail_gradient_values = (
                tail_gradient_controller.conflict_loss(
                    tail_gradient_candidate, carrier
                )
            )
            if diagnostics is not None:
                for name, value in tail_gradient_values.items():
                    diagnostics[name] = float(value.detach().cpu())
        else:
            tail_gradient_loss = torch.zeros(
                (), device=guided.device, dtype=guided.dtype
            )
        if (
            contrastive_encoder is not None
            and contrastive_positive_prototype is not None
            and contrastive_negative_prototypes is not None
            and float(contrastive_weight) > 0.0
        ):
            prototype_loss, prototype_values = prototype_repulsion_loss(
                contrastive_encoder,
                guided,
                contrastive_positive_prototype,
                contrastive_negative_prototypes,
                margin=float(contrastive_margin),
                positive_weight=float(contrastive_positive_weight),
                negative_weight=float(contrastive_negative_weight),
            )
            if diagnostics is not None:
                for name, value in prototype_values.items():
                    diagnostics[name] = float(value.detach().cpu())
        else:
            prototype_loss = torch.zeros((), device=guided.device, dtype=guided.dtype)

        components = {
            "hf": (float(hf_weight), hf_loss),
            "count": (float(count_weight), count_loss),
            "component_coverage": (
                float(component_coverage_weight), component_coverage_loss
            ),
            "missing_component": (
                float(missing_component_weight), missing_component_loss
            ),
            "dc": (float(dc_weight), dc_loss),
            "x0_target": (float(x0_target_weight), x0_target_loss),
            "calibrated_x0": (float(calibrated_x0_weight), calibrated_x0_loss),
            "contrast": (float(contrast_weight), contrast_loss),
            "boundary": (
                float(boundary_preserve_weight) + float(edge_preserve_weight),
                boundary_preserve_loss,
            ),
            "edge_laplacian": (float(edge_laplacian_weight), edge_laplacian_loss),
            "dark_halo": (float(dark_halo_weight), dark_halo_loss),
            "fp_critic": (float(fp_critic_weight), critic_loss),
            "tail_gradient": (
                float(tail_gradient_weight), tail_gradient_loss
            ),
            "prototype": (float(contrastive_weight), prototype_loss),
        }
        loss = sum(weight * value for weight, value in components.values())
        component_grads: dict[str, torch.Tensor] = {}
        if diagnostics is not None:
            for name, (weight, value) in components.items():
                diagnostics[f"loss_{name}"] = float(value.detach().cpu())
                diagnostics[f"weight_{name}"] = float(weight)
                if weight == 0.0 or not value.requires_grad:
                    continue
                (component_grad,) = torch.autograd.grad(
                    weight * value,
                    guided,
                    retain_graph=True,
                    allow_unused=False,
                )
                active_component = component_grad[active]
                component_grads[name] = active_component.detach()
                diagnostics[f"grad_abs_mean_{name}"] = float(
                    active_component.abs().mean().detach().cpu()
                )
                diagnostics[f"grad_l2_{name}"] = float(
                    torch.linalg.vector_norm(active_component).detach().cpu()
                )
            names = sorted(component_grads)
            for left_index, left_name in enumerate(names):
                left_grad = component_grads[left_name]
                for right_name in names[left_index + 1 :]:
                    right_grad = component_grads[right_name]
                    denominator = (
                        torch.linalg.vector_norm(left_grad)
                        * torch.linalg.vector_norm(right_grad)
                    ).clamp_min(eps)
                    cosine = torch.dot(left_grad, right_grad) / denominator
                    diagnostics[f"cos_{left_name}__{right_name}"] = float(
                        cosine.detach().cpu()
                    )
        critic_projection_grad = None
        if (
            fp_critic is not None
            and float(fp_critic_weight) > 0.0
            and float(fp_critic_projection_step) > 0.0
        ):
            (critic_projection_grad,) = torch.autograd.grad(
                critic_loss, guided, retain_graph=True, allow_unused=False
            )
        tail_gradient_projection_grad = None
        if (
            tail_gradient_enabled
            and float(tail_gradient_projection_step) > 0.0
        ):
            (tail_gradient_projection_grad,) = torch.autograd.grad(
                tail_gradient_loss, guided, retain_graph=True, allow_unused=False
            )
        prototype_projection_grad = None
        if (
            contrastive_encoder is not None
            and float(contrastive_weight) > 0.0
            and float(contrastive_projection_step) > 0.0
        ):
            (prototype_projection_grad,) = torch.autograd.grad(
                prototype_loss, guided, retain_graph=True, allow_unused=False
            )
        (grad,) = torch.autograd.grad(loss, guided, allow_unused=False)
        raw_masked_grad = grad * active.to(dtype=grad.dtype)
        active_grad = raw_masked_grad[active]
        if active_grad.numel() == 0:
            return global_crop
        grad_scale = active_grad.abs().mean().clamp_min(eps)
        guide_scale = guide.amax().clamp_min(eps)
        soft_update = _ascr_soft_update_mask(
            core_binary,
            width=int(soft_update_width),
            floor=float(soft_update_floor),
            power=float(soft_update_power),
            eps=eps,
        )
        masked_grad = raw_masked_grad * soft_update.to(dtype=grad.dtype)
        critic_projection_update = torch.zeros_like(masked_grad)
        if critic_projection_grad is not None:
            raw_critic_grad = critic_projection_grad * active.to(dtype=grad.dtype)
            critic_active_grad = raw_critic_grad[active]
            critic_scale = critic_active_grad.abs().mean().clamp_min(eps)
            critic_projection_update = (
                float(fp_critic_projection_step)
                * guide.amax().clamp_min(eps).detach()
                * raw_critic_grad.detach()
                / critic_scale.detach()
            ) * soft_update.to(dtype=grad.dtype)
        prototype_projection_update = torch.zeros_like(masked_grad)
        if prototype_projection_grad is not None:
            raw_prototype_grad = prototype_projection_grad * active.to(dtype=grad.dtype)
            prototype_active_grad = raw_prototype_grad[active]
            prototype_scale = prototype_active_grad.abs().mean().clamp_min(eps)
            prototype_projection_update = (
                float(contrastive_projection_step)
                * guide.amax().clamp_min(eps).detach()
                * raw_prototype_grad.detach()
                / prototype_scale.detach()
            ) * soft_update.to(dtype=grad.dtype)
        tail_gradient_projection_update = torch.zeros_like(masked_grad)
        if tail_gradient_projection_grad is not None:
            raw_tail_gradient = (
                tail_gradient_projection_grad * active.to(dtype=grad.dtype)
            )
            tail_active_gradient = raw_tail_gradient[active]
            tail_scale = tail_active_gradient.abs().mean().clamp_min(eps)
            tail_gradient_projection_update = (
                float(tail_gradient_projection_step)
                * guide.amax().clamp_min(eps).detach()
                * raw_tail_gradient.detach()
                / tail_scale.detach()
            ) * soft_update.to(dtype=grad.dtype)
        robust_grad_scale = grad_scale
        agreement = torch.ones((), device=grad.device, dtype=grad.dtype)
        agreement_confidence = torch.ones_like(agreement)
        total_confidence = torch.ones_like(agreement)
        mean_cap_scale = torch.ones_like(agreement)
        if bool(trust_region_enabled):
            if trust_region_scale_mode == "quantile":
                quantile = min(max(float(trust_region_scale_quantile), 0.0), 1.0)
                robust_grad_scale = torch.quantile(
                    active_grad.abs().float(), quantile
                ).to(dtype=grad.dtype)
            elif trust_region_scale_mode == "mean_floor":
                robust_grad_scale = active_grad.abs().mean()
            else:
                raise ValueError(
                    f"Unsupported trust-region scale mode: {trust_region_scale_mode}"
                )
            robust_grad_scale = robust_grad_scale.clamp_min(
                max(float(trust_region_scale_floor), eps)
            )
            agreement_confidence, agreement = _rectification_agreement_confidence(
                guided.detach(),
                local_target,
                target_guide,
                threshold=float(agreement_threshold),
                floor=float(agreement_floor),
                eps=eps,
            )
            total_confidence = (
                agreement_confidence * min(max(float(time_confidence), 0.0), 1.0)
            )

    normalized_update = (
        float(step_size)
        * guide_scale.detach()
        * masked_grad.detach()
        / robust_grad_scale.detach()
    )
    normalized_update = (
        normalized_update
        + critic_projection_update
        + prototype_projection_update
        + tail_gradient_projection_update
    )
    pre_cap_update_abs_mean = normalized_update[active].abs().mean()
    pre_cap_update_abs_max = normalized_update[active].abs().max()
    if bool(trust_region_enabled):
        normalized_update = normalized_update * total_confidence.detach()
        confidence_update_abs_mean = normalized_update[active].abs().mean()
        mean_cap = float(trust_region_mean_cap)
        if mean_cap > 0:
            mean_cap_scale = torch.clamp(
                torch.as_tensor(
                    mean_cap,
                    device=normalized_update.device,
                    dtype=normalized_update.dtype,
                )
                / confidence_update_abs_mean.clamp_min(eps),
                max=1.0,
            )
            normalized_update = normalized_update * mean_cap_scale.detach()
        max_cap = float(trust_region_max_cap)
        if max_cap > 0:
            normalized_update = normalized_update.clamp(-max_cap, max_cap)
    guided_step = guided.detach() - normalized_update
    if float(boundary_blend) > 0:
        blend = _ascr_boundary_blend_mask(
            core_binary.detach(),
            boundary.detach(),
            blend_weight=float(boundary_blend),
            distance_width=int(boundary_blend_distance_width),
            distance_power=float(boundary_blend_distance_power),
            eps=eps,
        )
        guided_step = guided_step * (1.0 - blend) + original.detach() * blend
    if diagnostics is not None:
        active_update = normalized_update[active]
        diagnostics.update(
            {
                "loss_total": float(loss.detach().cpu()),
                "active_pixels": float(active.sum().detach().cpu()),
                "raw_grad_abs_mean": float(active_grad.abs().mean().detach().cpu()),
                "raw_grad_abs_max": float(active_grad.abs().max().detach().cpu()),
                "robust_grad_scale": float(robust_grad_scale.detach().cpu()),
                "trust_region_scale_mode_quantile": float(
                    trust_region_scale_mode == "quantile"
                ),
                "trust_region_enabled": float(bool(trust_region_enabled)),
                "time_confidence": float(time_confidence),
                "agreement_cosine": float(agreement.detach().cpu()),
                "agreement_confidence": float(
                    agreement_confidence.detach().cpu()
                ),
                "total_confidence": float(total_confidence.detach().cpu()),
                "mean_cap_scale": float(mean_cap_scale.detach().cpu()),
                "pre_cap_update_abs_mean": float(
                    pre_cap_update_abs_mean.detach().cpu()
                ),
                "pre_cap_update_abs_max": float(
                    pre_cap_update_abs_max.detach().cpu()
                ),
                "update_abs_mean": float(active_update.abs().mean().detach().cpu()),
                "update_abs_max": float(active_update.abs().max().detach().cpu()),
                "preclip_fraction": float(
                    ((guided_step < -1.0) | (guided_step > 1.0))[active]
                    .float()
                    .mean()
                    .detach()
                    .cpu()
                ),
            }
        )
    return guided_step.clamp(-1.0, 1.0)


def _anatomical_complexity_map(
    image: np.ndarray,
    *,
    tissue_mask: np.ndarray | None = None,
    window_size: int = 9,
) -> np.ndarray:
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    image_float = image.astype(np.float32)
    if image_float.max(initial=0.0) > 1.0:
        image_float = image_float / 255.0
    response = np.abs(cv2.Laplacian(image_float, cv2.CV_32F, ksize=3))
    local_response = cv2.blur(
        response,
        (int(window_size), int(window_size)),
        borderType=cv2.BORDER_REFLECT,
    )
    if tissue_mask is not None:
        tissue = tissue_mask.astype(bool)
        values = local_response[tissue]
    else:
        tissue = None
        values = local_response.ravel()
    if values.size == 0:
        normalized = np.zeros(image.shape, dtype=np.float32)
    else:
        minimum = float(values.min())
        maximum = float(values.max())
        if maximum <= minimum + 1e-12:
            normalized = np.zeros(image.shape, dtype=np.float32)
        else:
            normalized = (local_response - minimum) / (maximum - minimum)
            normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)
    if tissue_mask is not None:
        normalized = normalized.copy()
        normalized[~tissue] = 0.0
    return normalized.astype(np.float32)


def _apply_anatomy_gate(
    gate: np.ndarray,
    rho: np.ndarray,
    *,
    gamma: float,
) -> np.ndarray:
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    multiplier = np.exp(-float(gamma) * np.clip(rho.astype(np.float32), 0.0, 1.0))
    return (gate.astype(np.float32) * multiplier.astype(np.float32)).astype(np.float32)


def _project_x0_to_residual_transition(
    pred_x0: torch.Tensor,
    backgrounds: torch.Tensor,
    envelope: torch.Tensor,
    source_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project predicted x0 onto the fixed core-transition-background state."""
    if pred_x0.shape != backgrounds.shape or envelope.shape != pred_x0.shape:
        raise ValueError("pred_x0, backgrounds, and envelope must have matching shapes")
    if bool(((envelope < 0.0) | (envelope > 1.0)).any()):
        raise ValueError("residual transition envelope must be in [0, 1]")
    residual = pred_x0 - backgrounds
    if source_indices is not None:
        if source_indices.shape != pred_x0.shape[:1] + pred_x0.shape[-2:]:
            raise ValueError("source_indices must have shape [batch, height, width]")
        spatial_size = pred_x0.shape[-2] * pred_x0.shape[-1]
        indices = source_indices.to(device=pred_x0.device, dtype=torch.long)
        if bool(((indices < 0) | (indices >= spatial_size)).any()):
            raise ValueError("source_indices contain out-of-range spatial indices")
        residual = torch.gather(
            residual.flatten(2),
            2,
            indices.flatten(1).unsqueeze(1).expand(-1, pred_x0.shape[1], -1),
        ).reshape_as(residual)
    return backgrounds + envelope * residual


def _carrier_strength_tensor(
    *,
    sample: torch.Tensor,
    scalar_strength: float,
    item_strengths: torch.Tensor | None,
) -> torch.Tensor:
    if item_strengths is None:
        strengths = torch.full(
            (sample.shape[0],),
            float(scalar_strength),
            device=sample.device,
            dtype=sample.dtype,
        )
    else:
        strengths = item_strengths.to(device=sample.device, dtype=sample.dtype)
        if strengths.ndim != 1 or strengths.shape[0] != sample.shape[0]:
            raise ValueError("carrier_residual_strengths must have one value per item")
    if bool(((strengths < 0.0) | (strengths > 1.0)).any()):
        raise ValueError("carrier residual strengths must be in [0, 1]")
    return strengths.view(-1, 1, 1, 1)


def _project_x0_with_harmonic_extension(
    pred_x0: torch.Tensor,
    backgrounds: torch.Tensor,
    operators: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Preserve original support and harmonically extend its residual outward."""
    if pred_x0.shape != backgrounds.shape or len(operators) != pred_x0.shape[0]:
        raise ValueError("harmonic operators must match the prediction batch")
    residual = (pred_x0 - backgrounds).flatten(2)
    projected_residual = torch.zeros_like(residual)
    spatial_size = residual.shape[-1]
    for item, (original, transition, sources, weights) in enumerate(operators):
        original = original.to(device=pred_x0.device, dtype=torch.long)
        transition = transition.to(device=pred_x0.device, dtype=torch.long)
        sources = sources.to(device=pred_x0.device, dtype=torch.long)
        weights = weights.to(device=pred_x0.device, dtype=pred_x0.dtype)
        if any(
            bool(((indices < 0) | (indices >= spatial_size)).any())
            for indices in (original, transition, sources)
        ):
            raise ValueError("harmonic operator contains out-of-range indices")
        if weights.shape != (transition.numel(), sources.numel()):
            raise ValueError("harmonic operator weight dimensions do not match indices")
        projected_residual[item, :, original] = residual[item, :, original]
        projected_residual[item, :, transition] = torch.matmul(
            residual[item, :, sources], weights.transpose(0, 1)
        )
    return backgrounds + projected_residual.reshape_as(pred_x0)


def _crop_batch(
    tensor: torch.Tensor,
    top_left: list[tuple[int, int]],
    patch_size: int,
) -> torch.Tensor:
    return torch.cat(
        [
            tensor[
                item : item + 1,
                :,
                top : top + patch_size,
                left : left + patch_size,
            ]
            for item, (top, left) in enumerate(top_left)
        ],
        dim=0,
    )


def _embed_crop_corrections(
    base_pred_x0: torch.Tensor,
    correction_crops: torch.Tensor,
    top_left: list[tuple[int, int]],
) -> torch.Tensor:
    if correction_crops.shape[0] != base_pred_x0.shape[0]:
        raise ValueError("one continuation correction crop is required per batch item")
    patch_size = correction_crops.shape[-1]
    corrected = base_pred_x0.clone()
    for item, (top, left) in enumerate(top_left):
        corrected[
            item : item + 1,
            :,
            top : top + patch_size,
            left : left + patch_size,
        ] += correction_crops[item : item + 1]
    return corrected.clamp(-1.0, 1.0)


def _continuation_losses(
    *,
    correction_crops: torch.Tensor,
    base_pred_x0: torch.Tensor,
    sample: torch.Tensor,
    timestep: torch.Tensor,
    previous_timestep: torch.Tensor,
    step_noise: torch.Tensor,
    log_variance: torch.Tensor,
    global_model: torch.nn.Module,
    local_model: torch.nn.Module,
    global_diffusion: Any,
    local_diffusion: Any,
    background_previous: torch.Tensor,
    boundary_lock_canvas: torch.Tensor,
    support_canvases: torch.Tensor,
    top_left: list[tuple[int, int]],
    local_target: torch.Tensor,
    global_target: torch.Tensor,
    local_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate one fixed-noise counterfactual continuation without changing state."""
    x_start = _embed_crop_corrections(base_pred_x0, correction_crops, top_left)
    mean, _, _ = global_diffusion.q_posterior_mean_variance(
        x_start=x_start,
        x_t=sample,
        t=timestep,
    )
    x_previous = mean + torch.exp(0.5 * log_variance) * step_noise
    if float(boundary_lock_canvas.max().detach().cpu()) > 0.0:
        x_previous = (
            x_previous * (1.0 - boundary_lock_canvas)
            + background_previous * boundary_lock_canvas
        )
    x_previous = (
        x_previous * support_canvases
        + background_previous * (1.0 - support_canvases)
    )
    global_next = global_diffusion.p_mean_variance(
        global_model,
        x_previous,
        previous_timestep,
        clip_denoised=True,
        model_kwargs={},
    )["pred_xstart"]
    patch_size = correction_crops.shape[-1]
    global_next_crop = _crop_batch(global_next, top_left, patch_size)
    local_next_input = _crop_batch(x_previous, top_left, patch_size)
    local_next = local_diffusion.p_mean_variance(
        local_model,
        local_next_input,
        previous_timestep,
        clip_denoised=True,
        model_kwargs={},
    )["pred_xstart"]
    local_loss = masked_mse_per_item(local_next, local_target, local_mask)
    carrier_mask = (1.0 - local_mask).clamp(0.0, 1.0)
    global_loss = masked_mse_per_item(
        global_next_crop,
        global_target,
        carrier_mask,
    )
    effective_correction = _crop_batch(x_start - base_pred_x0, top_left, patch_size)
    effective_norm = torch.linalg.vector_norm(effective_correction.flatten(1), dim=1)
    return local_loss, global_loss, effective_norm


@torch.inference_mode()
def _rectified_ddpm_batch(
    *,
    global_model: torch.nn.Module,
    local_model: torch.nn.Module,
    global_diffusion: Any,
    local_diffusion: Any,
    backgrounds: torch.Tensor,
    locals_x0: torch.Tensor,
    core_crops: torch.Tensor,
    ring_crops: torch.Tensor,
    anatomy_rho_crops: torch.Tensor,
    support_canvases: torch.Tensor,
    top_left: list[tuple[int, int]],
    seed: int,
    anatomy_gate_gamma: float,
    ring_alpha: float,
    lambda_min: float,
    lambda_max: float,
    lambda_power: float,
    lambda_schedule: str,
    lambda_switch_frac: float,
    ascr_step_size: float = 0.25,
    ascr_hf_weight: float = 0.5,
    ascr_sparse_boost: float = 1.0,
    ascr_dc_weight: float = 1.0,
    ascr_x0_target_weight: float = 0.0,
    ascr_topk_fraction: float = 0.05,
    ascr_topk_min_pixels: int = 8,
    ascr_topk_max_pixels: int = 64,
    ascr_topk_temperature: float = 0.05,
    ascr_componentwise_topk: bool = False,
    ascr_component_coverage_weight: float = 0.0,
    ascr_missing_component_weight: float = 0.0,
    ascr_missing_component_floor: float = 0.6,
    ascr_count_weight: float = 0.25,
    ascr_calibrated_x0_weight: float = 0.0,
    ascr_contrast_weight: float = 0.0,
    ascr_contrast_target: float | None = None,
    ascr_contrast_conditioning_weight: float = 0.0,
    ascr_contrast_conditioning_min: float | None = None,
    ascr_contrast_conditioning_max: float | None = None,
    ascr_boundary_preserve_weight: float = 0.0,
    ascr_core_erode: int = 0,
    ascr_boundary_guard_width: int = 0,
    ascr_boundary_blend: float = 0.0,
    ascr_boundary_blend_distance_width: int = 0,
    ascr_boundary_blend_distance_power: float = 1.0,
    ascr_soft_update_width: int = 0,
    ascr_soft_update_floor: float = 1.0,
    ascr_soft_update_power: float = 1.0,
    ascr_boundary_trajectory_lock_width: int = 0,
    ascr_boundary_trajectory_lock_weight: float = 0.0,
    ascr_boundary_trajectory_lock_distance_width: int = 0,
    ascr_boundary_trajectory_lock_distance_power: float = 1.0,
    ascr_edge_preserve_weight: float = 0.0,
    ascr_edge_laplacian_weight: float = 0.0,
    ascr_dark_halo_weight: float = 0.0,
    ascr_dark_halo_margin: float = 0.0,
    fp_critic: torch.nn.Module | None = None,
    ascr_fp_critic_weight: float = 0.0,
    ascr_fp_critic_target_probability: float = 0.75,
    ascr_fp_critic_relative_margin: float = 0.15,
    ascr_fp_critic_relative_weight: float = 1.0,
    ascr_fp_critic_hard_negative_probability: float | None = None,
    ascr_fp_critic_hard_negative_margin: float = 0.0,
    ascr_fp_critic_hard_negative_weight: float = 0.0,
    ascr_fp_critic_projection_step: float = 0.0,
    tail_gradient_controller: torch.nn.Module | None = None,
    ascr_tail_gradient_weight: float = 0.0,
    ascr_tail_gradient_projection_step: float = 0.0,
    ascr_tail_gradient_start_fraction: float = 0.20,
    contrastive_encoder: torch.nn.Module | None = None,
    contrastive_positive_prototype: torch.Tensor | None = None,
    contrastive_negative_prototypes: torch.Tensor | None = None,
    ascr_contrastive_weight: float = 0.0,
    ascr_contrastive_margin: float = 0.15,
    ascr_contrastive_positive_weight: float = 1.0,
    ascr_contrastive_negative_weight: float = 1.0,
    ascr_contrastive_projection_step: float = 0.0,
    ascr_contrastive_start_fraction: float = 0.20,
    ascr_fp_critic_start_fraction: float = 0.20,
    strc_predictor: torch.nn.Module | None = None,
    ascr_strc_guidance_scale: float = 0.0,
    ascr_strc_start_fraction: float = 0.25,
    ascr_strc_end_fraction: float = 0.75,
    ascr_strc_gradient_clip: float = 1.0,
    ascr_strc_support_only: bool = True,
    ascr_strc_metadata: torch.Tensor | None = None,
    carrier_projection_enabled: bool = False,
    carrier_projection_mode: str = "real_reference_conditional_distribution",
    carrier_residual_strength: float = 1.0,
    carrier_residual_strengths: torch.Tensor | None = None,
    rccp_mode: str = "off",
    rccp_groups: list[RCCPGroup] | None = None,
    rccp_reference_quantiles: torch.Tensor | None = None,
    rccp_amplitude_min: float = 0.8,
    rccp_amplitude_max: float = 1.2,
    residual_transition_envelopes: torch.Tensor | None = None,
    residual_transition_source_indices: torch.Tensor | None = None,
    residual_transition_harmonic_operators: list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]
    | None = None,
    ascr_step_schedule: str = "constant",
    diagnostic_timesteps: set[int] | None = None,
    strc_feature_timesteps: set[int] | None = None,
    diagnostic_rows: list[dict[str, Any]] | None = None,
    continuation_diagnostic_enabled: bool = False,
    continuation_probe_timesteps: set[int] | None = None,
    continuation_probe_sets: int = 2,
    continuation_probes_per_set: int = 4,
    continuation_probe_angle: float = 0.05,
    continuation_probe_seed: int = 3101,
    continuation_probe_mode: str = "random_sets",
    continuation_repair_mode: str = "off",
    continuation_repair_angles: tuple[float, ...] = (0.05, 0.025, 0.0125),
    continuation_repair_relative_improvement: float = 1e-3,
    continuation_repair_absolute_improvement: float = 1e-12,
    continuation_transport_enabled: bool = False,
    continuation_transport_state_space: str = "pre_calibration_target",
    continuation_transport_relative_tolerance: float = 1e-4,
    continuation_transport_absolute_tolerance: float = 1e-12,
    continuation_transport_reverse_audit_enabled: bool = False,
    ascr_adaptive_topk: bool = False,
    ascr_topk_small_area_threshold: float = 100.0,
    ascr_topk_large_area_threshold: float = 400.0,
    ascr_topk_small_fraction: float = 0.10,
    ascr_topk_medium_fraction: float = 0.05,
    ascr_topk_large_fraction: float = 0.03,
    ascr_trust_region_enabled: bool = False,
    ascr_trust_region_scale_mode: str = "quantile",
    ascr_trust_region_scale_quantile: float = 0.75,
    ascr_trust_region_scale_floor: float = 0.05,
    ascr_trust_region_mean_cap: float = 0.20,
    ascr_trust_region_max_cap: float = 0.35,
    ascr_confidence_schedule: str = "constant",
    ascr_confidence_start_frac: float = 0.80,
    ascr_confidence_full_frac: float = 0.98,
    ascr_confidence_floor: float = 0.25,
    ascr_agreement_threshold: float = 0.0,
    ascr_agreement_floor: float = 0.25,
    coupling_mode: str = "gradient_rectification",
    stochastic_pairing_factor: int = 1,
) -> torch.Tensor:
    if coupling_mode not in {
        "gradient_rectification",
        "local_x0_blend",
        "global_only",
    }:
        raise ValueError(f"Unsupported coupling_mode: {coupling_mode}")
    if ascr_step_schedule not in {"constant", "late_linear_decay"}:
        raise ValueError(f"Unsupported rectification step schedule: {ascr_step_schedule}")
    if ascr_confidence_schedule not in {"constant", "late_cosine"}:
        raise ValueError(
            f"Unsupported rectification confidence schedule: {ascr_confidence_schedule}"
        )
    if ascr_trust_region_scale_mode not in {"quantile", "mean_floor"}:
        raise ValueError(
            f"Unsupported trust-region scale mode: {ascr_trust_region_scale_mode}"
        )
    if ascr_strc_guidance_scale < 0.0 or ascr_strc_gradient_clip < 0.0:
        raise ValueError("STRC guidance scale and gradient clip must be non-negative")
    if not 0.0 <= ascr_strc_start_fraction <= ascr_strc_end_fraction <= 1.0:
        raise ValueError(
            "STRC fractions must satisfy 0 <= start_fraction <= end_fraction <= 1"
        )
    if not 0.0 <= float(ascr_tail_gradient_start_fraction) <= 1.0:
        raise ValueError("ascr_tail_gradient_start_fraction must be in [0, 1]")
    if ascr_tail_gradient_weight < 0.0 or ascr_tail_gradient_projection_step < 0.0:
        raise ValueError("ASCR tail-gradient controls must be non-negative")
    if carrier_projection_mode != "real_reference_conditional_distribution":
        raise ValueError(f"Unsupported carrier projection mode: {carrier_projection_mode}")
    if not 0.0 <= float(carrier_residual_strength) <= 1.0:
        raise ValueError("carrier_residual_strength must be in [0, 1]")
    if rccp_mode not in RCCP_MODES:
        raise ValueError(f"Unsupported RCCP mode: {rccp_mode}")
    if rccp_mode == "off":
        if rccp_groups is not None or rccp_reference_quantiles is not None:
            raise ValueError("RCCP groups/quantiles require an active RCCP mode")
    else:
        if rccp_groups is None or len(rccp_groups) != backgrounds.shape[0]:
            raise ValueError("active RCCP requires one reference group per batch item")
        if (
            rccp_reference_quantiles is None
            or rccp_reference_quantiles.shape != (backgrounds.shape[0],)
        ):
            raise ValueError("active RCCP requires one reference quantile per batch item")
        if not 0.0 < float(rccp_amplitude_min) <= float(rccp_amplitude_max):
            raise ValueError("RCCP amplitude bounds must satisfy 0 < min <= max")
    if continuation_diagnostic_enabled:
        if coupling_mode != "gradient_rectification" or rccp_mode != "norm_only":
            raise ValueError(
                "continuation diagnostic requires gradient rectification with RCCP norm_only"
            )
        if diagnostic_rows is None:
            raise ValueError("continuation diagnostic requires diagnostic_rows")
        if continuation_probe_mode not in {"random_sets", "full_basis"}:
            raise ValueError("unsupported continuation probe mode")
        if continuation_repair_mode not in {
            "off",
            "local_only",
            "global_only",
            "joint_pareto",
        }:
            raise ValueError("unsupported continuation repair mode")
        if continuation_repair_mode != "off" and continuation_probe_mode != "full_basis":
            raise ValueError("continuation repair requires full-basis probes")
        if continuation_repair_mode != "off":
            angles = tuple(float(value) for value in continuation_repair_angles)
            if not angles or any(
                value <= 0.0 or value >= math.pi / 2.0 for value in angles
            ):
                raise ValueError("continuation repair angles must lie in (0, pi/2)")
            if tuple(sorted(angles, reverse=True)) != angles:
                raise ValueError("continuation repair angles must be largest first")
            if continuation_repair_relative_improvement < 0.0:
                raise ValueError("relative continuation repair improvement must be non-negative")
            if continuation_repair_absolute_improvement < 0.0:
                raise ValueError("absolute continuation repair improvement must be non-negative")
        if continuation_transport_enabled:
            if continuation_repair_mode != "joint_pareto":
                raise ValueError("persistent continuation transport requires joint_pareto repair")
            if continuation_transport_relative_tolerance < 0.0:
                raise ValueError("relative continuation transport tolerance must be non-negative")
            if continuation_transport_absolute_tolerance < 0.0:
                raise ValueError("absolute continuation transport tolerance must be non-negative")
            if continuation_transport_state_space not in {
                "pre_calibration_target",
                "post_calibration_integrated_tangent",
                "post_calibration_feedback_tangent",
            }:
                raise ValueError("unsupported continuation transport state space")
        if continuation_transport_reverse_audit_enabled and (
            not continuation_transport_enabled
            or continuation_transport_state_space
            != "post_calibration_feedback_tangent"
        ):
            raise ValueError(
                "reverse transport audit requires feedback-tangent transport"
            )
        if continuation_probe_mode == "random_sets" and int(continuation_probe_sets) < 2:
            raise ValueError("random continuation diagnostic requires at least two probe sets")
        if continuation_probe_mode == "random_sets" and int(continuation_probes_per_set) < 2:
            raise ValueError("random continuation diagnostic requires at least two probes per set")
        if not 0.0 < float(continuation_probe_angle) < math.pi / 2.0:
            raise ValueError("continuation probe angle must lie in (0, pi/2)")
    if residual_transition_envelopes is not None:
        if residual_transition_envelopes.shape != backgrounds.shape:
            raise ValueError(
                "residual_transition_envelopes must match background shape"
            )
        if bool(
            (
                (residual_transition_envelopes < 0.0)
                | (residual_transition_envelopes > 1.0)
            ).any()
        ):
            raise ValueError("residual transition envelopes must be in [0, 1]")
    elif residual_transition_source_indices is not None:
        raise ValueError("residual transition source indices require an envelope")
    if (
        residual_transition_harmonic_operators is not None
        and residual_transition_envelopes is not None
    ):
        raise ValueError("harmonic and envelope transition projections are mutually exclusive")
    device = backgrounds.device
    batch = backgrounds.shape[0]
    stochastic_pairing_factor = int(stochastic_pairing_factor)
    if stochastic_pairing_factor < 1 or batch % stochastic_pairing_factor != 0:
        raise ValueError(
            "stochastic_pairing_factor must be positive and divide the batch size"
        )
    total_steps = int(global_diffusion.num_timesteps)
    if continuation_diagnostic_enabled:
        if int(local_diffusion.num_timesteps) != total_steps:
            raise ValueError("continuation diagnostic requires equal Local/Global timesteps")
        invalid_probe_steps = {
            int(value)
            for value in (continuation_probe_timesteps or set())
            if int(value) <= 0 or int(value) >= total_steps
        }
        if invalid_probe_steps:
            raise ValueError(
                f"continuation probe timesteps must lie in [1, {total_steps - 1}]"
            )
    generator = torch.Generator(device=device).manual_seed(int(seed))

    def paired_randn(shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
        """Draw one stochastic trajectory per carrier and clone it across branches."""
        shape = tuple(int(value) for value in shape)
        if stochastic_pairing_factor == 1:
            return torch.randn(shape, device=device, generator=generator)
        carrier_batch = shape[0] // stochastic_pairing_factor
        base = torch.randn(
            (carrier_batch, *shape[1:]), device=device, generator=generator
        )
        return torch.cat([base] * stochastic_pairing_factor, dim=0)

    background_noise = paired_randn(backgrounds.shape)
    local_noise = paired_randn(locals_x0.shape)
    timestep = torch.full((batch,), total_steps - 1, device=device, dtype=torch.long)
    sample = global_diffusion.q_sample(backgrounds, timestep, noise=background_noise)
    random_inside = paired_randn(sample.shape)
    sample = sample * (1.0 - support_canvases) + random_inside * support_canvases
    boundary_lock_canvas = _ascr_boundary_trajectory_lock_canvas(
        core_crops,
        top_left=top_left,
        canvas_shape=sample.shape,
        width=int(ascr_boundary_trajectory_lock_width),
        weight=float(ascr_boundary_trajectory_lock_weight),
        distance_width=int(ascr_boundary_trajectory_lock_distance_width),
        distance_power=float(ascr_boundary_trajectory_lock_distance_power),
    )
    rccp_sums = {
        name: torch.zeros(batch, device=device, dtype=backgrounds.dtype)
        for name in (
            "rccp_rho_perp",
            "rccp_raw_norm",
            "rccp_true_projected_norm",
            "rccp_output_norm",
            "rccp_target_norm",
            "rccp_amplitude",
        )
    }
    rccp_counts = torch.zeros(batch, device=device, dtype=backgrounds.dtype)
    continuation_transport_target = torch.zeros_like(locals_x0)
    continuation_transport_tangent = torch.zeros_like(locals_x0)
    continuation_transport_active = torch.zeros(batch, device=device, dtype=torch.bool)
    continuation_transport_angle = torch.zeros(
        batch, device=device, dtype=backgrounds.dtype
    )
    continuation_transport_phase = torch.zeros(
        batch, device=device, dtype=backgrounds.dtype
    )
    continuation_transport_source_step = torch.full(
        (batch,), -1, device=device, dtype=torch.long
    )

    for step in reversed(range(total_steps)):
        diagnostic_start = len(diagnostic_rows) if diagnostic_rows is not None else 0
        t = torch.full((batch,), step, device=device, dtype=torch.long)
        global_out = global_diffusion.p_mean_variance(
            global_model,
            sample,
            t,
            clip_denoised=True,
            model_kwargs={},
        )
        if (
            diagnostic_rows is not None
            and diagnostic_timesteps is not None
            and step in (
                diagnostic_timesteps
                if strc_feature_timesteps is None
                else strc_feature_timesteps
            )
            and ascr_strc_metadata is not None
        ):
            latent_mean = sample.mean(dim=(-2, -1)).detach().cpu()
            latent_max = sample.amax(dim=(-2, -1)).detach().cpu()
            support_mean = support_canvases.mean(dim=(-2, -1)).detach().cpu()
            support_max = support_canvases.amax(dim=(-2, -1)).detach().cpu()
            metadata_cpu = ascr_strc_metadata.detach().cpu()
            timestep_fraction = float(step) / max(total_steps - 1, 1)
            for item in range(batch):
                row: dict[str, Any] = {
                    "trace_type": "strc_feature",
                    "timestep": int(step),
                    "timestep_fraction": timestep_fraction,
                    "batch_item": int(item),
                    "latent_mean_0": float(latent_mean[item, 0]),
                    "latent_max_0": float(latent_max[item, 0]),
                    "latent_mean_1": float(support_mean[item, 0]),
                    "latent_max_1": float(support_max[item, 0]),
                }
                row.update(
                    {
                        f"metadata__{name}": float(metadata_cpu[item, index])
                        for index, name in enumerate(
                            STRC_GENERATION_METADATA_FIELDS
                        )
                    }
                )
                diagnostic_rows.append(row)
        local_out = None
        if coupling_mode != "global_only":
            local_t = local_diffusion.q_sample(locals_x0, t, noise=local_noise)
            local_out = local_diffusion.p_mean_variance(
                local_model,
                local_t,
                t,
                clip_denoised=True,
                model_kwargs={},
            )
        pred_x0 = global_out["pred_xstart"].clone()
        continuation_base_pred_x0 = (
            pred_x0.clone() if continuation_diagnostic_enabled else None
        )
        continuation_local_target = (
            local_out["pred_xstart"].clone()
            if continuation_diagnostic_enabled and local_out is not None
            else None
        )
        factor = _lambda_factor(
            step,
            total_steps,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            lambda_power=lambda_power,
            lambda_schedule=lambda_schedule,
            lambda_switch_frac=lambda_switch_frac,
        )
        effective_step_size = _rectification_step_size(
            ascr_step_size,
            step,
            total_steps,
            schedule=ascr_step_schedule,
            lambda_switch_frac=lambda_switch_frac,
        )
        time_confidence = _rectification_time_confidence(
            step,
            total_steps,
            schedule=ascr_confidence_schedule,
            start_frac=ascr_confidence_start_frac,
            full_frac=ascr_confidence_full_frac,
            floor=ascr_confidence_floor,
        )
        fp_critic_active = step <= int(
            round((total_steps - 1) * float(ascr_fp_critic_start_fraction))
        )
        tail_gradient_active = step <= int(
            round((total_steps - 1) * float(ascr_tail_gradient_start_fraction))
        )
        contrastive_active = step <= int(
            round((total_steps - 1) * float(ascr_contrastive_start_fraction))
        )
        for item, (top, left) in enumerate(top_left):
            patch_size = locals_x0.shape[-1]
            bottom = top + patch_size
            right = left + patch_size
            global_crop = pred_x0[item : item + 1, :, top:bottom, left:right]
            local_pred = (
                global_crop
                if local_out is None
                else local_out["pred_xstart"][item : item + 1]
            )
            core = core_crops[item : item + 1]
            ring = ring_crops[item : item + 1]
            anatomy_gate = torch.exp(
                -float(anatomy_gate_gamma)
                * anatomy_rho_crops[item : item + 1].clamp(0.0, 1.0)
            ).clamp(0.0, 1.0)
            alpha = (core + ring * ring_alpha).clamp(0.0, 1.0) * factor * anatomy_gate
            if coupling_mode == "gradient_rectification":
                item_diagnostics = (
                    {}
                    if diagnostic_rows is not None
                    and diagnostic_timesteps is not None
                    and step in diagnostic_timesteps
                    else None
                )
                if rccp_mode != "off" and float(alpha.max().detach().cpu()) > 0.0:
                    assert rccp_groups is not None
                    assert rccp_reference_quantiles is not None
                    local_pred, rccp_diagnostics = project_rccp_residual(
                        global_crop,
                        local_pred,
                        (core + ring * ring_alpha).clamp(0.0, 1.0),
                        rccp_groups[item],
                        mode=rccp_mode,
                        reference_quantile=float(rccp_reference_quantiles[item]),
                        amplitude_min=rccp_amplitude_min,
                        amplitude_max=rccp_amplitude_max,
                    )
                    for name in rccp_sums:
                        rccp_sums[name][item] += rccp_diagnostics[name]
                    rccp_counts[item] += 1.0
                    if item_diagnostics is not None:
                        item_diagnostics.update(
                            {
                                name: float(value.cpu())
                                for name, value in rccp_diagnostics.items()
                            }
                        )
                    if continuation_local_target is not None:
                        continuation_local_target[item : item + 1] = local_pred
                rectified = _ascr_score_rectify(
                    global_crop,
                    local_pred,
                    alpha,
                    core * factor * anatomy_gate,
                    step_size=effective_step_size,
                    hf_weight=ascr_hf_weight,
                    sparse_boost=ascr_sparse_boost,
                    dc_weight=ascr_dc_weight,
                    x0_target_weight=ascr_x0_target_weight,
                    topk_fraction=ascr_topk_fraction,
                    topk_min_pixels=ascr_topk_min_pixels,
                    topk_max_pixels=ascr_topk_max_pixels,
                    topk_temperature=ascr_topk_temperature,
                    adaptive_topk=ascr_adaptive_topk,
                    componentwise_topk=ascr_componentwise_topk,
                    component_coverage_weight=ascr_component_coverage_weight,
                    missing_component_weight=ascr_missing_component_weight,
                    missing_component_floor=ascr_missing_component_floor,
                    topk_small_area_threshold=ascr_topk_small_area_threshold,
                    topk_large_area_threshold=ascr_topk_large_area_threshold,
                    topk_small_fraction=ascr_topk_small_fraction,
                    topk_medium_fraction=ascr_topk_medium_fraction,
                    topk_large_fraction=ascr_topk_large_fraction,
                    count_weight=ascr_count_weight,
                    trust_region_enabled=ascr_trust_region_enabled,
                    trust_region_scale_mode=ascr_trust_region_scale_mode,
                    trust_region_scale_quantile=ascr_trust_region_scale_quantile,
                    trust_region_scale_floor=ascr_trust_region_scale_floor,
                    trust_region_mean_cap=ascr_trust_region_mean_cap,
                    trust_region_max_cap=ascr_trust_region_max_cap,
                    time_confidence=time_confidence,
                    agreement_threshold=ascr_agreement_threshold,
                    agreement_floor=ascr_agreement_floor,
                    calibrated_x0_weight=ascr_calibrated_x0_weight,
                    contrast_weight=ascr_contrast_weight,
                    contrast_target=ascr_contrast_target,
                    contrast_conditioning_weight=ascr_contrast_conditioning_weight,
                    contrast_conditioning_min=ascr_contrast_conditioning_min,
                    contrast_conditioning_max=ascr_contrast_conditioning_max,
                    boundary_preserve_weight=ascr_boundary_preserve_weight,
                    core_erode=ascr_core_erode,
                    boundary_guard_width=ascr_boundary_guard_width,
                    boundary_blend=ascr_boundary_blend,
                    boundary_blend_distance_width=ascr_boundary_blend_distance_width,
                    boundary_blend_distance_power=ascr_boundary_blend_distance_power,
                    soft_update_width=ascr_soft_update_width,
                    soft_update_floor=ascr_soft_update_floor,
                    soft_update_power=ascr_soft_update_power,
                    edge_preserve_weight=ascr_edge_preserve_weight,
                    edge_laplacian_weight=ascr_edge_laplacian_weight,
                    dark_halo_weight=ascr_dark_halo_weight,
                    dark_halo_margin=ascr_dark_halo_margin,
                    fp_critic=fp_critic if fp_critic_active else None,
                    fp_critic_weight=ascr_fp_critic_weight,
                    fp_critic_target_probability=ascr_fp_critic_target_probability,
                    fp_critic_relative_margin=ascr_fp_critic_relative_margin,
                    fp_critic_relative_weight=ascr_fp_critic_relative_weight,
                    fp_critic_hard_negative_probability=(
                        ascr_fp_critic_hard_negative_probability
                    ),
                    fp_critic_hard_negative_margin=(
                        ascr_fp_critic_hard_negative_margin
                    ),
                    fp_critic_hard_negative_weight=(
                        ascr_fp_critic_hard_negative_weight
                    ),
                    fp_critic_projection_step=ascr_fp_critic_projection_step,
                    tail_gradient_controller=(
                        tail_gradient_controller if tail_gradient_active else None
                    ),
                    tail_gradient_carrier=backgrounds[
                        item : item + 1, :, top:bottom, left:right
                    ],
                    tail_gradient_weight=ascr_tail_gradient_weight,
                    tail_gradient_projection_step=(
                        ascr_tail_gradient_projection_step
                    ),
                    contrastive_encoder=(
                        contrastive_encoder if contrastive_active else None
                    ),
                    contrastive_positive_prototype=(
                        contrastive_positive_prototype if contrastive_active else None
                    ),
                    contrastive_negative_prototypes=(
                        contrastive_negative_prototypes if contrastive_active else None
                    ),
                    contrastive_weight=ascr_contrastive_weight,
                    contrastive_margin=ascr_contrastive_margin,
                    contrastive_positive_weight=ascr_contrastive_positive_weight,
                    contrastive_negative_weight=ascr_contrastive_negative_weight,
                    contrastive_projection_step=ascr_contrastive_projection_step,
                    diagnostics=item_diagnostics,
                )
                if item_diagnostics is not None:
                    item_diagnostics.update(
                        {
                            "timestep": int(step),
                            "batch_item": int(item),
                            "guide_factor": float(factor),
                            "effective_step_size": float(effective_step_size),
                            "scheduled_time_confidence": float(time_confidence),
                        }
                    )
                    diagnostic_rows.append(item_diagnostics)
            elif coupling_mode == "local_x0_blend":
                rectified = global_crop * (1.0 - alpha) + local_pred * alpha
            else:
                rectified = global_crop
            pred_x0[item : item + 1, :, top:bottom, left:right] = rectified
        strc_diagnostics = {
            "strc_active": 0.0,
            "strc_predicted_margin": 0.0,
            "strc_gradient_rms": 0.0,
            "strc_update_rms": 0.0,
        }
        if (
            strc_predictor is not None
            and ascr_strc_guidance_scale > 0.0
            and strc_step_active(
                step,
                total_steps,
                start_fraction=ascr_strc_start_fraction,
                end_fraction=ascr_strc_end_fraction,
            )
        ):
            pred_x0, strc_diagnostics = apply_strc_epsilon_guidance(
                sample,
                pred_x0,
                strc_predictor,
                diffusion=global_diffusion,
                timestep=t,
                total_steps=total_steps,
                guidance_scale=ascr_strc_guidance_scale,
                support_mask=(support_canvases if ascr_strc_support_only else None),
                metadata=ascr_strc_metadata,
                gradient_clip=ascr_strc_gradient_clip,
            )
        if diagnostic_rows is not None:
            scalar_strc_diagnostics = {
                key: value
                for key, value in strc_diagnostics.items()
                if not key.startswith("_")
            }
            for row in diagnostic_rows[diagnostic_start:]:
                row.update(scalar_strc_diagnostics)
            if strc_diagnostics["strc_active"] == 1.0:
                margins = strc_diagnostics["_strc_predicted_margin_per_item"]
                gradient_rms_values = strc_diagnostics[
                    "_strc_gradient_rms_per_item"
                ]
                update_rms_values = strc_diagnostics["_strc_update_rms_per_item"]
                for item in range(batch):
                    diagnostic_rows.append(
                        {
                            "trace_type": "strc_step",
                            "timestep": int(step),
                            "batch_item": int(item),
                            "sampler_seed": int(seed),
                            "strc_active": 1.0,
                            "strc_predicted_margin": float(margins[item]),
                            "strc_gradient_rms": float(gradient_rms_values[item]),
                            "strc_update_rms": float(update_rms_values[item]),
                            "strc_guidance_scale": float(ascr_strc_guidance_scale),
                        }
                    )
        if residual_transition_harmonic_operators is not None:
            pred_x0 = _project_x0_with_harmonic_extension(
                pred_x0,
                backgrounds,
                residual_transition_harmonic_operators,
            )
        elif residual_transition_envelopes is not None:
            pred_x0 = _project_x0_to_residual_transition(
                pred_x0,
                backgrounds,
                residual_transition_envelopes,
                residual_transition_source_indices,
            )
        pred_x0 = pred_x0.clamp(-1.0, 1.0)
        step_noise = paired_randn(sample.shape)
        if step > 0:
            prev_t = torch.full((batch,), step - 1, device=device, dtype=torch.long)
            background_prev = global_diffusion.q_sample(
                backgrounds,
                prev_t,
                noise=background_noise,
            )
        else:
            background_prev = backgrounds

        if continuation_diagnostic_enabled and step > 0:
            assert continuation_base_pred_x0 is not None
            assert continuation_local_target is not None
            assert diagnostic_rows is not None
            patch_size = locals_x0.shape[-1]
            local_mask = (core_crops + ring_crops * float(ring_alpha)).clamp(0.0, 1.0)
            global_target = _crop_batch(
                continuation_base_pred_x0,
                top_left,
                patch_size,
            )
            native_correction = _crop_batch(
                pred_x0 - continuation_base_pred_x0,
                top_left,
                patch_size,
            )
            zero_correction = torch.zeros_like(native_correction)

            zero_local, zero_global, zero_effective_norm = _continuation_losses(
                correction_crops=zero_correction,
                base_pred_x0=continuation_base_pred_x0,
                sample=sample,
                timestep=t,
                previous_timestep=prev_t,
                step_noise=step_noise,
                log_variance=global_out["log_variance"],
                global_model=global_model,
                local_model=local_model,
                global_diffusion=global_diffusion,
                local_diffusion=local_diffusion,
                background_previous=background_prev,
                boundary_lock_canvas=boundary_lock_canvas,
                support_canvases=support_canvases,
                top_left=top_left,
                local_target=continuation_local_target,
                global_target=global_target,
                local_mask=local_mask,
            )
            native_local, native_global, native_effective_norm = _continuation_losses(
                correction_crops=native_correction,
                base_pred_x0=continuation_base_pred_x0,
                sample=sample,
                timestep=t,
                previous_timestep=prev_t,
                step_noise=step_noise,
                log_variance=global_out["log_variance"],
                global_model=global_model,
                local_model=local_model,
                global_diffusion=global_diffusion,
                local_diffusion=local_diffusion,
                background_previous=background_prev,
                boundary_lock_canvas=boundary_lock_canvas,
                support_canvases=support_canvases,
                top_left=top_left,
                local_target=continuation_local_target,
                global_target=global_target,
                local_mask=local_mask,
            )
            delta_local = native_local - zero_local
            delta_global = native_global - zero_global
            requested_norm = torch.linalg.vector_norm(
                native_correction.flatten(1), dim=1
            )
            for item in range(batch):
                diagnostic_rows.append(
                    {
                        "trace_type": "continuation_native",
                        "timestep": int(step),
                        "batch_item": int(item),
                        "sampler_seed": int(seed),
                        "local_loss_zero": float(zero_local[item].cpu()),
                        "local_loss_native": float(native_local[item].cpu()),
                        "delta_local": float(delta_local[item].cpu()),
                        "global_loss_zero": float(zero_global[item].cpu()),
                        "global_loss_native": float(native_global[item].cpu()),
                        "delta_global": float(delta_global[item].cpu()),
                        "opposite_sign": int(
                            float(delta_local[item].cpu())
                            * float(delta_global[item].cpu())
                            < 0.0
                        ),
                        "local_improved": int(float(delta_local[item].cpu()) < 0.0),
                        "global_improved": int(float(delta_global[item].cpu()) < 0.0),
                        "requested_correction_norm": float(requested_norm[item].cpu()),
                        "effective_correction_norm": float(
                            native_effective_norm[item].cpu()
                        ),
                        "zero_effective_correction_norm": float(
                            zero_effective_norm[item].cpu()
                        ),
                    }
                )

            probe_steps = continuation_probe_timesteps or set()
            if continuation_transport_enabled and step in probe_steps:
                # Every anchor replaces the previous state.  A rejected anchor
                # therefore cannot silently extend a stale direction window.
                continuation_transport_target.zero_()
                continuation_transport_tangent.zero_()
                continuation_transport_active.zero_()
                continuation_transport_angle.zero_()
                continuation_transport_phase.zero_()
                continuation_transport_source_step.fill_(-1)
            if continuation_transport_enabled and step not in probe_steps:
                if (
                    continuation_transport_state_space
                    in {
                        "post_calibration_integrated_tangent",
                        "post_calibration_feedback_tangent",
                    }
                ):
                    transported, transport_summary = transport_along_tangent(
                        native_correction,
                        continuation_transport_tangent,
                        local_mask,
                        continuation_transport_active,
                        angle=continuation_transport_phase,
                    )
                else:
                    transported, transport_summary = transport_toward_direction(
                        native_correction,
                        continuation_transport_target,
                        local_mask,
                        continuation_transport_active,
                        maximum_angle=continuation_transport_angle,
                    )
                transported_local, transported_global, transported_norm = (
                    _continuation_losses(
                        correction_crops=transported,
                        base_pred_x0=continuation_base_pred_x0,
                        sample=sample,
                        timestep=t,
                        previous_timestep=prev_t,
                        step_noise=step_noise,
                        log_variance=global_out["log_variance"],
                        global_model=global_model,
                        local_model=local_model,
                        global_diffusion=global_diffusion,
                        local_diffusion=local_diffusion,
                        background_previous=background_prev,
                        boundary_lock_canvas=boundary_lock_canvas,
                        support_canvases=support_canvases,
                        top_left=top_left,
                        local_target=continuation_local_target,
                        global_target=global_target,
                        local_mask=local_mask,
                    )
                )
                local_tolerance = torch.maximum(
                    native_local.abs()
                    * float(continuation_transport_relative_tolerance),
                    native_local.new_full(
                        native_local.shape,
                        float(continuation_transport_absolute_tolerance),
                    ),
                )
                global_tolerance = torch.maximum(
                    native_global.abs()
                    * float(continuation_transport_relative_tolerance),
                    native_global.new_full(
                        native_global.shape,
                        float(continuation_transport_absolute_tolerance),
                    ),
                )
                transport_pass = (
                    transport_summary["transport_valid"]
                    & (transported_local <= native_local + local_tolerance)
                    & (transported_global <= native_global + global_tolerance)
                )
                if continuation_transport_reverse_audit_enabled and bool(
                    (
                        transport_summary["transport_valid"]
                        & ~transport_pass
                    ).any()
                ):
                    reverse_transport, reverse_summary = transport_along_tangent(
                        native_correction,
                        -continuation_transport_tangent,
                        local_mask,
                        continuation_transport_active,
                        angle=continuation_transport_phase,
                    )
                    reverse_local, reverse_global, reverse_norm = _continuation_losses(
                        correction_crops=reverse_transport,
                        base_pred_x0=continuation_base_pred_x0,
                        sample=sample,
                        timestep=t,
                        previous_timestep=prev_t,
                        step_noise=step_noise,
                        log_variance=global_out["log_variance"],
                        global_model=global_model,
                        local_model=local_model,
                        global_diffusion=global_diffusion,
                        local_diffusion=local_diffusion,
                        background_previous=background_prev,
                        boundary_lock_canvas=boundary_lock_canvas,
                        support_canvases=support_canvases,
                        top_left=top_left,
                        local_target=continuation_local_target,
                        global_target=global_target,
                        local_mask=local_mask,
                    )
                    reverse_eligible = (
                        reverse_summary["transport_valid"] & ~transport_pass
                    )
                    reverse_pass = (
                        reverse_eligible
                        & (reverse_local <= native_local + local_tolerance)
                        & (reverse_global <= native_global + global_tolerance)
                    )
                    for item in range(batch):
                        diagnostic_rows.append(
                            {
                                "trace_type": "continuation_transport_reverse_audit",
                                "timestep": int(step),
                                "batch_item": int(item),
                                "sampler_seed": int(seed),
                                "transport_source_timestep": int(
                                    continuation_transport_source_step[item].cpu()
                                ),
                                "reverse_audit_eligible": int(
                                    reverse_eligible[item].cpu()
                                ),
                                "reverse_audit_rescued": int(
                                    reverse_pass[item].cpu()
                                ),
                                "reverse_applied_angle": float(
                                    reverse_summary["transport_applied_angle"][item].cpu()
                                ),
                                "reverse_norm_relative_error": float(
                                    reverse_summary["transport_norm_relative_error"][item].cpu()
                                ),
                                "native_local_loss": float(native_local[item].cpu()),
                                "reverse_local_loss": float(reverse_local[item].cpu()),
                                "native_global_loss": float(native_global[item].cpu()),
                                "reverse_global_loss": float(reverse_global[item].cpu()),
                                "reverse_correction_norm": float(reverse_norm[item].cpu()),
                            }
                        )
                pred_x0 = _embed_crop_corrections(
                    continuation_base_pred_x0,
                    torch.where(
                        transport_pass.view(-1, 1, 1, 1),
                        transported,
                        native_correction,
                    ),
                    top_left,
                )
                if (
                    continuation_transport_state_space
                    in {
                        "post_calibration_integrated_tangent",
                        "post_calibration_feedback_tangent",
                    }
                ):
                    phase_limit = math.nextafter(math.pi / 2.0, 0.0)
                    increased_phase = torch.clamp(
                        continuation_transport_phase
                        + continuation_transport_angle,
                        max=phase_limit,
                    )
                    if (
                        continuation_transport_state_space
                        == "post_calibration_feedback_tangent"
                    ):
                        feedback_valid = transport_summary["transport_valid"]
                        continuation_transport_phase = feasibility_feedback_phase(
                            continuation_transport_phase,
                            continuation_transport_angle,
                            transport_pass,
                            feedback_valid,
                        )
                    else:
                        continuation_transport_phase = torch.where(
                            transport_pass,
                            increased_phase,
                            continuation_transport_phase,
                        )
                for item in range(batch):
                    diagnostic_rows.append(
                        {
                            "trace_type": "continuation_transport",
                            "timestep": int(step),
                            "batch_item": int(item),
                            "sampler_seed": int(seed),
                            "transport_source_timestep": int(
                                continuation_transport_source_step[item].cpu()
                            ),
                            "transport_active": int(
                                continuation_transport_active[item].cpu()
                            ),
                            "transport_valid": int(
                                transport_summary["transport_valid"][item].cpu()
                            ),
                            "transport_accepted": int(transport_pass[item].cpu()),
                            "transport_angular_distance": float(
                                transport_summary.get(
                                    "transport_angular_distance",
                                    native_correction.new_full((batch,), float("nan")),
                                )[item].cpu()
                            ),
                            "transport_applied_angle": float(
                                transport_summary["transport_applied_angle"][item].cpu()
                            ),
                            "transport_norm_relative_error": float(
                                transport_summary["transport_norm_relative_error"][item].cpu()
                            ),
                            "native_local_loss": float(native_local[item].cpu()),
                            "transport_local_loss": float(transported_local[item].cpu()),
                            "native_global_loss": float(native_global[item].cpu()),
                            "transport_global_loss": float(transported_global[item].cpu()),
                            "transport_correction_norm": float(
                                transported_norm[item].cpu()
                            ),
                            "transport_phase_after": float(
                                continuation_transport_phase[item].cpu()
                            ),
                        }
                    )
            if step in probe_steps and continuation_probe_mode == "random_sets":
                for probe_set in range(int(continuation_probe_sets)):
                    local_derivatives: list[torch.Tensor] = []
                    global_derivatives: list[torch.Tensor] = []
                    valid_probes: list[torch.Tensor] = []
                    norm_errors: list[torch.Tensor] = []
                    for probe_index in range(int(continuation_probes_per_set)):
                        probe_seed = (
                            int(continuation_probe_seed)
                            + int(seed) * 1_000_003
                            + int(step) * 10_009
                            + probe_set * 101
                            + probe_index
                        )
                        tangent, valid = tangent_probe(
                            native_correction,
                            local_mask,
                            seed=probe_seed,
                        )
                        plus, minus = geodesic_pair(
                            native_correction,
                            tangent,
                            angle=float(continuation_probe_angle),
                        )
                        plus_local, plus_global, plus_norm = _continuation_losses(
                            correction_crops=plus,
                            base_pred_x0=continuation_base_pred_x0,
                            sample=sample,
                            timestep=t,
                            previous_timestep=prev_t,
                            step_noise=step_noise,
                            log_variance=global_out["log_variance"],
                            global_model=global_model,
                            local_model=local_model,
                            global_diffusion=global_diffusion,
                            local_diffusion=local_diffusion,
                            background_previous=background_prev,
                            boundary_lock_canvas=boundary_lock_canvas,
                            support_canvases=support_canvases,
                            top_left=top_left,
                            local_target=continuation_local_target,
                            global_target=global_target,
                            local_mask=local_mask,
                        )
                        minus_local, minus_global, minus_norm = _continuation_losses(
                            correction_crops=minus,
                            base_pred_x0=continuation_base_pred_x0,
                            sample=sample,
                            timestep=t,
                            previous_timestep=prev_t,
                            step_noise=step_noise,
                            log_variance=global_out["log_variance"],
                            global_model=global_model,
                            local_model=local_model,
                            global_diffusion=global_diffusion,
                            local_diffusion=local_diffusion,
                            background_previous=background_prev,
                            boundary_lock_canvas=boundary_lock_canvas,
                            support_canvases=support_canvases,
                            top_left=top_left,
                            local_target=continuation_local_target,
                            global_target=global_target,
                            local_mask=local_mask,
                        )
                        denominator = 2.0 * float(continuation_probe_angle)
                        local_derivatives.append((plus_local - minus_local) / denominator)
                        global_derivatives.append((plus_global - minus_global) / denominator)
                        valid_probes.append(valid)
                        target_norm = native_effective_norm.clamp_min(1e-8)
                        norm_errors.append(
                            torch.maximum(
                                (plus_norm - native_effective_norm).abs() / target_norm,
                                (minus_norm - native_effective_norm).abs() / target_norm,
                            )
                        )
                    local_matrix = torch.stack(local_derivatives, dim=1)
                    global_matrix = torch.stack(global_derivatives, dim=1)
                    probe_summary = probe_gradient_summary(
                        local_matrix,
                        global_matrix,
                    )
                    valid_fraction = torch.stack(valid_probes, dim=1).float().mean(dim=1)
                    maximum_norm_error = torch.stack(norm_errors, dim=1).amax(dim=1)
                    for item in range(batch):
                        diagnostic_rows.append(
                            {
                                "trace_type": "continuation_probe",
                                "timestep": int(step),
                                "batch_item": int(item),
                                "sampler_seed": int(seed),
                                "probe_set": int(probe_set),
                                "probe_count": int(continuation_probes_per_set),
                                "probe_angle": float(continuation_probe_angle),
                                "valid_probe_fraction": float(
                                    valid_fraction[item].cpu()
                                ),
                                "maximum_effective_norm_relative_error": float(
                                    maximum_norm_error[item].cpu()
                                ),
                                **{
                                    name: (
                                        int(value[item].cpu())
                                        if value.dtype == torch.bool
                                        else float(value[item].cpu())
                                    )
                                    for name, value in probe_summary.items()
                                },
                            }
                        )
            elif step in probe_steps and continuation_probe_mode == "full_basis":
                tangent_basis, tangent_ranks, outside_fractions = complete_tangent_basis(
                    native_correction,
                    local_mask,
                )
                max_rank = int(tangent_basis.shape[0])
                if max_rank > 0:
                    local_derivatives = []
                    global_derivatives = []
                    norm_errors = []
                    for basis_index in range(max_rank):
                        valid = tangent_ranks > basis_index
                        tangent = tangent_basis[basis_index]
                        plus, minus = geodesic_pair(
                            native_correction,
                            tangent,
                            angle=float(continuation_probe_angle),
                        )
                        valid_view = valid.view(-1, 1, 1, 1)
                        plus = torch.where(valid_view, plus, native_correction)
                        minus = torch.where(valid_view, minus, native_correction)
                        plus_local, plus_global, plus_norm = _continuation_losses(
                            correction_crops=plus,
                            base_pred_x0=continuation_base_pred_x0,
                            sample=sample,
                            timestep=t,
                            previous_timestep=prev_t,
                            step_noise=step_noise,
                            log_variance=global_out["log_variance"],
                            global_model=global_model,
                            local_model=local_model,
                            global_diffusion=global_diffusion,
                            local_diffusion=local_diffusion,
                            background_previous=background_prev,
                            boundary_lock_canvas=boundary_lock_canvas,
                            support_canvases=support_canvases,
                            top_left=top_left,
                            local_target=continuation_local_target,
                            global_target=global_target,
                            local_mask=local_mask,
                        )
                        minus_local, minus_global, minus_norm = _continuation_losses(
                            correction_crops=minus,
                            base_pred_x0=continuation_base_pred_x0,
                            sample=sample,
                            timestep=t,
                            previous_timestep=prev_t,
                            step_noise=step_noise,
                            log_variance=global_out["log_variance"],
                            global_model=global_model,
                            local_model=local_model,
                            global_diffusion=global_diffusion,
                            local_diffusion=local_diffusion,
                            background_previous=background_prev,
                            boundary_lock_canvas=boundary_lock_canvas,
                            support_canvases=support_canvases,
                            top_left=top_left,
                            local_target=continuation_local_target,
                            global_target=global_target,
                            local_mask=local_mask,
                        )
                        denominator = 2.0 * float(continuation_probe_angle)
                        local_derivatives.append(
                            torch.where(valid, (plus_local - minus_local) / denominator, 0.0)
                        )
                        global_derivatives.append(
                            torch.where(valid, (plus_global - minus_global) / denominator, 0.0)
                        )
                        target_norm = native_effective_norm.clamp_min(1e-8)
                        error = torch.maximum(
                            (plus_norm - native_effective_norm).abs() / target_norm,
                            (minus_norm - native_effective_norm).abs() / target_norm,
                        )
                        norm_errors.append(torch.where(valid, error, 0.0))
                    local_matrix = torch.stack(local_derivatives, dim=1)
                    global_matrix = torch.stack(global_derivatives, dim=1)
                    full_summary = probe_gradient_summary(local_matrix, global_matrix)
                    maximum_norm_error = torch.stack(norm_errors, dim=1).amax(dim=1)
                else:
                    zeros = native_correction.new_zeros(batch)
                    maximum_norm_error = zeros
                    full_summary = {
                        "local_gradient_norm": zeros,
                        "global_gradient_norm": zeros,
                        "gradient_cosine": zeros,
                        "pareto_direction_exists": zeros.bool(),
                        "local_balanced_descent_slope": zeros,
                        "global_balanced_descent_slope": zeros,
                        "gradient_valid": zeros.bool(),
                    }
                support_dimensions = local_mask.flatten(1).gt(1e-8).sum(dim=1)
                for item in range(batch):
                    diagnostic_rows.append(
                        {
                            "trace_type": "continuation_full_basis",
                            "timestep": int(step),
                            "batch_item": int(item),
                            "sampler_seed": int(seed),
                            "probe_angle": float(continuation_probe_angle),
                            "support_dimension": int(support_dimensions[item].cpu()),
                            "tangent_dimension": int(tangent_ranks[item].cpu()),
                            "correction_outside_support_fraction": float(
                                outside_fractions[item].cpu()
                            ),
                            "maximum_effective_norm_relative_error": float(
                                maximum_norm_error[item].cpu()
                            ),
                            **{
                                name: (
                                    int(value[item].cpu())
                                    if value.dtype == torch.bool
                                    else float(value[item].cpu())
                                )
                                for name, value in full_summary.items()
                            },
                        }
                    )
                if continuation_repair_mode != "off" and max_rank > 0:
                    local_norm = full_summary["local_gradient_norm"].clamp_min(1e-12)
                    global_norm = full_summary["global_gradient_norm"].clamp_min(1e-12)
                    if continuation_repair_mode == "local_only":
                        coefficient_direction = -local_matrix / local_norm[:, None]
                        repair_valid = tangent_ranks.gt(0) & local_norm.gt(1e-12)
                    elif continuation_repair_mode == "global_only":
                        coefficient_direction = -global_matrix / global_norm[:, None]
                        repair_valid = tangent_ranks.gt(0) & global_norm.gt(1e-12)
                    else:
                        coefficient_direction = -(
                            local_matrix / local_norm[:, None]
                            + global_matrix / global_norm[:, None]
                        )
                        repair_valid = (
                            tangent_ranks.gt(0)
                            & full_summary["gradient_valid"]
                            & full_summary["pareto_direction_exists"]
                        )
                    pixel_direction = torch.einsum(
                        "rbchw,br->bchw",
                        tangent_basis,
                        coefficient_direction,
                    )
                    pixel_direction_norm = torch.linalg.vector_norm(
                        pixel_direction.flatten(1), dim=1
                    )
                    repair_valid = repair_valid & pixel_direction_norm.gt(1e-12)
                    pixel_direction = pixel_direction / pixel_direction_norm.clamp_min(1e-12).view(
                        -1, 1, 1, 1
                    )
                    selected_correction = native_correction.clone()
                    selected_local = native_local.clone()
                    selected_global = native_global.clone()
                    selected_norm = native_effective_norm.clone()
                    accepted_angle = native_correction.new_zeros(batch)
                    accepted = torch.zeros(batch, device=device, dtype=torch.bool)
                    local_required = torch.maximum(
                        native_local.abs() * float(continuation_repair_relative_improvement),
                        native_local.new_full(
                            native_local.shape,
                            float(continuation_repair_absolute_improvement),
                        ),
                    )
                    global_required = torch.maximum(
                        native_global.abs() * float(continuation_repair_relative_improvement),
                        native_global.new_full(
                            native_global.shape,
                            float(continuation_repair_absolute_improvement),
                        ),
                    )
                    for repair_angle in continuation_repair_angles:
                        candidate, _ = geodesic_pair(
                            native_correction,
                            pixel_direction,
                            angle=float(repair_angle),
                        )
                        candidate_local, candidate_global, candidate_norm = _continuation_losses(
                            correction_crops=candidate,
                            base_pred_x0=continuation_base_pred_x0,
                            sample=sample,
                            timestep=t,
                            previous_timestep=prev_t,
                            step_noise=step_noise,
                            log_variance=global_out["log_variance"],
                            global_model=global_model,
                            local_model=local_model,
                            global_diffusion=global_diffusion,
                            local_diffusion=local_diffusion,
                            background_previous=background_prev,
                            boundary_lock_canvas=boundary_lock_canvas,
                            support_canvases=support_canvases,
                            top_left=top_left,
                            local_target=continuation_local_target,
                            global_target=global_target,
                            local_mask=local_mask,
                        )
                        local_pass = candidate_local <= native_local - local_required
                        global_pass = candidate_global <= native_global - global_required
                        if continuation_repair_mode == "local_only":
                            pass_mask = local_pass
                        elif continuation_repair_mode == "global_only":
                            pass_mask = global_pass
                        else:
                            pass_mask = local_pass & global_pass
                        for item in range(batch):
                            diagnostic_rows.append(
                                {
                                    "trace_type": "continuation_repair_trial",
                                    "timestep": int(step),
                                    "batch_item": int(item),
                                    "sampler_seed": int(seed),
                                    "repair_mode": continuation_repair_mode,
                                    "trial_angle": float(repair_angle),
                                    "repair_eligible": int(repair_valid[item].cpu()),
                                    "local_pass": int(local_pass[item].cpu()),
                                    "global_pass": int(global_pass[item].cpu()),
                                    "arm_pass": int(pass_mask[item].cpu()),
                                    "native_local_loss": float(native_local[item].cpu()),
                                    "trial_local_loss": float(candidate_local[item].cpu()),
                                    "trial_delta_local": float(
                                        (candidate_local[item] - native_local[item]).cpu()
                                    ),
                                    "native_global_loss": float(native_global[item].cpu()),
                                    "trial_global_loss": float(candidate_global[item].cpu()),
                                    "trial_delta_global": float(
                                        (candidate_global[item] - native_global[item]).cpu()
                                    ),
                                    "native_correction_norm": float(
                                        native_effective_norm[item].cpu()
                                    ),
                                    "trial_correction_norm": float(candidate_norm[item].cpu()),
                                }
                            )
                        take = repair_valid & ~accepted & pass_mask
                        take_view = take.view(-1, 1, 1, 1)
                        selected_correction = torch.where(
                            take_view, candidate, selected_correction
                        )
                        selected_local = torch.where(
                            take, candidate_local, selected_local
                        )
                        selected_global = torch.where(
                            take, candidate_global, selected_global
                        )
                        selected_norm = torch.where(take, candidate_norm, selected_norm)
                        accepted_angle = torch.where(
                            take,
                            accepted_angle.new_full(accepted_angle.shape, float(repair_angle)),
                            accepted_angle,
                        )
                        accepted = accepted | take
                    pred_x0 = _embed_crop_corrections(
                        continuation_base_pred_x0,
                        selected_correction,
                        top_left,
                    )
                    if continuation_transport_enabled:
                        masked_selected = selected_correction * local_mask.gt(1e-8)
                        selected_direction_norm = torch.linalg.vector_norm(
                            masked_selected.flatten(1), dim=1
                        )
                        selected_unit = masked_selected / selected_direction_norm.clamp_min(
                            1e-8
                        ).view(-1, 1, 1, 1)
                        accepted_view = accepted.view(-1, 1, 1, 1)
                        continuation_transport_target = torch.where(
                            accepted_view,
                            selected_unit,
                            continuation_transport_target,
                        )
                        continuation_transport_tangent = torch.where(
                            accepted_view,
                            pixel_direction,
                            continuation_transport_tangent,
                        )
                        continuation_transport_active = accepted.clone()
                        continuation_transport_angle = torch.where(
                            accepted, accepted_angle, continuation_transport_angle
                        )
                        continuation_transport_phase = torch.where(
                            accepted, accepted_angle, continuation_transport_phase
                        )
                        continuation_transport_source_step = torch.where(
                            accepted,
                            continuation_transport_source_step.new_full(
                                continuation_transport_source_step.shape, int(step)
                            ),
                            continuation_transport_source_step,
                        )
                    for item in range(batch):
                        diagnostic_rows.append(
                            {
                                "trace_type": "continuation_repair",
                                "timestep": int(step),
                                "batch_item": int(item),
                                "sampler_seed": int(seed),
                                "repair_mode": continuation_repair_mode,
                                "repair_eligible": int(repair_valid[item].cpu()),
                                "repair_accepted": int(accepted[item].cpu()),
                                "accepted_angle": float(accepted_angle[item].cpu()),
                                "gradient_cosine": float(
                                    full_summary["gradient_cosine"][item].cpu()
                                ),
                                "native_local_loss": float(native_local[item].cpu()),
                                "selected_local_loss": float(selected_local[item].cpu()),
                                "native_global_loss": float(native_global[item].cpu()),
                                "selected_global_loss": float(selected_global[item].cpu()),
                                "delta_selected_local": float(
                                    (selected_local[item] - native_local[item]).cpu()
                                ),
                                "delta_selected_global": float(
                                    (selected_global[item] - native_global[item]).cpu()
                                ),
                                "native_correction_norm": float(
                                    native_effective_norm[item].cpu()
                                ),
                                "selected_correction_norm": float(selected_norm[item].cpu()),
                            }
                        )

        if (
            continuation_transport_enabled
            and continuation_transport_state_space == "pre_calibration_target"
            and step == 0
        ):
            assert continuation_base_pred_x0 is not None
            assert diagnostic_rows is not None
            patch_size = locals_x0.shape[-1]
            local_mask = (core_crops + ring_crops * float(ring_alpha)).clamp(0.0, 1.0)
            endpoint_native = _crop_batch(
                pred_x0 - continuation_base_pred_x0,
                top_left,
                patch_size,
            )
            endpoint_transport, endpoint_summary = transport_toward_direction(
                endpoint_native,
                continuation_transport_target,
                local_mask,
                continuation_transport_active,
                maximum_angle=continuation_transport_angle,
            )
            endpoint_requested_delta = endpoint_transport - endpoint_native
            endpoint_before = pred_x0.clone()
            pred_x0 = _embed_crop_corrections(
                continuation_base_pred_x0,
                endpoint_transport,
                top_left,
            )
            endpoint_effective_delta = _crop_batch(
                pred_x0 - endpoint_before,
                top_left,
                patch_size,
            )
            endpoint_requested_l2 = torch.linalg.vector_norm(
                endpoint_requested_delta.flatten(1), dim=1
            )
            endpoint_effective_l2 = torch.linalg.vector_norm(
                endpoint_effective_delta.flatten(1), dim=1
            )
            endpoint_effective_max = endpoint_effective_delta.abs().flatten(1).amax(dim=1)
            endpoint_above_gray_quantum = (
                endpoint_effective_delta.abs().flatten(1) >= (1.0 / 127.5)
            ).sum(dim=1)
            for item in range(batch):
                diagnostic_rows.append(
                    {
                        "trace_type": "continuation_transport_endpoint",
                        "timestep": 0,
                        "batch_item": int(item),
                        "sampler_seed": int(seed),
                        "transport_source_timestep": int(
                            continuation_transport_source_step[item].cpu()
                        ),
                        "transport_active": int(
                            continuation_transport_active[item].cpu()
                        ),
                        "transport_valid": int(
                            endpoint_summary["transport_valid"][item].cpu()
                        ),
                        "transport_applied_angle": float(
                            endpoint_summary["transport_applied_angle"][item].cpu()
                        ),
                        "transport_norm_relative_error": float(
                            endpoint_summary["transport_norm_relative_error"][item].cpu()
                        ),
                        "transport_requested_delta_l2": float(
                            endpoint_requested_l2[item].cpu()
                        ),
                        "transport_effective_delta_l2": float(
                            endpoint_effective_l2[item].cpu()
                        ),
                        "transport_effective_delta_max": float(
                            endpoint_effective_max[item].cpu()
                        ),
                        "transport_effective_delta_gray_max": float(
                            (127.5 * endpoint_effective_max[item]).cpu()
                        ),
                        "transport_effective_pixels_above_gray_quantum": int(
                            endpoint_above_gray_quantum[item].cpu()
                        ),
                    }
                )

        mean, _, _ = global_diffusion.q_posterior_mean_variance(
            x_start=pred_x0,
            x_t=sample,
            t=t,
        )
        nonzero_mask = (t != 0).float().view(batch, 1, 1, 1)
        sample = mean + nonzero_mask * torch.exp(
            0.5 * global_out["log_variance"]
        ) * step_noise
        if float(boundary_lock_canvas.max().detach().cpu()) > 0:
            sample = (
                sample * (1.0 - boundary_lock_canvas)
                + background_prev * boundary_lock_canvas
            )
        sample = sample * support_canvases + background_prev * (1.0 - support_canvases)

    if rccp_mode != "off" and diagnostic_rows is not None:
        assert rccp_groups is not None
        safe_counts = rccp_counts.clamp_min(1.0)
        for item in range(batch):
            row: dict[str, Any] = {
                "trace_type": "rccp_summary",
                "batch_item": int(item),
                "rccp_mode": rccp_mode,
                "rccp_group_key": rccp_groups[item].key,
                "rccp_active_steps": int(rccp_counts[item].detach().cpu()),
                "rccp_reference_quantile": float(
                    rccp_reference_quantiles[item].detach().cpu()
                ),
                "rccp_rank": int(rccp_groups[item].rank),
            }
            row.update(
                {
                    f"{name}_mean": float(
                        (values[item] / safe_counts[item]).detach().cpu()
                    )
                    for name, values in rccp_sums.items()
                }
            )
            diagnostic_rows.append(row)

    sample = sample.clamp(-1.0, 1.0)
    if residual_transition_harmonic_operators is not None:
        sample = _project_x0_with_harmonic_extension(
            sample,
            backgrounds,
            residual_transition_harmonic_operators,
        )
    elif residual_transition_envelopes is not None:
        sample = _project_x0_to_residual_transition(
            sample,
            backgrounds,
            residual_transition_envelopes,
            residual_transition_source_indices,
        )
    if carrier_projection_enabled:
        strengths = _carrier_strength_tensor(
            sample=sample,
            scalar_strength=carrier_residual_strength,
            item_strengths=carrier_residual_strengths,
        )
        projected = backgrounds + strengths * (sample - backgrounds)
        sample = (
            sample * (1.0 - support_canvases)
            + projected * support_canvases
        )
    if (
        continuation_transport_enabled
        and continuation_transport_state_space
        in {
            "post_calibration_integrated_tangent",
            "post_calibration_feedback_tangent",
        }
    ):
        assert diagnostic_rows is not None
        patch_size = locals_x0.shape[-1]
        local_mask = (core_crops + ring_crops * float(ring_alpha)).clamp(0.0, 1.0)
        calibrated_native = _crop_batch(
            sample - backgrounds,
            top_left,
            patch_size,
        )
        calibrated_transport, calibrated_summary = transport_along_tangent(
            calibrated_native,
            continuation_transport_tangent,
            local_mask,
            continuation_transport_active,
            angle=continuation_transport_phase,
        )
        calibrated_before = sample.clone()
        sample = _embed_crop_corrections(
            sample,
            calibrated_transport - calibrated_native,
            top_left,
        )
        calibrated_effective_delta = _crop_batch(
            sample - calibrated_before,
            top_left,
            patch_size,
        )
        calibrated_requested_delta = calibrated_transport - calibrated_native
        calibrated_requested_l2 = torch.linalg.vector_norm(
            calibrated_requested_delta.flatten(1), dim=1
        )
        calibrated_effective_l2 = torch.linalg.vector_norm(
            calibrated_effective_delta.flatten(1), dim=1
        )
        calibrated_effective_max = calibrated_effective_delta.abs().flatten(1).amax(dim=1)
        calibrated_above_gray_quantum = (
            calibrated_effective_delta.abs().flatten(1) >= (1.0 / 127.5)
        ).sum(dim=1)
        for item in range(batch):
            diagnostic_rows.append(
                {
                    "trace_type": "continuation_transport_endpoint",
                    "timestep": 0,
                    "batch_item": int(item),
                    "sampler_seed": int(seed),
                    "transport_state_space": continuation_transport_state_space,
                    "transport_source_timestep": int(
                        continuation_transport_source_step[item].cpu()
                    ),
                    "transport_active": int(
                        continuation_transport_active[item].cpu()
                    ),
                    "transport_valid": int(
                        calibrated_summary["transport_valid"][item].cpu()
                    ),
                    "transport_applied_angle": float(
                        calibrated_summary["transport_applied_angle"][item].cpu()
                    ),
                    "transport_norm_relative_error": float(
                        calibrated_summary["transport_norm_relative_error"][item].cpu()
                    ),
                    "transport_requested_delta_l2": float(
                        calibrated_requested_l2[item].cpu()
                    ),
                    "transport_effective_delta_l2": float(
                        calibrated_effective_l2[item].cpu()
                    ),
                    "transport_effective_delta_max": float(
                        calibrated_effective_max[item].cpu()
                    ),
                    "transport_effective_delta_gray_max": float(
                        (127.5 * calibrated_effective_max[item]).cpu()
                    ),
                    "transport_effective_pixels_above_gray_quantum": int(
                        calibrated_above_gray_quantum[item].cpu()
                    ),
                }
            )
    return sample.clamp(-1.0, 1.0)


@torch.inference_mode()
def _local_repaint_batch(
    *,
    local_model: torch.nn.Module,
    local_diffusion: Any,
    background_crops: torch.Tensor,
    support_masks: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Sample one Local-DDPM prior while restoring known background each step.

    This is a RePaint-style single-prior baseline. It intentionally omits
    forward/backward resampling jumps so that its sampling budget matches ASCR.
    """
    if background_crops.shape != support_masks.shape:
        raise ValueError("background_crops and support_masks must have matching shapes")
    device = background_crops.device
    batch = background_crops.shape[0]
    total_steps = int(local_diffusion.num_timesteps)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    background_noise = torch.randn(
        background_crops.shape, device=device, generator=generator
    )
    timestep = torch.full(
        (batch,), total_steps - 1, device=device, dtype=torch.long
    )
    sample = local_diffusion.q_sample(
        background_crops, timestep, noise=background_noise
    )
    random_inside = torch.randn(sample.shape, device=device, generator=generator)
    sample = sample * (1.0 - support_masks) + random_inside * support_masks

    for step in reversed(range(total_steps)):
        t = torch.full((batch,), step, device=device, dtype=torch.long)
        local_out = local_diffusion.p_mean_variance(
            local_model,
            sample,
            t,
            clip_denoised=True,
            model_kwargs={},
        )
        mean, _, _ = local_diffusion.q_posterior_mean_variance(
            x_start=local_out["pred_xstart"],
            x_t=sample,
            t=t,
        )
        step_noise = torch.randn(sample.shape, device=device, generator=generator)
        nonzero_mask = (t != 0).float().view(batch, 1, 1, 1)
        sample = mean + nonzero_mask * torch.exp(
            0.5 * local_out["log_variance"]
        ) * step_noise

        if step > 0:
            prev_t = torch.full((batch,), step - 1, device=device, dtype=torch.long)
            background_prev = local_diffusion.q_sample(
                background_crops,
                prev_t,
                noise=background_noise,
            )
        else:
            background_prev = background_crops
        sample = sample * support_masks + background_prev * (1.0 - support_masks)

    return sample.clamp(-1.0, 1.0)
