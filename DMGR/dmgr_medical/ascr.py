"""ASCR score-level rectification and trajectory sampling."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F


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
    ascr_step_schedule: str = "constant",
    diagnostic_timesteps: set[int] | None = None,
    diagnostic_rows: list[dict[str, float | int]] | None = None,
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
    device = backgrounds.device
    batch = backgrounds.shape[0]
    total_steps = int(global_diffusion.num_timesteps)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    background_noise = torch.randn(backgrounds.shape, device=device, generator=generator)
    local_noise = torch.randn(locals_x0.shape, device=device, generator=generator)
    timestep = torch.full((batch,), total_steps - 1, device=device, dtype=torch.long)
    sample = global_diffusion.q_sample(backgrounds, timestep, noise=background_noise)
    random_inside = torch.randn(sample.shape, device=device, generator=generator)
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

    for step in reversed(range(total_steps)):
        t = torch.full((batch,), step, device=device, dtype=torch.long)
        global_out = global_diffusion.p_mean_variance(
            global_model,
            sample,
            t,
            clip_denoised=True,
            model_kwargs={},
        )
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
        pred_x0 = pred_x0.clamp(-1.0, 1.0)
        mean, _, _ = global_diffusion.q_posterior_mean_variance(
            x_start=pred_x0,
            x_t=sample,
            t=t,
        )
        step_noise = torch.randn(sample.shape, device=device, generator=generator)
        nonzero_mask = (t != 0).float().view(batch, 1, 1, 1)
        sample = mean + nonzero_mask * torch.exp(0.5 * global_out["log_variance"]) * step_noise

        if step > 0:
            prev_t = torch.full((batch,), step - 1, device=device, dtype=torch.long)
            background_prev = global_diffusion.q_sample(
                backgrounds,
                prev_t,
                noise=background_noise,
            )
        else:
            background_prev = backgrounds
        if float(boundary_lock_canvas.max().detach().cpu()) > 0:
            sample = (
                sample * (1.0 - boundary_lock_canvas)
                + background_prev * boundary_lock_canvas
            )
        sample = sample * support_canvases + background_prev * (1.0 - support_canvases)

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
