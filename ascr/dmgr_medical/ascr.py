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
    topk_small_area_threshold: float = 100.0,
    topk_large_area_threshold: float = 400.0,
    topk_small_fraction: float = 0.10,
    topk_medium_fraction: float = 0.05,
    topk_large_fraction: float = 0.03,
    count_weight: float = 0.25,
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
            guided_count = (
                torch.sigmoid(
                    (guided_response - threshold.detach())
                    / max(float(topk_temperature), eps)
                )
                * target_guide
            ).sum()
            target_count = (
                torch.sigmoid(
                    (local_response - threshold.detach())
                    / max(float(topk_temperature), eps)
                )
                * target_guide
            ).sum().detach().clamp_min(1.0)
            count_loss = ((guided_count - target_count) / target_count) ** 2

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
            target_contrast = torch.as_tensor(
                float(contrast_target),
                device=guided.device,
                dtype=guided.dtype,
            )
        contrast_loss = (guided_contrast - target_contrast) ** 2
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

        loss = (
            float(hf_weight) * hf_loss
            + float(count_weight) * count_loss
            + float(dc_weight) * dc_loss
            + float(x0_target_weight) * x0_target_loss
            + float(calibrated_x0_weight) * calibrated_x0_loss
            + float(contrast_weight) * contrast_loss
            + float(boundary_preserve_weight) * boundary_preserve_loss
            + float(edge_preserve_weight) * boundary_preserve_loss
            + float(edge_laplacian_weight) * edge_laplacian_loss
            + float(dark_halo_weight) * dark_halo_loss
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

    guided_step = guided.detach() - (
        float(step_size)
        * guide_scale.detach()
        * masked_grad.detach()
        / grad_scale.detach()
    )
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
    ascr_count_weight: float = 0.25,
    ascr_calibrated_x0_weight: float = 0.0,
    ascr_contrast_weight: float = 0.0,
    ascr_contrast_target: float | None = None,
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
    ascr_adaptive_topk: bool = False,
    ascr_topk_small_area_threshold: float = 100.0,
    ascr_topk_large_area_threshold: float = 400.0,
    ascr_topk_small_fraction: float = 0.10,
    ascr_topk_medium_fraction: float = 0.05,
    ascr_topk_large_fraction: float = 0.03,
) -> torch.Tensor:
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
        for item, (top, left) in enumerate(top_left):
            patch_size = locals_x0.shape[-1]
            bottom = top + patch_size
            right = left + patch_size
            global_crop = pred_x0[item : item + 1, :, top:bottom, left:right]
            local_pred = local_out["pred_xstart"][item : item + 1]
            core = core_crops[item : item + 1]
            ring = ring_crops[item : item + 1]
            anatomy_gate = torch.exp(
                -float(anatomy_gate_gamma)
                * anatomy_rho_crops[item : item + 1].clamp(0.0, 1.0)
            ).clamp(0.0, 1.0)
            alpha = (core + ring * ring_alpha).clamp(0.0, 1.0) * factor * anatomy_gate
            rectified = _ascr_score_rectify(
                global_crop,
                local_pred,
                alpha,
                core * factor * anatomy_gate,
                step_size=ascr_step_size,
                hf_weight=ascr_hf_weight,
                sparse_boost=ascr_sparse_boost,
                dc_weight=ascr_dc_weight,
                x0_target_weight=ascr_x0_target_weight,
                topk_fraction=ascr_topk_fraction,
                topk_min_pixels=ascr_topk_min_pixels,
                topk_max_pixels=ascr_topk_max_pixels,
                topk_temperature=ascr_topk_temperature,
                adaptive_topk=ascr_adaptive_topk,
                topk_small_area_threshold=ascr_topk_small_area_threshold,
                topk_large_area_threshold=ascr_topk_large_area_threshold,
                topk_small_fraction=ascr_topk_small_fraction,
                topk_medium_fraction=ascr_topk_medium_fraction,
                topk_large_fraction=ascr_topk_large_fraction,
                count_weight=ascr_count_weight,
                calibrated_x0_weight=ascr_calibrated_x0_weight,
                contrast_weight=ascr_contrast_weight,
                contrast_target=ascr_contrast_target,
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
            )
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
