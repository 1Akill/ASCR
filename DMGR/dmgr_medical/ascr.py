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
    topk_fraction: float = 0.05,
    topk_min_pixels: int = 8,
    topk_max_pixels: int = 64,
    topk_temperature: float = 0.05,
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
        active = guide > eps

        guided = global_crop.detach().clone().requires_grad_(True)

        local_hf = _high_pass(local_target)
        guided_hf = _high_pass(guided)
        guided_response = _ascr_positive_response(guided_hf) * guide
        local_response = _ascr_positive_response(local_hf) * guide
        if float(local_response.amax().detach().cpu()) <= eps:
            hf_loss = torch.zeros((), device=guided.device, dtype=guided.dtype)
            count_loss = torch.zeros((), device=guided.device, dtype=guided.dtype)
        else:
            sparse_weight, threshold = _ascr_soft_topk_weights(
                local_response,
                guide,
                topk_fraction=topk_fraction,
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
            guided_count = (
                torch.sigmoid(
                    (guided_response - threshold.detach())
                    / max(float(topk_temperature), eps)
                )
                * guide
            ).sum()
            target_count = (
                torch.sigmoid(
                    (local_response - threshold.detach())
                    / max(float(topk_temperature), eps)
                )
                * guide
            ).sum().detach().clamp_min(1.0)
            count_loss = ((guided_count - target_count) / target_count) ** 2

        core_denom = core.sum().clamp_min(eps)
        guided_core_mean = (guided * core).sum() / core_denom
        local_core_mean = (local_target * core).sum().detach() / core_denom
        dc_loss = (guided_core_mean - local_core_mean) ** 2

        loss = (
            float(hf_weight) * hf_loss
            + float(count_weight) * count_loss
            + float(dc_weight) * dc_loss
        )
        (grad,) = torch.autograd.grad(loss, guided, allow_unused=False)
        masked_grad = grad * active.to(dtype=grad.dtype)
        active_grad = masked_grad[active]
        if active_grad.numel() == 0:
            return global_crop
        grad_scale = active_grad.abs().mean().clamp_min(eps)
        guide_scale = guide.amax().clamp_min(eps)

    guided_step = guided.detach() - (
        float(step_size)
        * guide_scale.detach()
        * masked_grad.detach()
        / grad_scale.detach()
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
        sample = sample * support_canvases + background_prev * (1.0 - support_canvases)

    return sample.clamp(-1.0, 1.0)
