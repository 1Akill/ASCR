#!/usr/bin/env python
"""Trajectory-level Global/Local rectified synthesis pilot.

This is a minimal no-retraining sampler for the original Global anatomy +
Local lesion idea. It conditions a Global DDPM trajectory on frozen generated
backgrounds and injects Local branch predictions into the lesion support during
each denoising step.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.sampling import build_ema_model, load_ema_package
from dmgr_medical.calc_metrics import (
    calc_spot_metrics,
    topk_bright_mask,
)
from dmgr_medical.stratification import (
    CLINICAL_METADATA_COLUMNS,
    manifest_metadata_by_path,
)
from scripts.compose_synthetic_dataset import (
    _bbox,
    _lesion_mask,
    _match_local_intensity,
    _read_gray,
    _save_gray,
    _sha256,
    _signal_preserving_rectification_v3,
    _soft_alpha,
    _valid_insert_locations,
)


EVAL_BOUNDARY_WIDTH = 5


def _paths(directory: Path) -> list[Path]:
    root = directory / "samples" if (directory / "samples").is_dir() else directory
    paths = sorted(root.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG files found in {directory}")
    return paths


def _source_records_from_directory(
    directory: Path,
    *,
    manifest: Path | None,
    kind: str,
    split: str,
) -> list[dict[str, Any]]:
    metadata_by_path = (
        manifest_metadata_by_path(manifest, kind=kind, split=split)
        if manifest is not None
        else {}
    )
    records: list[dict[str, Any]] = []
    for path in _paths(directory):
        resolved = path.resolve()
        records.append(
            {
                "path": resolved,
                "metadata": metadata_by_path.get(str(resolved), {}),
            }
        )
    return records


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


def _soft_core_alpha(
    core: np.ndarray,
    *,
    mode: str,
    sigma: float,
    power: float,
    alpha_min: float,
    alpha_max: float,
) -> np.ndarray:
    """Build a continuous alpha map for lesion-core injection."""
    if not core.any():
        return np.zeros(core.shape, dtype=np.float32)
    if mode == "gaussian":
        alpha = cv2.GaussianBlur(
            core.astype(np.float32),
            (0, 0),
            sigmaX=max(float(sigma), 1e-6),
            sigmaY=max(float(sigma), 1e-6),
        )
    elif mode == "distance":
        dist = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 3)
        maximum = float(dist.max())
        alpha = dist / maximum if maximum > 0 else dist
    else:
        raise ValueError("soft_alpha_mode must be 'gaussian' or 'distance'")
    maximum = float(alpha.max())
    if maximum > 0:
        alpha = alpha / maximum
    alpha = np.power(np.clip(alpha, 0.0, 1.0), max(float(power), 1e-6))
    alpha = alpha_min + (alpha_max - alpha_min) * alpha
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _ring_from_core(core: np.ndarray, width: int) -> np.ndarray:
    if width <= 0 or not core.any():
        return np.zeros(core.shape, dtype=np.float32)
    kernel = np.ones((width * 2 + 1, width * 2 + 1), dtype=np.uint8)
    dilated = cv2.dilate(core.astype(np.uint8), kernel) > 0
    ring = dilated & ~core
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


def _gaussian_blur_tensor(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return tensor
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=tensor.device, dtype=tensor.dtype)
    kernel = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = tensor.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    blurred = F.conv2d(tensor, horizontal, padding=(0, radius), groups=channels)
    return F.conv2d(blurred, vertical, padding=(radius, 0), groups=channels)


def _stats_match(
    local: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if float(weight.sum().detach().cpu()) <= eps:
        return local
    denom = weight.sum(dim=(2, 3), keepdim=True).clamp_min(eps)
    mu_l = (local * weight).sum(dim=(2, 3), keepdim=True) / denom
    mu_t = (target * weight).sum(dim=(2, 3), keepdim=True) / denom
    var_l = (((local - mu_l) ** 2) * weight).sum(dim=(2, 3), keepdim=True) / denom
    var_t = (((target - mu_t) ** 2) * weight).sum(dim=(2, 3), keepdim=True) / denom
    return mu_t + torch.sqrt(var_t + eps) / torch.sqrt(var_l + eps) * (local - mu_l)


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
        core_active = core > eps

        # Optimize full crop, not just HF
        guided = global_crop.detach().clone().requires_grad_(True)

        # HF components for sparse topk loss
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
                torch.sigmoid((guided_response - threshold.detach()) / max(float(topk_temperature), eps))
                * guide
            ).sum()
            target_count = (
                torch.sigmoid((local_response - threshold.detach()) / max(float(topk_temperature), eps))
                * guide
            ).sum().detach().clamp_min(1.0)
            count_loss = ((guided_count - target_count) / target_count) ** 2

        # DC loss: match core mean intensity to local target
        core_denom = core.sum().clamp_min(eps)
        guided_core_mean = (guided * core).sum() / core_denom
        local_core_mean = (local_target * core).sum().detach() / core_denom
        dc_loss = ((guided_core_mean - local_core_mean) ** 2)

        loss = float(hf_weight) * hf_loss + float(count_weight) * count_loss + float(dc_weight) * dc_loss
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
    legacy_blend_crops: torch.Tensor,
    core_crops: torch.Tensor,
    ring_crops: torch.Tensor,
    soft_alpha_crops: torch.Tensor,
    anatomy_rho_crops: torch.Tensor,
    support_canvases: torch.Tensor,
    posterior_ring_canvases: torch.Tensor,
    top_left: list[tuple[int, int]],
    seed: int,
    injection_mode: str,
    anatomy_gate_gamma: float,
    ring_alpha: float,
    lambda_min: float,
    lambda_max: float,
    lambda_power: float,
    lambda_schedule: str,
    lambda_switch_frac: float,
    stats_match: bool,
    posterior_cleanup: bool,
    posterior_cleanup_mode: str,
    posterior_ring_alpha: float,
    posterior_blur_sigma: float,
    posterior_cleanup_start_frac: float,
    posterior_cleanup_end_frac: float,
    posterior_smooth_iters: int,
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
            soft_alpha = soft_alpha_crops[item : item + 1]
            anatomy_gate = torch.exp(
                -float(anatomy_gate_gamma)
                * anatomy_rho_crops[item : item + 1].clamp(0.0, 1.0)
            ).clamp(0.0, 1.0)
            if stats_match:
                match_weight = (core + ring).clamp(0.0, 1.0)
                local_pred = _stats_match(local_pred, global_crop, match_weight)
            if injection_mode == "legacy_blend":
                alpha = legacy_blend_crops[item : item + 1] * factor * anatomy_gate
                rectified = global_crop * (1.0 - alpha) + local_pred * alpha
            elif injection_mode == "core_only":
                alpha = core * factor * anatomy_gate
                rectified = global_crop * (1.0 - alpha) + local_pred * alpha
            elif injection_mode == "core_ring":
                alpha = (core + ring * ring_alpha * factor).clamp(0.0, 1.0) * anatomy_gate
                rectified = global_crop * (1.0 - alpha) + local_pred * alpha
            elif injection_mode == "hf_residual":
                hf_residual = _high_pass(local_pred) - _high_pass(global_crop)
                rectified = global_crop + core * factor * anatomy_gate * hf_residual
            elif injection_mode == "hf_residual_ring":
                hf_residual = _high_pass(local_pred) - _high_pass(global_crop)
                alpha = (core + ring * ring_alpha).clamp(0.0, 1.0) * factor * anatomy_gate
                rectified = global_crop + alpha * hf_residual
            elif injection_mode == "soft_alpha_core":
                alpha = soft_alpha * factor * anatomy_gate
                rectified = global_crop * (1.0 - alpha) + local_pred * alpha
            elif injection_mode == "soft_alpha_core_ring":
                alpha = (soft_alpha + ring * ring_alpha * factor).clamp(0.0, 1.0) * anatomy_gate
                rectified = global_crop * (1.0 - alpha) + local_pred * alpha
            elif injection_mode == "ascr_score_rect":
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
            else:
                raise ValueError(f"Unsupported injection mode: {injection_mode}")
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
        progress = 1.0 if total_steps <= 1 else 1.0 - float(step) / float(total_steps - 1)
        cleanup_active = (
            posterior_cleanup
            and posterior_cleanup_start_frac <= progress <= posterior_cleanup_end_frac
        )
        if cleanup_active:
            ring = posterior_ring_canvases.clamp(0.0, 1.0)
            if posterior_cleanup_mode == "ring_bg_blend":
                cleanup_target = background_prev
                cleanup_alpha = (ring * posterior_ring_alpha).clamp(0.0, 1.0)
                sample = sample * (1.0 - cleanup_alpha) + cleanup_target * cleanup_alpha
            elif posterior_cleanup_mode == "ring_blur":
                cleanup_target = _gaussian_blur_tensor(sample, posterior_blur_sigma)
                cleanup_alpha = (ring * posterior_ring_alpha).clamp(0.0, 1.0)
                sample = sample * (1.0 - cleanup_alpha) + cleanup_target * cleanup_alpha
            elif posterior_cleanup_mode == "ring_lap_smooth":
                cleanup_alpha = (ring * posterior_ring_alpha).clamp(0.0, 1.0)
                for _ in range(max(1, int(posterior_smooth_iters))):
                    cleanup_target = _gaussian_blur_tensor(sample, posterior_blur_sigma)
                    sample = sample * (1.0 - cleanup_alpha) + cleanup_target * cleanup_alpha
            else:
                raise ValueError(
                    "posterior_cleanup_mode must be 'ring_blur', "
                    "'ring_bg_blend', or 'ring_lap_smooth'"
                )
        sample = sample * support_canvases + background_prev * (1.0 - support_canvases)

    return sample.clamp(-1.0, 1.0)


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
    blend_mode: str,
    injection_mode: str,
    ring_width: int,
    posterior_ring_width: int,
    soft_alpha_mode: str,
    soft_alpha_sigma: float,
    soft_alpha_power: float,
    soft_alpha_min: float,
    soft_alpha_max: float,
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
        background = _read_gray(background_path)
        tissue_mask = background > tissue_threshold if anatomy_complexity_tissue_mask else None
        anatomy_rho_full = _anatomical_complexity_map(
            background,
            tissue_mask=tissue_mask,
            window_size=anatomy_complexity_window,
        )
        local = _read_gray(local_path)
        lesion = _lesion_mask(local)
        alpha = _soft_alpha(lesion, dilate=alpha_dilate, blur_sigma=alpha_blur_sigma)
        support = alpha > 0.01
        injection_ring = _soft_ring(lesion, support, ring_width)
        posterior_ring = _boundary_ring(support, posterior_ring_width)
        eval_ring = _boundary_ring(support, EVAL_BOUNDARY_WIDTH)
        soft_core_alpha = _soft_core_alpha(
            lesion,
            mode=soft_alpha_mode,
            sigma=soft_alpha_sigma,
            power=soft_alpha_power,
            alpha_min=soft_alpha_min,
            alpha_max=soft_alpha_max,
        )
        soft_core_alpha = (soft_core_alpha * support.astype(np.float32)).astype(np.float32)
        if blend_mode == "soft":
            blend = alpha.astype(np.float32)
        elif blend_mode == "core":
            blend = lesion.astype(np.float32)
        else:
            raise ValueError("blend_mode must be 'soft' or 'core'")
        top, left = _valid_insert_locations(
            background,
            local.shape[0],
            rng,
            tissue_threshold=tissue_threshold,
            min_tissue_fraction=min_tissue_fraction,
            attempts=max_location_attempts,
        )
        region = background[top : top + local.shape[0], left : left + local.shape[1]]
        anatomy_rho = anatomy_rho_full[top : top + local.shape[0], left : left + local.shape[1]]
        adjusted_local = _match_local_intensity(local, region, lesion)
        records.append(
            {
                "index": index,
                "background_path": background_path,
                "local_path": local_path,
                "background": background,
                "adjusted_local": adjusted_local.astype(np.uint8),
                "lesion": lesion,
                "alpha": alpha.astype(np.float32),
                "blend": blend,
                "core": lesion.astype(np.float32),
                "ring": injection_ring.astype(np.float32),
                "eval_ring": eval_ring.astype(np.float32),
                "posterior_ring": posterior_ring.astype(np.float32),
                "soft_core_alpha": soft_core_alpha.astype(np.float32),
                "anatomy_rho": anatomy_rho.astype(np.float32),
                "support": support,
                "top": int(top),
                "left": int(left),
                "background_metadata": background_record.get("metadata", {}),
                "local_metadata": local_record.get("metadata", {}),
            }
        )
    return records


def _final_boundary_cleanup(
    image: np.ndarray,
    background: np.ndarray,
    support: np.ndarray,
    *,
    top: int,
    left: int,
    width: int,
    alpha: float,
    strength: float,
) -> np.ndarray:
    cleaned = image.astype(np.float32).copy()
    size = support.shape[0]
    patch = cleaned[top : top + size, left : left + size]
    bg_patch = background[top : top + size, left : left + size].astype(np.float32)
    ring = _boundary_ring(support, width)
    ring_alpha = np.clip(ring * alpha * strength, 0.0, 1.0)
    patch = patch * (1.0 - ring_alpha) + bg_patch * ring_alpha
    patch = patch * support.astype(np.float32) + bg_patch * (1.0 - support.astype(np.float32))
    cleaned[top : top + size, left : left + size] = patch
    return np.round(cleaned).clip(0, 255).astype(np.uint8)


def _final_ring_lap_cleanup(
    image: np.ndarray,
    background: np.ndarray,
    support: np.ndarray,
    *,
    top: int,
    left: int,
    width: int,
    alpha: float,
    blur_sigma: float,
    smooth_iters: int,
    strength: float,
) -> np.ndarray:
    cleaned = image.astype(np.float32).copy()
    size = support.shape[0]
    patch = cleaned[top : top + size, left : left + size]
    bg_patch = background[top : top + size, left : left + size].astype(np.float32)
    support_float = support.astype(np.float32)
    ring = _boundary_ring(support, width)
    ring_alpha = np.clip(ring * alpha * strength, 0.0, 1.0)
    for _ in range(max(1, int(smooth_iters))):
        smoothed = cv2.GaussianBlur(
            patch,
            (0, 0),
            sigmaX=max(float(blur_sigma), 1e-6),
            sigmaY=max(float(blur_sigma), 1e-6),
        )
        patch = patch * (1.0 - ring_alpha) + smoothed * ring_alpha
        patch = patch * support_float + bg_patch * (1.0 - support_float)
    cleaned[top : top + size, left : left + size] = patch
    return np.round(cleaned).clip(0, 255).astype(np.uint8)


def _final_v3d_cleanup(
    image: np.ndarray,
    lesion: np.ndarray,
    support: np.ndarray,
    *,
    top: int,
    left: int,
    width: int,
    cleanup_weight: float,
    restore_contrast: bool,
    restore_high_frequency: bool,
) -> np.ndarray:
    cleaned = image.astype(np.float32).copy()
    size = lesion.shape[0]
    patch = cleaned[top : top + size, left : left + size]
    patch_clean = _signal_preserving_rectification_v3(
        patch,
        lesion,
        support,
        cleanup_weight=cleanup_weight,
        ring_width=width,
        restore_contrast=restore_contrast,
        restore_high_frequency=restore_high_frequency,
    )
    cleaned[top : top + size, left : left + size] = patch_clean
    return np.round(cleaned).clip(0, 255).astype(np.uint8)


def _core_restore_alpha(
    lesion: np.ndarray,
    support: np.ndarray,
    *,
    erode: int,
    feather_sigma: float,
) -> np.ndarray:
    lesion_mask = lesion.astype(bool)
    if not lesion_mask.any():
        return np.zeros(lesion.shape, dtype=np.float32)
    boundary = _boundary_ring(support.astype(bool), EVAL_BOUNDARY_WIDTH) > 0
    safe_lesion = lesion_mask & ~boundary
    if not safe_lesion.any():
        return np.zeros(lesion.shape, dtype=np.float32)

    if erode > 0:
        kernel = np.ones((3, 3), dtype=np.uint8)
        core = cv2.erode(
            lesion_mask.astype(np.uint8),
            kernel,
            iterations=int(erode),
        ) > 0
        core &= safe_lesion
    else:
        core = safe_lesion.copy()
    if not core.any():
        dist = cv2.distanceTransform(safe_lesion.astype(np.uint8), cv2.DIST_L2, 3)
        maximum = float(dist.max())
        core = safe_lesion & (dist >= maximum - 1e-6) if maximum > 0 else safe_lesion
    alpha = core.astype(np.float32)
    if feather_sigma > 0 and alpha.any():
        alpha = cv2.GaussianBlur(
            alpha,
            (0, 0),
            sigmaX=max(float(feather_sigma), 1e-6),
            sigmaY=max(float(feather_sigma), 1e-6),
        )
        alpha *= safe_lesion.astype(np.float32)
        maximum = float(alpha.max())
        if maximum > 0:
            alpha /= maximum
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _restore_reference(
    patch: np.ndarray,
    lesion: np.ndarray,
    support: np.ndarray,
    *,
    use_ring_mean: bool,
) -> tuple[float, float]:
    lesion_mask = lesion.astype(bool)
    ring = (_boundary_ring(support.astype(bool), EVAL_BOUNDARY_WIDTH) > 0) & ~lesion_mask
    lesion_values = patch[lesion_mask].astype(np.float32) / 255.0
    ring_values = patch[ring].astype(np.float32) / 255.0
    if lesion_values.size == 0 or ring_values.size == 0:
        return 0.0, 0.0
    ring_ref = float(np.mean(ring_values) if use_ring_mean else np.median(ring_values))
    return float(np.mean(lesion_values) - ring_ref), ring_ref


def _clip_core_candidate(
    candidate: np.ndarray,
    patch: np.ndarray,
    lesion: np.ndarray,
    *,
    max_delta: float,
    clip_percentile: float,
) -> np.ndarray:
    if 0.0 < clip_percentile < 100.0 and lesion.any():
        high = float(np.percentile(patch[lesion], clip_percentile))
        high += float(max_delta) * 255.0
        candidate = np.minimum(candidate, high)
    return candidate


def _apply_core_contrast_restore(
    image: np.ndarray,
    row: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, float]]:
    size = row["lesion"].shape[0]
    top, left = row["top"], row["left"]
    patch = image[top : top + size, left : left + size].astype(np.float32)
    background_patch = row["background"][top : top + size, left : left + size].astype(
        np.float32
    )
    lesion = row["lesion"].astype(bool)
    support = row["support"].astype(bool)
    boundary = _boundary_ring(support, EVAL_BOUNDARY_WIDTH) > 0
    alpha = _core_restore_alpha(
        lesion,
        support,
        erode=args.core_contrast_erode,
        feather_sigma=args.core_contrast_feather_sigma,
    )
    pre_contrast, ring_ref = _restore_reference(
        patch,
        lesion,
        support,
        use_ring_mean=(
            bool(args.core_contrast_use_ring_mean)
            and not bool(args.core_contrast_eval_aligned)
        ),
    )
    metrics = {
        "pre_restore_contrast": pre_contrast,
        "post_restore_contrast": pre_contrast,
        "restore_delta_mean": 0.0,
        "restore_delta_max": 0.0,
        "restore_alpha_mean": float(np.mean(alpha[alpha > 1e-6])) if alpha.any() else 0.0,
        "restore_pixel_count": float(np.count_nonzero(alpha > 1e-6)),
        "restore_iters": 0.0,
        "restore_delta_total": 0.0,
        "reached_target": float(pre_contrast >= args.core_contrast_target),
        "reached_min_acceptable": float(
            pre_contrast >= args.core_contrast_min_acceptable
        ),
    }
    missing = max(0.0, float(args.core_contrast_target) - pre_contrast)
    if not bool(args.core_contrast_restore) or missing <= 0.0 or not alpha.any():
        metrics["sample_quality_status"] = (
            "PASS_SAMPLE"
            if pre_contrast >= args.core_contrast_min_acceptable
            else "LOW_CONTRAST_AFTER_RESTORE"
        )
        return image, metrics

    candidate = patch.copy()
    total_delta = 0.0
    iters = 0
    if args.core_contrast_mode == "adaptive_target":
        restored_patch = patch.copy()
        alpha_coverage = float(np.mean(alpha[lesion])) if lesion.any() else 1.0
        alpha_coverage = max(alpha_coverage, 1e-6)
        for _ in range(max(1, int(args.core_contrast_max_iters))):
            current_contrast, _ = _restore_reference(
                restored_patch,
                lesion,
                support,
                use_ring_mean=False,
            )
            if current_contrast >= float(args.core_contrast_target):
                break
            remaining = max(0.0, float(args.core_contrast_max_delta) - total_delta)
            if remaining <= 0.0:
                break
            needed = float(args.core_contrast_target) - current_contrast
            delta = min(float(args.core_contrast_step_delta), needed / alpha_coverage, remaining)
            if delta <= 0.0:
                break
            candidate = restored_patch + delta * 255.0
            candidate = _clip_core_candidate(
                candidate,
                patch,
                lesion,
                max_delta=float(args.core_contrast_max_delta),
                clip_percentile=float(args.core_contrast_clip_percentile),
            )
            restored_patch = restored_patch * (1.0 - alpha) + candidate * alpha
            restored_patch[boundary] = patch[boundary]
            restored_patch[~support] = background_patch[~support]
            restored_patch = np.clip(restored_patch, 0.0, 255.0)
            total_delta += delta
            iters += 1
    elif args.core_contrast_mode in {"additive", "target"}:
        coverage = (
            float(np.mean(alpha[lesion]))
            if args.core_contrast_mode == "target" and lesion.any()
            else 1.0
        )
        needed_delta = missing / max(coverage, 1e-6)
        delta = min(float(args.core_contrast_max_delta), needed_delta)
        delta *= float(args.core_contrast_strength)
        candidate = patch + delta * 255.0
        total_delta = delta
        iters = 1 if delta > 0 else 0
        candidate = _clip_core_candidate(
            candidate,
            patch,
            lesion,
            max_delta=float(args.core_contrast_max_delta),
            clip_percentile=float(args.core_contrast_clip_percentile),
        )
        restored_patch = patch * (1.0 - alpha) + candidate * alpha
    elif args.core_contrast_mode == "scale":
        if pre_contrast > 1e-6:
            needed_gain = max(0.0, float(args.core_contrast_target) / pre_contrast - 1.0)
        else:
            needed_gain = float(args.core_contrast_max_scale) - 1.0
        scale = min(
            float(args.core_contrast_max_scale),
            1.0 + float(args.core_contrast_strength) * needed_gain,
        )
        candidate = ring_ref * 255.0 + scale * (patch - ring_ref * 255.0)
        iters = 1 if scale > 1.0 else 0
        candidate = _clip_core_candidate(
            candidate,
            patch,
            lesion,
            max_delta=float(args.core_contrast_max_delta),
            clip_percentile=float(args.core_contrast_clip_percentile),
        )
        restored_patch = patch * (1.0 - alpha) + candidate * alpha
    else:
        raise ValueError(
            "core_contrast_mode must be one of: additive, scale, target, adaptive_target"
        )

    restored_patch[boundary] = patch[boundary]
    restored_patch[~support] = background_patch[~support]
    restored_patch = np.clip(restored_patch, 0.0, 255.0)

    restored = image.astype(np.float32).copy()
    restored[top : top + size, left : left + size] = restored_patch
    restored_uint8 = np.round(restored).clip(0, 255).astype(np.uint8)
    final_patch = restored_uint8[top : top + size, left : left + size].astype(np.float32)
    post_contrast, _ = _restore_reference(
        final_patch,
        lesion,
        support,
        use_ring_mean=(
            bool(args.core_contrast_use_ring_mean)
            and not bool(args.core_contrast_eval_aligned)
        ),
    )
    delta_map = np.abs(final_patch - patch) / 255.0
    active = alpha > 1e-6
    metrics.update(
        {
            "post_restore_contrast": post_contrast,
            "restore_delta_mean": float(np.mean(delta_map[active])) if active.any() else 0.0,
            "restore_delta_max": float(np.max(delta_map)) if delta_map.size else 0.0,
            "restore_iters": float(iters),
            "restore_delta_total": float(total_delta),
            "reached_target": float(post_contrast >= float(args.core_contrast_target)),
            "reached_min_acceptable": float(
                post_contrast >= float(args.core_contrast_min_acceptable)
            ),
            "sample_quality_status": (
                "PASS_SAMPLE"
                if post_contrast >= float(args.core_contrast_min_acceptable)
                else "LOW_CONTRAST_AFTER_RESTORE"
            ),
        }
    )
    return restored_uint8, metrics


def _apply_final_cleanup(
    image: np.ndarray,
    row: dict[str, Any],
    args: argparse.Namespace,
) -> np.ndarray:
    if args.final_cleanup == "none":
        return image
    if args.final_cleanup == "boundary":
        return _final_boundary_cleanup(
            image,
            row["background"],
            row["support"],
            top=row["top"],
            left=row["left"],
            width=args.final_boundary_width,
            alpha=args.final_boundary_alpha,
            strength=args.final_cleanup_strength,
        )
    if args.final_cleanup == "ring_lap":
        return _final_ring_lap_cleanup(
            image,
            row["background"],
            row["support"],
            top=row["top"],
            left=row["left"],
            width=args.final_boundary_width,
            alpha=args.final_boundary_alpha,
            blur_sigma=args.final_blur_sigma,
            smooth_iters=args.final_smooth_iters,
            strength=args.final_cleanup_strength,
        )
    if args.final_cleanup == "v3d":
        return _final_v3d_cleanup(
            image,
            row["lesion"],
            row["support"],
            top=row["top"],
            left=row["left"],
            width=args.final_boundary_width,
            cleanup_weight=args.final_boundary_alpha * args.final_cleanup_strength,
            restore_contrast=bool(args.final_contrast_restore),
            restore_high_frequency=bool(args.final_hf_restore),
        )
    raise ValueError("final_cleanup must be one of: none, boundary, v3d, ring_lap")


def _calc_specific_cleanup_patch(
    candidate: np.ndarray,
    reference: np.ndarray,
    background: np.ndarray,
    lesion: np.ndarray,
    support: np.ndarray,
    *,
    mode: str,
    topk_fraction: float = 0.05,
    topk_min_pixels: int = 8,
    topk_max_pixels: int = 64,
    sigma: float = 1.2,
    max_delta: float = 0.08,
    ring_width: int = 5,
    ring_cleanup_weight: float = 0.5,
) -> tuple[np.ndarray, dict[str, float]]:
    if mode == "none":
        return candidate, {
            "calc_hf_restored": 0.0,
            "calc_topk_restored": 0.0,
            "calc_contrast_restored": 0.0,
            "calc_ring_cleanup_applied": 0.0,
        }
    if mode not in {"freq_weight", "topk_calc", "topk_hf_contrast"}:
        raise ValueError(
            "calc_specific_mode must be one of: none, freq_weight, "
            "topk_calc, topk_hf_contrast"
        )

    lesion_mask = lesion.astype(bool)
    support_mask = support.astype(bool)
    restored = candidate.astype(np.float32).copy()
    reference_float = reference.astype(np.float32)
    background_float = background.astype(np.float32)
    max_pixel_delta = float(max_delta) * 255.0

    reference_metrics = calc_spot_metrics(
        reference,
        background,
        lesion_mask,
        support_mask,
        topk_fraction=topk_fraction,
        min_pixels=topk_min_pixels,
        max_pixels=topk_max_pixels,
        sigma=sigma,
    )
    pre_metrics = calc_spot_metrics(
        candidate,
        background,
        lesion_mask,
        support_mask,
        topk_fraction=topk_fraction,
        min_pixels=topk_min_pixels,
        max_pixels=topk_max_pixels,
        sigma=sigma,
    )
    flags = {
        "calc_hf_restored": 0.0,
        "calc_topk_restored": 0.0,
        "calc_contrast_restored": 0.0,
        "calc_ring_cleanup_applied": 0.0,
    }

    if mode == "topk_hf_contrast":
        ring = (_boundary_ring(support_mask, ring_width) > 0) & ~lesion_mask
        if ring.any() and ring_cleanup_weight > 0:
            blurred = cv2.GaussianBlur(restored, (0, 0), sigmaX=0.75, sigmaY=0.75)
            alpha = float(np.clip(ring_cleanup_weight, 0.0, 1.0))
            restored[ring] = restored[ring] * (1.0 - alpha) + blurred[ring] * alpha
            flags["calc_ring_cleanup_applied"] = 1.0

    if mode in {"freq_weight", "topk_hf_contrast"} and lesion_mask.any():
        current_metrics = calc_spot_metrics(
            restored,
            background,
            lesion_mask,
            support_mask,
            topk_fraction=topk_fraction,
            min_pixels=topk_min_pixels,
            max_pixels=topk_max_pixels,
            sigma=sigma,
        )
        if current_metrics["lesion_hf"] + 1e-8 < reference_metrics["lesion_hf"]:
            low = cv2.GaussianBlur(
                reference_float,
                (0, 0),
                sigmaX=max(float(sigma), 1e-6),
                sigmaY=max(float(sigma), 1e-6),
            )
            residual = reference_float - low
            best = restored.copy()
            best_hf = current_metrics["lesion_hf"]
            original_mean = float(np.mean(restored[lesion_mask]))
            for scale in (0.25, 0.50, 0.75, 1.00, 1.25, 1.50):
                candidate_patch = restored.copy()
                delta = np.clip(residual * scale, -max_pixel_delta, max_pixel_delta)
                candidate_patch[lesion_mask] = candidate_patch[lesion_mask] + delta[lesion_mask]
                if mode == "freq_weight":
                    shifted_mean = float(np.mean(candidate_patch[lesion_mask]))
                    candidate_patch[lesion_mask] -= shifted_mean - original_mean
                candidate_patch[~support_mask] = background_float[~support_mask]
                candidate_patch = np.clip(candidate_patch, 0.0, 255.0)
                metrics = calc_spot_metrics(
                    candidate_patch,
                    background,
                    lesion_mask,
                    support_mask,
                    topk_fraction=topk_fraction,
                    min_pixels=topk_min_pixels,
                    max_pixels=topk_max_pixels,
                    sigma=sigma,
                )
                if metrics["lesion_hf"] > best_hf:
                    best = candidate_patch
                    best_hf = metrics["lesion_hf"]
                    flags["calc_hf_restored"] = 1.0
                if best_hf + 1e-8 >= reference_metrics["lesion_hf"]:
                    break
            restored = best

    if mode in {"topk_calc", "topk_hf_contrast"} and lesion_mask.any():
        topk = topk_bright_mask(
            reference,
            lesion_mask,
            topk_fraction=topk_fraction,
            min_pixels=topk_min_pixels,
            max_pixels=topk_max_pixels,
            sigma=sigma,
        )
        if topk.any():
            current_metrics = calc_spot_metrics(
                restored,
                background,
                lesion_mask,
                support_mask,
                topk_fraction=topk_fraction,
                min_pixels=topk_min_pixels,
                max_pixels=topk_max_pixels,
                sigma=sigma,
            )
            response_gap = max(
                0.0,
                reference_metrics["topk_response_sum"]
                - current_metrics["topk_response_sum"],
            )
            intensity_gap = max(
                0.0,
                reference_metrics["topk_mean_intensity"]
                - current_metrics["topk_mean_intensity"],
            )
            per_pixel_lift = max(
                intensity_gap * 255.0,
                response_gap * 255.0 / max(float(np.count_nonzero(topk)), 1.0),
            )
            if per_pixel_lift > 0:
                lift = min(max_pixel_delta, per_pixel_lift)
                restored[topk] = restored[topk] + lift
                flags["calc_topk_restored"] = 1.0

        current_metrics = calc_spot_metrics(
            restored,
            background,
            lesion_mask,
            support_mask,
            topk_fraction=topk_fraction,
            min_pixels=topk_min_pixels,
            max_pixels=topk_max_pixels,
            sigma=sigma,
        )
        contrast_gap = max(
            0.0,
            reference_metrics["lesion_background_contrast"]
            - current_metrics["lesion_background_contrast"],
        )
        if contrast_gap > 0:
            lift = min(max_pixel_delta, contrast_gap * 255.0)
            restored[lesion_mask] = restored[lesion_mask] + lift
            flags["calc_contrast_restored"] = 1.0

    restored[~support_mask] = background_float[~support_mask]
    restored = np.round(restored).clip(0, 255).astype(np.uint8)
    post_metrics = calc_spot_metrics(
        restored,
        background,
        lesion_mask,
        support_mask,
        topk_fraction=topk_fraction,
        min_pixels=topk_min_pixels,
        max_pixels=topk_max_pixels,
        sigma=sigma,
    )
    metrics = {
        **flags,
        "calc_reference_topk_mean_intensity": reference_metrics["topk_mean_intensity"],
        "calc_reference_topk_response_sum": reference_metrics["topk_response_sum"],
        "calc_reference_bright_component_count": reference_metrics["bright_component_count"],
        "calc_reference_lesion_hf": reference_metrics["lesion_hf"],
        "calc_reference_lesion_contrast": reference_metrics["lesion_background_contrast"],
        "calc_pre_topk_mean_intensity": pre_metrics["topk_mean_intensity"],
        "calc_pre_topk_response_sum": pre_metrics["topk_response_sum"],
        "calc_pre_bright_component_count": pre_metrics["bright_component_count"],
        "calc_pre_lesion_hf": pre_metrics["lesion_hf"],
        "calc_pre_lesion_contrast": pre_metrics["lesion_background_contrast"],
        "calc_post_topk_mean_intensity": post_metrics["topk_mean_intensity"],
        "calc_post_topk_response_sum": post_metrics["topk_response_sum"],
        "calc_post_bright_component_count": post_metrics["bright_component_count"],
        "calc_post_lesion_hf": post_metrics["lesion_hf"],
        "calc_post_lesion_contrast": post_metrics["lesion_background_contrast"],
    }
    return restored, metrics


def _apply_calc_specific_cleanup(
    image: np.ndarray,
    row: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, float]]:
    size = row["lesion"].shape[0]
    top, left = row["top"], row["left"]
    patch = image[top : top + size, left : left + size]
    background_patch = row["background"][top : top + size, left : left + size]
    restored_patch, metrics = _calc_specific_cleanup_patch(
        patch,
        row["adjusted_local"],
        background_patch,
        row["lesion"],
        row["support"],
        mode=args.calc_specific_mode,
        topk_fraction=args.calc_topk_fraction,
        topk_min_pixels=args.calc_topk_min_pixels,
        topk_max_pixels=args.calc_topk_max_pixels,
        sigma=args.calc_response_sigma,
        max_delta=args.calc_restore_max_delta,
        ring_width=args.calc_ring_width,
        ring_cleanup_weight=args.calc_ring_cleanup_weight,
    )
    restored = image.copy()
    restored[top : top + size, left : left + size] = restored_patch
    return restored, metrics


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not 0.0 <= args.posterior_cleanup_start_frac <= 1.0:
        raise ValueError("posterior_cleanup_start_frac must be in [0, 1]")
    if not 0.0 <= args.posterior_cleanup_end_frac <= 1.0:
        raise ValueError("posterior_cleanup_end_frac must be in [0, 1]")
    if args.posterior_cleanup_start_frac > args.posterior_cleanup_end_frac:
        raise ValueError("posterior_cleanup_start_frac must be <= end_frac")
    if args.core_contrast_target < 0:
        raise ValueError("core_contrast_target must be non-negative")
    if args.core_contrast_min_acceptable < 0:
        raise ValueError("core_contrast_min_acceptable must be non-negative")
    if args.core_contrast_strength < 0:
        raise ValueError("core_contrast_strength must be non-negative")
    if args.core_contrast_max_delta < 0:
        raise ValueError("core_contrast_max_delta must be non-negative")
    if args.core_contrast_step_delta < 0:
        raise ValueError("core_contrast_step_delta must be non-negative")
    if args.core_contrast_max_iters < 1:
        raise ValueError("core_contrast_max_iters must be >= 1")
    if args.core_contrast_max_scale < 1.0:
        raise ValueError("core_contrast_max_scale must be >= 1")
    if args.core_contrast_erode < 0:
        raise ValueError("core_contrast_erode must be non-negative")
    if args.sample_quality_max_retry < 0:
        raise ValueError("sample_quality_max_retry must be non-negative")
    if args.anatomy_gate_gamma < 0:
        raise ValueError("anatomy_gate_gamma must be non-negative")
    if args.anatomy_complexity_window < 1:
        raise ValueError("anatomy_complexity_window must be >= 1")
    if args.calc_topk_fraction < 0:
        raise ValueError("calc_topk_fraction must be non-negative")
    if args.calc_topk_min_pixels < 1:
        raise ValueError("calc_topk_min_pixels must be >= 1")
    if args.calc_topk_max_pixels < 1:
        raise ValueError("calc_topk_max_pixels must be >= 1")
    if args.calc_response_sigma <= 0:
        raise ValueError("calc_response_sigma must be positive")
    if args.calc_restore_max_delta < 0:
        raise ValueError("calc_restore_max_delta must be non-negative")
    if args.calc_ring_width < 0:
        raise ValueError("calc_ring_width must be non-negative")
    if args.calc_ring_cleanup_weight < 0:
        raise ValueError("calc_ring_cleanup_weight must be non-negative")
    output_dir = Path(args.output_dir)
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
    posterior_ring_dir = output_dir / "posterior_ring_masks"
    injection_ring_dir = output_dir / "injection_ring_masks"
    anatomy_rho_dir = output_dir / "anatomy_rho_maps"
    pre_cleanup_dir = output_dir / "pre_cleanup_images"
    diff_dir = output_dir / "diff_maps"
    pre_restore_dir = output_dir / "pre_restore_images"
    restore_diff_dir = output_dir / "restore_diff_maps"
    directories = [
        images_dir,
        masks_dir,
        support_dir,
        alpha_dir,
        ring_dir,
        posterior_ring_dir,
        injection_ring_dir,
        anatomy_rho_dir,
    ]
    if args.final_cleanup != "none":
        directories.extend([pre_cleanup_dir, diff_dir])
    if args.core_contrast_restore:
        directories.extend([pre_restore_dir, restore_diff_dir])
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    global_model, global_diffusion = build_ema_model(
        load_ema_package(args.global_checkpoint),
        device,
        None,
    )
    local_model, local_diffusion = build_ema_model(
        load_ema_package(args.local_checkpoint),
        device,
        None,
    )
    background_records = _source_records_from_directory(
        args.background_dir,
        manifest=args.background_manifest,
        kind=args.background_kind,
        split=args.background_split,
    )
    local_records = _source_records_from_directory(
        args.local_dir,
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
        blend_mode=args.blend_mode,
        injection_mode=args.injection_mode,
        ring_width=args.ring_width,
        posterior_ring_width=args.posterior_ring_width,
        soft_alpha_mode=args.soft_alpha_mode,
        soft_alpha_sigma=args.soft_alpha_sigma,
        soft_alpha_power=args.soft_alpha_power,
        soft_alpha_min=args.soft_alpha_min,
        soft_alpha_max=args.soft_alpha_max,
        anatomy_complexity_window=args.anatomy_complexity_window,
        anatomy_complexity_tissue_mask=bool(args.anatomy_complexity_tissue_mask),
    )

    manifest_rows: list[dict[str, Any]] = []
    pre_cleanup_manifest_rows: list[dict[str, Any]] = []
    image_paths: list[Path] = []
    for batch_start in range(0, len(records), args.batch_size):
        batch_records = records[batch_start : batch_start + args.batch_size]
        backgrounds = _to_tensor([row["background"] for row in batch_records], device)
        locals_x0 = _to_tensor([row["adjusted_local"] for row in batch_records], device)
        legacy_blend_crops = _mask_tensor([row["blend"] for row in batch_records], device)
        core_crops = _mask_tensor([row["core"] for row in batch_records], device)
        ring_crops = _mask_tensor([row["ring"] for row in batch_records], device)
        soft_alpha_crops = _mask_tensor([row["soft_core_alpha"] for row in batch_records], device)
        anatomy_rho_crops = _mask_tensor([row["anatomy_rho"] for row in batch_records], device)
        support_canvases_np = []
        posterior_ring_canvases_np = []
        for row in batch_records:
            canvas = np.zeros(row["background"].shape, dtype=np.float32)
            posterior_canvas = np.zeros(row["background"].shape, dtype=np.float32)
            size = row["adjusted_local"].shape[0]
            top, left = row["top"], row["left"]
            canvas[top : top + size, left : left + size] = row["support"].astype(np.float32)
            posterior_canvas[top : top + size, left : left + size] = row["posterior_ring"].astype(np.float32)
            support_canvases_np.append(canvas)
            posterior_ring_canvases_np.append(posterior_canvas)
        support_canvases = _mask_tensor(support_canvases_np, device)
        posterior_ring_canvases = _mask_tensor(posterior_ring_canvases_np, device)
        top_left = [(row["top"], row["left"]) for row in batch_records]
        samples = _rectified_ddpm_batch(
            global_model=global_model,
            local_model=local_model,
            global_diffusion=global_diffusion,
            local_diffusion=local_diffusion,
            backgrounds=backgrounds,
            locals_x0=locals_x0,
            legacy_blend_crops=legacy_blend_crops,
            core_crops=core_crops,
            ring_crops=ring_crops,
            soft_alpha_crops=soft_alpha_crops,
            anatomy_rho_crops=anatomy_rho_crops,
            support_canvases=support_canvases,
            posterior_ring_canvases=posterior_ring_canvases,
            top_left=top_left,
            seed=args.seed + batch_start,
            injection_mode=args.injection_mode,
            anatomy_gate_gamma=args.anatomy_gate_gamma,
            ring_alpha=args.ring_alpha,
            lambda_min=args.lambda_min,
            lambda_max=args.lambda_max,
            lambda_power=args.lambda_power,
            lambda_schedule=args.lambda_schedule,
            lambda_switch_frac=args.lambda_switch_frac,
            stats_match=bool(args.stats_match),
            posterior_cleanup=bool(args.posterior_cleanup),
            posterior_cleanup_mode=args.posterior_cleanup_mode,
            posterior_ring_alpha=args.posterior_ring_alpha,
            posterior_blur_sigma=args.posterior_blur_sigma,
            posterior_cleanup_start_frac=args.posterior_cleanup_start_frac,
            posterior_cleanup_end_frac=args.posterior_cleanup_end_frac,
            posterior_smooth_iters=args.posterior_smooth_iters,
            ascr_step_size=args.ascr_step_size,
            ascr_hf_weight=args.ascr_hf_weight,
            ascr_sparse_boost=args.ascr_sparse_boost,
            ascr_dc_weight=args.ascr_dc_weight,
        )
        pre_pixels = _to_uint8(samples)
        for item, row in enumerate(batch_records):
            index = row["index"]
            filename = f"sample_{index:05d}.png"
            image_path = images_dir / filename
            pre_cleanup_path = pre_cleanup_dir / filename
            mask_path = masks_dir / filename
            support_path = support_dir / filename
            alpha_path = alpha_dir / filename
            ring_path = ring_dir / filename
            posterior_ring_path = posterior_ring_dir / filename
            injection_ring_path = injection_ring_dir / filename
            anatomy_rho_path = anatomy_rho_dir / filename
            diff_path = diff_dir / filename
            pre_restore_path = pre_restore_dir / filename
            restore_diff_path = restore_diff_dir / filename
            hard_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            support_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            alpha_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            ring_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            posterior_ring_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            injection_ring_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            anatomy_rho_canvas = np.zeros(row["background"].shape, dtype=np.uint8)
            size = row["adjusted_local"].shape[0]
            top, left = row["top"], row["left"]
            hard_canvas[top : top + size, left : left + size] = row["lesion"].astype(np.uint8) * 255
            support_canvas[top : top + size, left : left + size] = row["support"].astype(np.uint8) * 255
            if args.injection_mode in {"soft_alpha_core", "soft_alpha_core_ring"}:
                alpha_crop = row["soft_core_alpha"]
            else:
                alpha_crop = row["alpha"]
            alpha_canvas[top : top + size, left : left + size] = np.round(alpha_crop * 255).astype(np.uint8)
            ring_canvas[top : top + size, left : left + size] = np.round(row["eval_ring"] * 255).astype(np.uint8)
            posterior_ring_canvas[top : top + size, left : left + size] = np.round(row["posterior_ring"] * 255).astype(np.uint8)
            injection_ring_canvas[top : top + size, left : left + size] = np.round(row["ring"] * 255).astype(np.uint8)
            anatomy_rho_canvas[top : top + size, left : left + size] = np.round(
                np.clip(row["anatomy_rho"], 0.0, 1.0) * 255
            ).astype(np.uint8)
            pre_image = pre_pixels[item, 0]
            if args.final_cleanup != "none":
                _save_gray(pre_cleanup_path, pre_image)
            final_image = _apply_final_cleanup(pre_image, row, args)
            if args.final_cleanup != "none":
                diff_image = np.abs(
                    final_image.astype(np.int16) - pre_image.astype(np.int16)
                ).clip(0, 255).astype(np.uint8)
                _save_gray(diff_path, diff_image)
            restore_metrics = {
                "pre_restore_contrast": 0.0,
                "post_restore_contrast": 0.0,
                "restore_delta_mean": 0.0,
                "restore_delta_max": 0.0,
                "restore_alpha_mean": 0.0,
                "restore_pixel_count": 0.0,
                "restore_iters": 0.0,
                "restore_delta_total": 0.0,
                "reached_target": 0.0,
                "reached_min_acceptable": 0.0,
                "sample_quality_status": "PASS_SAMPLE",
            }
            calc_metrics = {
                "calc_hf_restored": 0.0,
                "calc_topk_restored": 0.0,
                "calc_contrast_restored": 0.0,
                "calc_ring_cleanup_applied": 0.0,
                "calc_reference_topk_mean_intensity": 0.0,
                "calc_reference_topk_response_sum": 0.0,
                "calc_reference_bright_component_count": 0.0,
                "calc_reference_lesion_hf": 0.0,
                "calc_reference_lesion_contrast": 0.0,
                "calc_pre_topk_mean_intensity": 0.0,
                "calc_pre_topk_response_sum": 0.0,
                "calc_pre_bright_component_count": 0.0,
                "calc_pre_lesion_hf": 0.0,
                "calc_pre_lesion_contrast": 0.0,
                "calc_post_topk_mean_intensity": 0.0,
                "calc_post_topk_response_sum": 0.0,
                "calc_post_bright_component_count": 0.0,
                "calc_post_lesion_hf": 0.0,
                "calc_post_lesion_contrast": 0.0,
            }
            if args.calc_specific_mode != "none":
                final_image, calc_metrics = _apply_calc_specific_cleanup(
                    final_image,
                    row,
                    args,
                )
            if args.core_contrast_restore:
                _save_gray(pre_restore_path, final_image)
                pre_restore_image = final_image.copy()
                final_image, restore_metrics = _apply_core_contrast_restore(
                    final_image,
                    row,
                    args,
                )
                restore_diff = np.abs(
                    final_image.astype(np.int16) - pre_restore_image.astype(np.int16)
                ).clip(0, 255).astype(np.uint8)
                _save_gray(restore_diff_path, restore_diff)
            _save_gray(image_path, final_image)
            _save_gray(mask_path, hard_canvas)
            _save_gray(support_path, support_canvas)
            _save_gray(alpha_path, alpha_canvas)
            _save_gray(ring_path, ring_canvas)
            _save_gray(posterior_ring_path, posterior_ring_canvas)
            _save_gray(injection_ring_path, injection_ring_canvas)
            _save_gray(anatomy_rho_path, anatomy_rho_canvas)
            image_paths.append(image_path)
            bbox = _bbox(hard_canvas > 0)
            manifest_rows.append(
                {
                    "sample_id": Path(filename).stem,
                    "mode": f"trajectory_x0_{args.injection_mode}",
                    "seed": args.seed,
                    "image_path": str(image_path.resolve()),
                    "pre_cleanup_image_path": (
                        str(pre_cleanup_path.resolve())
                        if args.final_cleanup != "none"
                        else ""
                    ),
                    "pre_restore_image_path": (
                        str(pre_restore_path.resolve())
                        if args.core_contrast_restore
                        else ""
                    ),
                    "mask_path": str(mask_path.resolve()),
                    "support_mask_path": str(support_path.resolve()),
                    "alpha_mask_path": str(alpha_path.resolve()),
                    "ring_mask_path": str(ring_path.resolve()),
                    "posterior_ring_mask_path": str(posterior_ring_path.resolve()),
                    "injection_ring_mask_path": str(injection_ring_path.resolve()),
                    "anatomy_rho_map_path": str(anatomy_rho_path.resolve()),
                    "diff_map_path": (
                        str(diff_path.resolve())
                        if args.final_cleanup != "none"
                        else ""
                    ),
                    "restore_diff_map_path": (
                        str(restore_diff_path.resolve())
                        if args.core_contrast_restore
                        else ""
                    ),
                    "background_path": str(Path(row["background_path"]).resolve()),
                    "local_path": str(Path(row["local_path"]).resolve()),
                    "top": top,
                    "left": left,
                    "patch_size": size,
                    "bbox_left": bbox[0],
                    "bbox_top": bbox[1],
                    "bbox_width": bbox[2],
                    "bbox_height": bbox[3],
                    "image_sha256": _sha256(image_path),
                    "mask_sha256": _sha256(mask_path),
                    "injection_mode": args.injection_mode,
                    "anatomy_gate_gamma": args.anatomy_gate_gamma,
                    "anatomy_complexity_window": args.anatomy_complexity_window,
                    "anatomy_complexity_tissue_mask": int(args.anatomy_complexity_tissue_mask),
                    "anatomy_rho_mean": float(np.mean(row["anatomy_rho"])),
                    "anatomy_rho_max": float(np.max(row["anatomy_rho"])),
                    "ring_width": args.ring_width,
                    "ring_alpha": args.ring_alpha,
                    "soft_alpha_mode": args.soft_alpha_mode,
                    "soft_alpha_sigma": args.soft_alpha_sigma,
                    "soft_alpha_power": args.soft_alpha_power,
                    "soft_alpha_min": args.soft_alpha_min,
                    "soft_alpha_max": args.soft_alpha_max,
                    "posterior_cleanup": int(args.posterior_cleanup),
                    "posterior_cleanup_mode": args.posterior_cleanup_mode,
                    "posterior_ring_width": args.posterior_ring_width,
                    "posterior_ring_alpha": args.posterior_ring_alpha,
                    "posterior_blur_sigma": args.posterior_blur_sigma,
                    "posterior_cleanup_start_frac": args.posterior_cleanup_start_frac,
                    "posterior_cleanup_end_frac": args.posterior_cleanup_end_frac,
                    "posterior_smooth_iters": args.posterior_smooth_iters,
                    "final_cleanup": args.final_cleanup,
                    "final_boundary_width": args.final_boundary_width,
                    "final_boundary_alpha": args.final_boundary_alpha,
                    "final_blur_sigma": args.final_blur_sigma,
                    "final_smooth_iters": args.final_smooth_iters,
                    "final_contrast_restore": int(args.final_contrast_restore),
                    "final_hf_restore": int(args.final_hf_restore),
                    "final_cleanup_strength": args.final_cleanup_strength,
                    "core_contrast_restore": int(args.core_contrast_restore),
                    "core_contrast_mode": args.core_contrast_mode,
                    "core_contrast_target": args.core_contrast_target,
                    "core_contrast_strength": args.core_contrast_strength,
                    "core_contrast_max_delta": args.core_contrast_max_delta,
                    "core_contrast_max_scale": args.core_contrast_max_scale,
                    "core_contrast_erode": args.core_contrast_erode,
                    "core_contrast_feather_sigma": args.core_contrast_feather_sigma,
                    "core_contrast_clip_percentile": args.core_contrast_clip_percentile,
                    "core_contrast_use_ring_mean": int(args.core_contrast_use_ring_mean),
                    "core_contrast_min_acceptable": args.core_contrast_min_acceptable,
                    "core_contrast_step_delta": args.core_contrast_step_delta,
                    "core_contrast_max_iters": args.core_contrast_max_iters,
                    "core_contrast_eval_aligned": int(args.core_contrast_eval_aligned),
                    "sample_quality_reject": int(args.sample_quality_reject),
                    "sample_quality_max_retry": args.sample_quality_max_retry,
                    "calc_specific_mode": args.calc_specific_mode,
                    "calc_topk_fraction": args.calc_topk_fraction,
                    "calc_topk_min_pixels": args.calc_topk_min_pixels,
                    "calc_topk_max_pixels": args.calc_topk_max_pixels,
                    "calc_response_sigma": args.calc_response_sigma,
                    "calc_restore_max_delta": args.calc_restore_max_delta,
                    "calc_ring_width": args.calc_ring_width,
                    "calc_ring_cleanup_weight": args.calc_ring_cleanup_weight,
                    **_trajectory_clinical_metadata(
                        background_metadata=row.get("background_metadata", {}),
                        local_metadata=row.get("local_metadata", {}),
                    ),
                    **restore_metrics,
                    **calc_metrics,
                }
            )
            if args.final_cleanup != "none":
                pre_cleanup_manifest_rows.append(
                    {
                        **manifest_rows[-1],
                        "image_path": str(pre_cleanup_path.resolve()),
                        "pre_cleanup_image_path": "",
                        "image_sha256": _sha256(pre_cleanup_path),
                        "final_cleanup": "pre_cleanup",
                    }
                )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    _write_grid(image_paths, output_dir / "grid.png")
    if args.final_cleanup != "none":
        pre_manifest_path = output_dir / "pre_cleanup_manifest.csv"
        with pre_manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(pre_cleanup_manifest_rows[0]))
            writer.writeheader()
            writer.writerows(pre_cleanup_manifest_rows)
        _write_grid(
            [Path(str(row["image_path"])) for row in pre_cleanup_manifest_rows],
            output_dir / "pre_cleanup_grid.png",
        )
    else:
        pre_manifest_path = None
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
        "soft_alpha_mode": args.soft_alpha_mode,
        "soft_alpha_sigma": args.soft_alpha_sigma,
        "soft_alpha_power": args.soft_alpha_power,
        "soft_alpha_min": args.soft_alpha_min,
        "soft_alpha_max": args.soft_alpha_max,
        "posterior_cleanup": int(args.posterior_cleanup),
        "posterior_cleanup_mode": args.posterior_cleanup_mode,
        "posterior_ring_width": args.posterior_ring_width,
        "posterior_ring_alpha": args.posterior_ring_alpha,
        "posterior_blur_sigma": args.posterior_blur_sigma,
        "posterior_cleanup_start_frac": args.posterior_cleanup_start_frac,
        "posterior_cleanup_end_frac": args.posterior_cleanup_end_frac,
        "posterior_smooth_iters": args.posterior_smooth_iters,
        "final_cleanup": args.final_cleanup,
        "final_boundary_width": args.final_boundary_width,
        "final_boundary_alpha": args.final_boundary_alpha,
        "final_blur_sigma": args.final_blur_sigma,
        "final_smooth_iters": args.final_smooth_iters,
        "final_contrast_restore": int(args.final_contrast_restore),
        "final_hf_restore": int(args.final_hf_restore),
        "final_cleanup_strength": args.final_cleanup_strength,
        "core_contrast_restore": int(args.core_contrast_restore),
        "core_contrast_mode": args.core_contrast_mode,
        "core_contrast_target": args.core_contrast_target,
        "core_contrast_strength": args.core_contrast_strength,
        "core_contrast_max_delta": args.core_contrast_max_delta,
        "core_contrast_max_scale": args.core_contrast_max_scale,
        "core_contrast_erode": args.core_contrast_erode,
        "core_contrast_feather_sigma": args.core_contrast_feather_sigma,
        "core_contrast_clip_percentile": args.core_contrast_clip_percentile,
        "core_contrast_use_ring_mean": int(args.core_contrast_use_ring_mean),
        "core_contrast_min_acceptable": args.core_contrast_min_acceptable,
        "core_contrast_step_delta": args.core_contrast_step_delta,
        "core_contrast_max_iters": args.core_contrast_max_iters,
        "core_contrast_eval_aligned": int(args.core_contrast_eval_aligned),
        "sample_quality_reject": int(args.sample_quality_reject),
        "sample_quality_max_retry": args.sample_quality_max_retry,
        "calc_specific_mode": args.calc_specific_mode,
        "calc_topk_fraction": args.calc_topk_fraction,
        "calc_topk_min_pixels": args.calc_topk_min_pixels,
        "calc_topk_max_pixels": args.calc_topk_max_pixels,
        "calc_response_sigma": args.calc_response_sigma,
        "calc_restore_max_delta": args.calc_restore_max_delta,
        "calc_ring_width": args.calc_ring_width,
        "calc_ring_cleanup_weight": args.calc_ring_cleanup_weight,
        "eval_boundary_width": EVAL_BOUNDARY_WIDTH,
        "stats_match": int(args.stats_match),
        "alpha_dilate": args.alpha_dilate,
        "alpha_blur_sigma": args.alpha_blur_sigma,
        "blend_mode": args.blend_mode,
        "tissue_threshold": args.tissue_threshold,
        "min_tissue_fraction": args.min_tissue_fraction,
        "manifest": str(manifest_path.resolve()),
        "pre_cleanup_manifest": str(pre_manifest_path.resolve()) if pre_manifest_path else "",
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
            "legacy_blend",
            "core_only",
            "core_ring",
            "hf_residual",
            "hf_residual_ring",
            "soft_alpha_core",
            "soft_alpha_core_ring",
            "ascr_score_rect",
        ),
        default="legacy_blend",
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
    parser.add_argument("--stats-match", type=int, choices=(0, 1), default=0)
    parser.add_argument("--anatomy-gate-gamma", type=float, default=0.0)
    parser.add_argument("--anatomy-complexity-window", type=int, default=9)
    parser.add_argument("--anatomy-complexity-tissue-mask", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--soft-alpha-mode",
        choices=("gaussian", "distance"),
        default="gaussian",
    )
    parser.add_argument("--soft-alpha-sigma", type=float, default=1.0)
    parser.add_argument("--soft-alpha-power", type=float, default=1.0)
    parser.add_argument("--soft-alpha-min", type=float, default=0.0)
    parser.add_argument("--soft-alpha-max", type=float, default=1.0)
    parser.add_argument("--ascr-step-size", type=float, default=0.25)
    parser.add_argument("--ascr-hf-weight", type=float, default=0.5)
    parser.add_argument("--ascr-sparse-boost", type=float, default=1.0)
    parser.add_argument("--ascr-dc-weight", type=float, default=1.0)
    parser.add_argument("--posterior-cleanup", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--posterior-cleanup-mode",
        choices=("ring_blur", "ring_bg_blend", "ring_lap_smooth"),
        default="ring_bg_blend",
    )
    parser.add_argument("--posterior-ring-width", type=int, default=3)
    parser.add_argument("--posterior-ring-alpha", type=float, default=0.3)
    parser.add_argument("--posterior-blur-sigma", type=float, default=1.0)
    parser.add_argument("--posterior-cleanup-start-frac", type=float, default=0.0)
    parser.add_argument("--posterior-cleanup-end-frac", type=float, default=1.0)
    parser.add_argument("--posterior-smooth-iters", type=int, default=1)
    parser.add_argument(
        "--final-cleanup",
        choices=("none", "boundary", "v3d", "ring_lap"),
        default="none",
    )
    parser.add_argument("--final-boundary-width", type=int, default=3)
    parser.add_argument("--final-boundary-alpha", type=float, default=0.5)
    parser.add_argument("--final-blur-sigma", type=float, default=1.0)
    parser.add_argument("--final-smooth-iters", type=int, default=1)
    parser.add_argument("--final-contrast-restore", type=int, choices=(0, 1), default=0)
    parser.add_argument("--final-hf-restore", type=int, choices=(0, 1), default=0)
    parser.add_argument("--final-cleanup-strength", type=float, default=1.0)
    parser.add_argument("--core-contrast-restore", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--core-contrast-mode",
        choices=("additive", "scale", "target", "adaptive_target"),
        default="target",
    )
    parser.add_argument("--core-contrast-target", type=float, default=0.180)
    parser.add_argument("--core-contrast-min-acceptable", type=float, default=0.180)
    parser.add_argument("--core-contrast-strength", type=float, default=1.0)
    parser.add_argument("--core-contrast-max-delta", type=float, default=0.030)
    parser.add_argument("--core-contrast-step-delta", type=float, default=0.005)
    parser.add_argument("--core-contrast-max-iters", type=int, default=5)
    parser.add_argument("--core-contrast-max-scale", type=float, default=1.25)
    parser.add_argument("--core-contrast-erode", type=int, default=1)
    parser.add_argument("--core-contrast-feather-sigma", type=float, default=1.0)
    parser.add_argument("--core-contrast-clip-percentile", type=float, default=99.5)
    parser.add_argument("--core-contrast-use-ring-mean", type=int, choices=(0, 1), default=1)
    parser.add_argument("--core-contrast-eval-aligned", type=int, choices=(0, 1), default=0)
    parser.add_argument("--sample-quality-reject", type=int, choices=(0, 1), default=0)
    parser.add_argument("--sample-quality-max-retry", type=int, default=5)
    parser.add_argument(
        "--calc-specific-mode",
        choices=("none", "freq_weight", "topk_calc", "topk_hf_contrast"),
        default="none",
    )
    parser.add_argument("--calc-topk-fraction", type=float, default=0.05)
    parser.add_argument("--calc-topk-min-pixels", type=int, default=8)
    parser.add_argument("--calc-topk-max-pixels", type=int, default=64)
    parser.add_argument("--calc-response-sigma", type=float, default=1.2)
    parser.add_argument("--calc-restore-max-delta", type=float, default=0.08)
    parser.add_argument("--calc-ring-width", type=int, default=5)
    parser.add_argument("--calc-ring-cleanup-weight", type=float, default=0.5)
    parser.add_argument("--tissue-threshold", type=int, default=5)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.70)
    parser.add_argument("--max-location-attempts", type=int, default=500)
    parser.add_argument("--alpha-dilate", type=int, default=4)
    parser.add_argument("--alpha-blur-sigma", type=float, default=2.0)
    parser.add_argument("--blend-mode", choices=("soft", "core"), default="soft")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    metadata = run(parse_args())
    print(f"Saved {metadata['count']} rectified samples to {metadata['manifest']}")


if __name__ == "__main__":
    main()
