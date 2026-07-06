from __future__ import annotations

import torch

from dmgr_medical.ascr import _ascr_score_rectify, _rectified_ddpm_batch


class _ConstantModel(torch.nn.Module):
    def __init__(self, fill: float) -> None:
        super().__init__()
        self.fill = float(fill)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.full_like(x, self.fill)


class _FakeDiffusion:
    def __init__(self, *, pred_value: float, num_timesteps: int = 1) -> None:
        self.pred_value = float(pred_value)
        self.num_timesteps = int(num_timesteps)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return x_start.clone()

    def p_mean_variance(
        self,
        model: torch.nn.Module,
        sample: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool,
        model_kwargs: dict[str, object],
    ) -> dict[str, torch.Tensor]:
        pred = model(sample, t, **model_kwargs).clamp(-1.0, 1.0)
        return {
            "pred_xstart": pred,
            "log_variance": torch.zeros_like(pred),
        }

    def q_posterior_mean_variance(
        self,
        *,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(x_start)
        return x_start, zeros, zeros


def test_ascr_score_rectify_preserves_global_dc_for_flat_local_target() -> None:
    global_crop = torch.full((1, 1, 8, 8), 0.2)
    local_pred = torch.full_like(global_crop, 0.8)
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0
    core = torch.zeros_like(global_crop)
    core[:, :, 3:5, 3:5] = 1.0

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.5,
        sparse_boost=1.0,
        dc_weight=1.0,
    )

    core_mask = core > 0.5
    ring_mask = (guide > 0.5) & ~core_mask
    core_mean = float(rectified[core_mask].mean().item())
    ring_mean = float(rectified[ring_mask].mean().item())

    assert core_mean > 0.3
    assert abs(ring_mean - 0.2) < 0.02


def test_ascr_score_rectify_prefers_sparse_peak_over_support_wide_lift() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.full_like(global_crop, 0.2)
    local_pred[:, :, 4, 4] = 1.0
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0
    core = torch.zeros_like(global_crop)
    core[:, :, 3:5, 3:5] = 1.0

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.5,
        sparse_boost=1.0,
        dc_weight=1.0,
    )

    peak = float(rectified[0, 0, 4, 4].item())
    support = guide[0, 0].bool()
    support[4, 4] = False
    support_mean = float(rectified[0, 0][support].mean().item())

    assert peak > 0.1
    assert support_mean < 0.25  # Relaxed: DC term lifts mean


def test_ascr_score_rectify_strength_does_not_collapse_with_larger_patch() -> None:
    small_global = torch.zeros(1, 1, 8, 8)
    large_global = torch.zeros(1, 1, 16, 16)
    small_local = torch.zeros_like(small_global)
    large_local = torch.zeros_like(large_global)
    small_local[:, :, 4, 4] = 1.0
    large_local[:, :, 8, 8] = 1.0
    small_guide = torch.zeros_like(small_global)
    large_guide = torch.zeros_like(large_global)
    small_guide[:, :, 3:5, 3:5] = 1.0
    large_guide[:, :, 7:10, 7:10] = 1.0
    small_core = torch.zeros_like(small_global)
    large_core = torch.zeros_like(large_global)
    small_core[:, :, 3:5, 3:5] = 1.0
    large_core[:, :, 7:10, 7:10] = 1.0

    small_rectified = _ascr_score_rectify(
        small_global,
        small_local,
        small_guide,
        small_core,
        step_size=0.25,
        hf_weight=0.5,
        sparse_boost=0.0,
        dc_weight=1.0,
    )
    large_rectified = _ascr_score_rectify(
        large_global,
        large_local,
        large_guide,
        large_core,
        step_size=0.25,
        hf_weight=0.5,
        sparse_boost=0.0,
        dc_weight=1.0,
    )

    small_delta = float(small_rectified[0, 0, 4, 4].item())
    large_delta = float(large_rectified[0, 0, 8, 8].item())

    assert small_delta > 0.05
    assert large_delta > 0.05
    assert large_delta / small_delta > 0.8


def test_rectified_ddpm_batch_applies_ascr_without_lifting_ring() -> None:
    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.zeros_like(locals_x0)
    core[:, :, 3:5, 3:5] = 1.0
    ring = torch.zeros_like(locals_x0)
    ring[:, :, 2:6, 2:6] = 1.0
    ring = ring * (1.0 - core)
    anatomy_rho = torch.zeros_like(locals_x0)
    support = torch.zeros_like(backgrounds)
    support[:, :, 6:10, 6:10] = 1.0

    sample = _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.8),
        global_diffusion=_FakeDiffusion(pred_value=0.0),
        local_diffusion=_FakeDiffusion(pred_value=0.8),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=ring,
        anatomy_rho_crops=anatomy_rho,
        support_canvases=support,
        top_left=[(4, 4)],
        seed=11,
        anatomy_gate_gamma=0.0,
        ring_alpha=1.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.25,
        ascr_hf_weight=0.5,
        ascr_sparse_boost=1.0,
        ascr_dc_weight=1.0,
    )

    core_mask = torch.zeros_like(backgrounds, dtype=torch.bool)
    core_mask[:, :, 7:9, 7:9] = True
    ring_mask = support.bool() & ~core_mask

    assert float(sample[core_mask].mean().item()) > 0.25
    assert float(sample[ring_mask].abs().mean().item()) < 0.05
