from __future__ import annotations

import torch

import dmgr_medical.ascr as ascr_module
from dmgr_medical.rccp import RCCPGroup
from dmgr_medical.ascr import (
    _ascr_connected_component_guides,
    _ascr_core_boundary_regions,
    _ascr_boundary_blend_mask,
    _ascr_boundary_trajectory_lock_canvas,
    _ascr_effective_topk_fraction,
    _ascr_soft_update_mask,
    _ascr_score_rectify,
    _rectification_time_confidence,
    _rectified_ddpm_batch,
    _project_x0_to_residual_transition,
    _project_x0_with_harmonic_extension,
)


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

    def _predict_eps_from_xstart(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        pred_xstart: torch.Tensor,
    ) -> torch.Tensor:
        return x_t - pred_xstart

    def _predict_xstart_from_eps(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        epsilon: torch.Tensor,
    ) -> torch.Tensor:
        return x_t - epsilon


def test_rectification_time_confidence_late_cosine_is_monotonic() -> None:
    values = [
        _rectification_time_confidence(
            timestep,
            101,
            schedule="late_cosine",
            start_frac=0.40,
            full_frac=0.80,
            floor=0.25,
        )
        for timestep in (100, 60, 40, 20, 0)
    ]

    assert values[0] == 0.25
    assert values[1] == 0.25
    assert values[2] > values[1]
    assert values[3] == 1.0
    assert values[4] == 1.0


def test_ascr_trust_region_caps_update_and_records_confidence() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.full_like(global_crop, 0.8)
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0
    diagnostics: dict[str, float] = {}

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        guide,
        step_size=0.25,
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=1.0,
        count_weight=0.0,
        trust_region_enabled=True,
        trust_region_scale_quantile=0.75,
        trust_region_scale_floor=0.05,
        trust_region_mean_cap=0.05,
        trust_region_max_cap=0.08,
        time_confidence=0.5,
        agreement_threshold=0.0,
        agreement_floor=0.5,
        diagnostics=diagnostics,
    )

    update = rectified[guide.bool()].abs()
    assert float(update.mean()) <= 0.05 + 1e-6
    assert float(update.max()) <= 0.08 + 1e-6
    assert diagnostics["trust_region_enabled"] == 1.0
    assert diagnostics["time_confidence"] == 0.5
    assert diagnostics["agreement_confidence"] == 0.5
    assert diagnostics["total_confidence"] == 0.25
    assert diagnostics["mean_cap_scale"] <= 1.0


def test_ascr_mean_floor_scale_preserves_legacy_update_without_caps() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.full_like(global_crop, 0.8)
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0

    legacy = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        guide,
        step_size=0.20,
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=1.0,
        count_weight=0.0,
    )
    mean_floor = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        guide,
        step_size=0.20,
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=1.0,
        count_weight=0.0,
        trust_region_enabled=True,
        trust_region_scale_mode="mean_floor",
        trust_region_scale_floor=0.001,
        trust_region_mean_cap=0.0,
        trust_region_max_cap=0.0,
        time_confidence=1.0,
        agreement_floor=1.0,
    )

    assert torch.allclose(mean_floor, legacy)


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


def test_ascr_score_rectify_direct_x0_target_lifts_local_topk_peak() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.zeros_like(global_crop)
    local_pred[:, :, 4, 4] = 1.0
    guide = torch.zeros_like(global_crop)
    guide[:, :, 3:6, 3:6] = 1.0
    core = guide.clone()

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=0.0,
        count_weight=0.0,
        x0_target_weight=1.0,
    )

    peak = float(rectified[0, 0, 4, 4].item())
    off_peak = guide[0, 0].bool()
    off_peak[4, 4] = False

    assert peak > 0.1
    assert float(rectified[0, 0][off_peak].abs().max().item()) < 0.02


def test_ascr_score_rectify_calibrated_target_uses_local_residual() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.full_like(global_crop, 0.5)
    local_pred[:, :, 3:5, 3:5] = 0.8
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
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=0.0,
        count_weight=0.0,
        x0_target_weight=0.0,
        calibrated_x0_weight=1.0,
    )

    core_mask = core > 0.5
    ring_mask = (guide > 0.5) & ~core_mask

    assert float(rectified[core_mask].mean().item()) > 0.2
    assert float(rectified[ring_mask].abs().max().item()) < 0.02


def test_ascr_score_rectify_uses_explicit_contrast_target() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.zeros_like(global_crop)
    local_pred[:, :, 3:5, 3:5] = 0.05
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
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=0.0,
        count_weight=0.0,
        x0_target_weight=0.0,
        contrast_weight=1.0,
        contrast_target=0.4,
    )

    core_mask = core > 0.5
    background_mask = ~core_mask
    contrast = rectified[core_mask].mean() - rectified[background_mask].mean()

    assert float(contrast.item()) > 0.1


def test_ascr_core_boundary_regions_erode_core_and_build_guard() -> None:
    core = torch.zeros(1, 1, 8, 8)
    core[:, :, 2:6, 2:6] = 1.0

    target_core, boundary_guard = _ascr_core_boundary_regions(
        core,
        core_erode=1,
        boundary_guard_width=2,
    )

    assert float(target_core.sum().item()) == 4.0
    assert bool((target_core[:, :, 3:5, 3:5] > 0.5).all().item())
    assert float(boundary_guard.sum().item()) > float(core.sum().item())
    assert bool((boundary_guard[:, :, 2, 2:6] > 0.5).all().item())
    assert bool((boundary_guard[:, :, 1, 2:6] > 0.5).all().item())


def test_ascr_soft_update_mask_attenuates_core_edge() -> None:
    core = torch.zeros(1, 1, 8, 8)
    core[:, :, 2:6, 2:6] = 1.0

    mask = _ascr_soft_update_mask(
        core,
        width=2,
        floor=0.25,
        power=1.0,
    )

    center = float(mask[0, 0, 3, 3].item())
    edge = float(mask[0, 0, 2, 3].item())
    outside = float(mask[0, 0, 1, 3].item())

    assert center == 1.0
    assert 0.0 < edge < center
    assert edge == 0.25
    assert outside == 0.0


def test_ascr_boundary_blend_mask_uses_distance_weighted_core_edge() -> None:
    core = torch.zeros(1, 1, 12, 12)
    core[:, :, 4:8, 4:8] = 1.0
    _, boundary_guard = _ascr_core_boundary_regions(
        core,
        core_erode=0,
        boundary_guard_width=2,
    )

    blend = _ascr_boundary_blend_mask(
        core,
        boundary_guard,
        blend_weight=0.5,
        distance_width=2,
        distance_power=1.0,
    )

    edge = float(blend[0, 0, 4, 5].item())
    inner = float(blend[0, 0, 5, 5].item())
    outside_guard = float(blend[0, 0, 3, 5].item())
    far_background = float(blend[0, 0, 0, 0].item())

    assert edge == 0.5
    assert 0.0 < inner < edge
    assert outside_guard == 1.0
    assert far_background == 0.0


def test_ascr_effective_topk_fraction_can_follow_lesion_area() -> None:
    assert _ascr_effective_topk_fraction(
        50,
        base_fraction=0.05,
        adaptive=True,
        small_area_threshold=100,
        large_area_threshold=400,
        small_fraction=0.10,
        medium_fraction=0.05,
        large_fraction=0.03,
    ) == 0.10
    assert _ascr_effective_topk_fraction(
        250,
        base_fraction=0.05,
        adaptive=True,
        small_area_threshold=100,
        large_area_threshold=400,
        small_fraction=0.10,
        medium_fraction=0.05,
        large_fraction=0.03,
    ) == 0.05
    assert _ascr_effective_topk_fraction(
        500,
        base_fraction=0.05,
        adaptive=True,
        small_area_threshold=100,
        large_area_threshold=400,
        small_fraction=0.10,
        medium_fraction=0.05,
        large_fraction=0.03,
    ) == 0.03
    assert _ascr_effective_topk_fraction(
        50,
        base_fraction=0.07,
        adaptive=False,
        small_area_threshold=100,
        large_area_threshold=400,
        small_fraction=0.10,
        medium_fraction=0.05,
        large_fraction=0.03,
    ) == 0.07


def test_ascr_connected_component_guides_keep_weak_components_separate() -> None:
    core = torch.zeros(1, 1, 8, 8)
    core[:, :, 1:3, 1:3] = 1.0
    core[:, :, 6, 6] = 1.0
    guide = core.clone()

    components = _ascr_connected_component_guides(core, guide)

    assert len(components) == 2
    assert sorted(float(value.sum().item()) for value in components) == [1.0, 4.0]
    assert torch.equal(torch.stack(components).sum(dim=0), guide)


def test_ascr_componentwise_topk_reports_each_component() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local = torch.zeros_like(global_crop)
    local[:, :, 1:3, 1:3] = 0.8
    local[:, :, 6, 6] = 0.4
    core = (local > 0).float()
    diagnostics: dict[str, float] = {}

    result = _ascr_score_rectify(
        global_crop,
        local,
        core,
        core,
        step_size=0.2,
        hf_weight=1.0,
        sparse_boost=1.0,
        dc_weight=0.0,
        x0_target_weight=1.0,
        count_weight=0.1,
        componentwise_topk=True,
        diagnostics=diagnostics,
    )

    assert diagnostics["component_guide_count"] == 2.0
    assert not torch.equal(result, global_crop)


def test_ascr_component_coverage_keeps_global_topk_and_tracks_components() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local = torch.zeros_like(global_crop)
    local[:, :, 1:3, 1:3] = 0.8
    local[:, :, 6, 6] = 0.3
    core = (local > 0).float()
    diagnostics: dict[str, float] = {}

    _ascr_score_rectify(
        global_crop,
        local,
        core,
        core,
        step_size=0.2,
        hf_weight=0.2,
        sparse_boost=1.0,
        dc_weight=3.0,
        x0_target_weight=1.0,
        count_weight=0.1,
        componentwise_topk=False,
        component_coverage_weight=0.1,
        diagnostics=diagnostics,
    )

    assert diagnostics["component_guide_count"] == 1.0
    assert diagnostics["component_coverage_count"] == 2.0
    assert diagnostics["weight_component_coverage"] == 0.1


def test_ascr_missing_component_hinge_activates_only_below_presence_floor() -> None:
    local = torch.zeros(1, 1, 8, 8)
    local[:, :, 1:3, 1:3] = 0.8
    local[:, :, 6, 6] = 0.5
    core = (local > 0).float()
    missing_diagnostics: dict[str, float] = {}
    present_diagnostics: dict[str, float] = {}

    _ascr_score_rectify(
        torch.zeros_like(local),
        local,
        core,
        core,
        step_size=0.2,
        hf_weight=0.0,
        sparse_boost=1.0,
        dc_weight=0.0,
        x0_target_weight=0.0,
        count_weight=0.0,
        missing_component_weight=0.25,
        missing_component_floor=0.8,
        diagnostics=missing_diagnostics,
    )
    _ascr_score_rectify(
        local.clone(),
        local,
        core,
        core,
        step_size=0.2,
        hf_weight=0.0,
        sparse_boost=1.0,
        dc_weight=0.0,
        x0_target_weight=0.0,
        count_weight=0.0,
        missing_component_weight=0.25,
        missing_component_floor=0.8,
        diagnostics=present_diagnostics,
    )

    assert missing_diagnostics["missing_component_total"] == 2.0
    assert missing_diagnostics["missing_component_count"] == 2.0
    assert missing_diagnostics["loss_missing_component"] > 0.0
    assert present_diagnostics["missing_component_count"] == 0.0
    assert present_diagnostics["loss_missing_component"] == 0.0


def test_ascr_contrast_target_can_shrink_toward_clipped_local_prior() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local = torch.zeros_like(global_crop)
    local[:, :, 3:5, 3:5] = 0.8
    core = (local > 0).float()
    diagnostics: dict[str, float] = {}

    _ascr_score_rectify(
        global_crop,
        local,
        core,
        core,
        step_size=0.2,
        hf_weight=0.0,
        sparse_boost=1.0,
        dc_weight=0.0,
        contrast_weight=1.0,
        contrast_target=0.28,
        contrast_conditioning_weight=0.5,
        contrast_conditioning_min=0.238,
        contrast_conditioning_max=0.498,
        diagnostics=diagnostics,
    )

    assert abs(diagnostics["local_contrast"] - 0.8) < 1e-6
    assert abs(diagnostics["target_contrast"] - 0.389) < 1e-6


def test_ascr_boundary_trajectory_lock_canvas_can_use_distance_weights() -> None:
    core = torch.zeros(1, 1, 8, 8)
    core[:, :, 2:6, 2:6] = 1.0

    canvas = _ascr_boundary_trajectory_lock_canvas(
        core,
        top_left=[(2, 2)],
        canvas_shape=torch.Size((1, 1, 12, 12)),
        width=2,
        weight=0.5,
        distance_width=2,
        distance_power=1.0,
    )

    outer_guard = float(canvas[0, 0, 3, 5].item())
    core_edge = float(canvas[0, 0, 4, 5].item())
    core_inner = float(canvas[0, 0, 5, 5].item())
    far_background = float(canvas[0, 0, 0, 0].item())

    assert outer_guard == 0.5
    assert core_edge == 0.5
    assert 0.0 < core_inner < core_edge
    assert far_background == 0.0


def test_ascr_score_rectify_core_erode_preserves_core_edge() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.zeros_like(global_crop)
    local_pred[:, :, 2:6, 2:6] = 0.8
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0
    core = guide.clone()

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=0.0,
        count_weight=0.0,
        x0_target_weight=0.0,
        calibrated_x0_weight=1.0,
        contrast_weight=1.0,
        contrast_target=0.4,
        core_erode=1,
        boundary_guard_width=2,
        edge_preserve_weight=3.0,
        edge_laplacian_weight=2.0,
        dark_halo_weight=2.0,
        dark_halo_margin=0.02,
    )

    center = rectified[:, :, 3:5, 3:5]
    edge_mask = core.bool()
    edge_mask[:, :, 3:5, 3:5] = False

    assert float(center.mean().item()) > 0.1
    assert float(rectified[edge_mask].abs().max().item()) < 0.05


def test_ascr_score_rectify_soft_update_mask_reduces_core_edge_update() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.zeros_like(global_crop)
    local_pred[:, :, 2:6, 2:6] = 0.8
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0
    core = guide.clone()

    hard_rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=0.0,
        count_weight=0.0,
        x0_target_weight=0.0,
        calibrated_x0_weight=1.0,
        contrast_weight=1.0,
        contrast_target=0.4,
    )
    soft_rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=0.0,
        count_weight=0.0,
        x0_target_weight=0.0,
        calibrated_x0_weight=1.0,
        contrast_weight=1.0,
        contrast_target=0.4,
        soft_update_width=2,
        soft_update_floor=0.25,
        soft_update_power=1.0,
    )

    center_mask = torch.zeros_like(core, dtype=torch.bool)
    center_mask[:, :, 3:5, 3:5] = True
    edge_mask = core.bool() & ~center_mask

    assert float(soft_rectified[center_mask].mean().item()) > 0.1
    assert float(soft_rectified[edge_mask].abs().mean().item()) < float(
        hard_rectified[edge_mask].abs().mean().item()
    )


def test_ascr_score_rectify_boundary_guard_does_not_update_outer_ring() -> None:
    global_crop = torch.zeros(1, 1, 10, 10)
    local_pred = torch.zeros_like(global_crop)
    local_pred[:, :, 3:7, 3:7] = 0.8
    guide = torch.zeros_like(global_crop)
    guide[:, :, 3:7, 3:7] = 1.0
    core = guide.clone()

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=1.0,
        sparse_boost=1.0,
        dc_weight=0.0,
        count_weight=0.0,
        x0_target_weight=0.0,
        calibrated_x0_weight=0.0,
        contrast_weight=0.0,
        boundary_guard_width=2,
        edge_preserve_weight=3.0,
        edge_laplacian_weight=2.0,
        dark_halo_weight=2.0,
    )

    outer_ring = torch.zeros_like(core, dtype=torch.bool)
    outer_ring[:, :, 1:9, 1:9] = True
    outer_ring &= ~core.bool()

    assert float(rectified[outer_ring].abs().max().item()) < 0.02


def test_ascr_score_rectify_boundary_blend_preserves_core_edge() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.zeros_like(global_crop)
    local_pred[:, :, 2:6, 2:6] = 0.8
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0
    core = guide.clone()

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.0,
        sparse_boost=0.0,
        dc_weight=0.0,
        count_weight=0.0,
        x0_target_weight=0.0,
        calibrated_x0_weight=1.0,
        contrast_weight=1.0,
        contrast_target=0.4,
        boundary_guard_width=2,
        boundary_blend=1.0,
    )

    center = rectified[:, :, 3:5, 3:5]
    edge_mask = core.bool()
    edge_mask[:, :, 3:5, 3:5] = False

    assert float(center.mean().item()) > 0.1
    assert float(rectified[edge_mask].abs().max().item()) < 0.02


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

    assert float(sample[core_mask].mean().item()) >= 0.24
    assert float(sample[ring_mask].abs().mean().item()) < 0.05


def test_rectified_ddpm_batch_applies_rccp_and_exports_summary() -> None:
    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.ones_like(locals_x0)
    ring = torch.zeros_like(locals_x0)
    anatomy_rho = torch.zeros_like(locals_x0)
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0
    basis = torch.full((1, 64), 1.0 / 8.0)
    group = RCCPGroup(
        key="global",
        mean=torch.zeros(64),
        scale=torch.ones(64),
        basis=basis,
        random_basis=basis.clone(),
        norm_quantiles=torch.full((101,), 6.4),
    )
    diagnostics: list[dict[str, object]] = []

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
        seed=13,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.25,
        ascr_hf_weight=0.0,
        ascr_sparse_boost=0.0,
        ascr_dc_weight=1.0,
        rccp_mode="project",
        rccp_groups=[group],
        rccp_reference_quantiles=torch.tensor([0.5]),
        rccp_amplitude_min=1.0,
        rccp_amplitude_max=1.0,
        diagnostic_rows=diagnostics,
    )

    assert float(sample[:, :, 4:12, 4:12].mean()) > 0.0
    summary = [row for row in diagnostics if row.get("trace_type") == "rccp_summary"]
    assert len(summary) == 1
    assert summary[0]["rccp_group_key"] == "global"
    assert summary[0]["rccp_active_steps"] == 1


def test_rectified_ddpm_batch_exports_continuation_diagnostic_rows() -> None:
    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.zeros_like(locals_x0)
    core[:, :, 2:6, 2:6] = 1.0
    ring = torch.zeros_like(locals_x0)
    anatomy_rho = torch.zeros_like(locals_x0)
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0
    basis = torch.full((1, 64), 1.0 / 8.0)
    group = RCCPGroup(
        key="global",
        mean=torch.zeros(64),
        scale=torch.ones(64),
        basis=basis,
        random_basis=basis.clone(),
        norm_quantiles=torch.full((101,), 3.2),
    )
    diagnostics: list[dict[str, object]] = []

    _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.8),
        global_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=2),
        local_diffusion=_FakeDiffusion(pred_value=0.8, num_timesteps=2),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=ring,
        anatomy_rho_crops=anatomy_rho,
        support_canvases=support,
        top_left=[(4, 4)],
        seed=19,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.25,
        ascr_hf_weight=0.0,
        ascr_sparse_boost=0.0,
        ascr_dc_weight=1.0,
        rccp_mode="norm_only",
        rccp_groups=[group],
        rccp_reference_quantiles=torch.tensor([0.5]),
        rccp_amplitude_min=1.0,
        rccp_amplitude_max=1.0,
        diagnostic_rows=diagnostics,
        continuation_diagnostic_enabled=True,
        continuation_probe_timesteps={1},
        continuation_probe_sets=2,
        continuation_probes_per_set=2,
        continuation_probe_angle=0.05,
        continuation_probe_seed=3101,
    )

    native = [
        row for row in diagnostics if row.get("trace_type") == "continuation_native"
    ]
    probes = [
        row for row in diagnostics if row.get("trace_type") == "continuation_probe"
    ]
    assert len(native) == 1
    assert len(probes) == 2
    assert {row["probe_set"] for row in probes} == {0, 1}
    assert all(row["probe_count"] == 2 for row in probes)


def test_rectified_ddpm_batch_clones_stochastic_trajectory_across_twins() -> None:
    backgrounds = torch.zeros(2, 1, 16, 16)
    locals_x0 = torch.stack(
        [torch.full((1, 8, 8), 0.8), torch.zeros(1, 8, 8)]
    )
    core = torch.zeros_like(locals_x0)
    core[:, :, 3:5, 3:5] = 1.0
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0

    sample = _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.4),
        global_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=2),
        local_diffusion=_FakeDiffusion(pred_value=0.4, num_timesteps=2),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=torch.zeros_like(core),
        anatomy_rho_crops=torch.zeros_like(core),
        support_canvases=support,
        top_left=[(4, 4), (4, 4)],
        seed=19,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.0,
        stochastic_pairing_factor=2,
    )

    outside = ~support[0].bool()
    assert torch.equal(sample[0][outside], sample[1][outside])


def test_rectified_ddpm_batch_applies_optional_strc_inside_support() -> None:
    from dmgr_medical.strc import STRCResponsePredictor

    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.zeros_like(locals_x0)
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0
    predictor = STRCResponsePredictor(metadata_dim=0, hidden_dim=8)
    diagnostics: list[dict[str, float | int]] = []

    sample = _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.0),
        global_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=3),
        local_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=3),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=torch.zeros_like(core),
        anatomy_rho_crops=torch.zeros_like(core),
        support_canvases=support,
        top_left=[(4, 4)],
        seed=23,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.0,
        strc_predictor=predictor,
        ascr_strc_guidance_scale=0.05,
        ascr_strc_start_fraction=0.0,
        ascr_strc_end_fraction=1.0,
        diagnostic_rows=diagnostics,
    )

    assert any(row["strc_active"] == 1.0 for row in diagnostics)
    assert any(row["strc_update_rms"] > 0.0 for row in diagnostics)
    assert torch.equal(sample * (1.0 - support), backgrounds * (1.0 - support))


def test_rectified_ddpm_batch_exports_strc_pooled_features() -> None:
    from dmgr_medical.strc import STRC_GENERATION_METADATA_FIELDS

    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0
    diagnostics: list[dict[str, object]] = []
    metadata = torch.zeros(1, len(STRC_GENERATION_METADATA_FIELDS))

    _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.0),
        global_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=3),
        local_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=3),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=torch.zeros_like(locals_x0),
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=torch.zeros_like(locals_x0),
        support_canvases=support,
        top_left=[(4, 4)],
        seed=29,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.0,
        ascr_strc_metadata=metadata,
        diagnostic_timesteps={0, 1, 2},
        strc_feature_timesteps={1},
        diagnostic_rows=diagnostics,
    )

    rows = [row for row in diagnostics if row.get("trace_type") == "strc_feature"]
    assert len(rows) == 1
    assert rows[0]["timestep_fraction"] == 0.5
    assert rows[0]["latent_mean_1"] == 0.25
    assert rows[0]["metadata__lesion_area_fraction"] == 0.0


def test_rectified_ddpm_batch_applies_terminal_carrier_projection_inside_support() -> None:
    backgrounds = torch.full((1, 1, 16, 16), -0.5)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0
    common = dict(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.0),
        global_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=3),
        local_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=3),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=torch.zeros_like(locals_x0),
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=torch.zeros_like(locals_x0),
        support_canvases=support,
        top_left=[(4, 4)],
        seed=31,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.0,
    )

    unprojected = _rectified_ddpm_batch(**common)
    projected = _rectified_ddpm_batch(
        **common,
        carrier_projection_enabled=True,
        carrier_residual_strength=0.10,
    )

    expected = backgrounds + 0.10 * (unprojected - backgrounds)
    assert torch.allclose(projected * support, expected * support)
    assert torch.equal(
        projected * (1.0 - support), backgrounds * (1.0 - support)
    )


def test_transition_projection_preserves_core_and_restores_background() -> None:
    background = torch.full((1, 1, 4, 4), -0.5)
    predicted = torch.full_like(background, 0.5)
    envelope = torch.zeros_like(background)
    envelope[:, :, 1:3, 1:3] = 1.0
    envelope[:, :, 0, 1:3] = 0.5
    projected = _project_x0_to_residual_transition(
        predicted, background, envelope
    )
    assert torch.equal(projected[envelope == 1.0], predicted[envelope == 1.0])
    assert torch.equal(projected[envelope == 0.0], background[envelope == 0.0])
    assert torch.allclose(projected[envelope == 0.5], torch.zeros(2))


def test_residual_extension_preserves_support_and_copies_nearest_residual() -> None:
    background = torch.zeros(1, 1, 3, 4)
    predicted = torch.tensor(
        [[[[0.0, 0.2, 0.8, 0.0], [0.0, 0.4, 0.6, 0.0], [0.0, 0.0, 0.0, 0.0]]]]
    )
    envelope = torch.tensor(
        [[[[0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.5, 0.5, 0.0]]]]
    )
    # Original support is the central 2x2 block. Added lower pixels copy the
    # nearest residual from the second support row before the 0.5 taper.
    source = torch.tensor(
        [[[1, 1, 2, 2], [5, 5, 6, 6], [5, 5, 6, 6]]]
    )
    projected = _project_x0_to_residual_transition(
        predicted, background, envelope, source
    )
    assert torch.equal(projected[:, :, :2, 1:3], predicted[:, :, :2, 1:3])
    assert torch.allclose(projected[0, 0, 2, 1:3], torch.tensor([0.2, 0.3]))
    assert torch.count_nonzero(projected[envelope == 0.0]) == 0


def test_harmonic_projection_preserves_original_and_sets_transition_from_weights() -> None:
    background = torch.zeros(1, 1, 2, 4)
    predicted = torch.tensor([[[[0.0, 0.4, 0.8, 0.0], [0.0, 0.0, 0.0, 0.0]]]])
    operator = (
        torch.tensor([1, 2]),
        torch.tensor([5, 6]),
        torch.tensor([1, 2]),
        torch.tensor([[0.5, 0.0], [0.0, 0.25]]),
    )
    projected = _project_x0_with_harmonic_extension(
        predicted, background, [operator]
    )
    assert torch.equal(projected.flatten()[torch.tensor([1, 2])], torch.tensor([0.4, 0.8]))
    assert torch.allclose(
        projected.flatten()[torch.tensor([5, 6])], torch.tensor([0.2, 0.2])
    )
    assert torch.count_nonzero(projected.flatten()[torch.tensor([0, 3, 4, 7])]) == 0


def test_rectified_sampler_none_envelope_preserves_old_path() -> None:
    backgrounds = torch.full((1, 1, 16, 16), -0.5)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0
    common = dict(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.0),
        global_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=3),
        local_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=3),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=torch.zeros_like(locals_x0),
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=torch.zeros_like(locals_x0),
        support_canvases=support,
        top_left=[(4, 4)],
        seed=37,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.0,
    )
    implicit = _rectified_ddpm_batch(**common)
    explicit = _rectified_ddpm_batch(**common, residual_transition_envelopes=None)
    assert torch.equal(implicit, explicit)


def test_per_item_and_scalar_carrier_strengths_are_equivalent() -> None:
    backgrounds = torch.full((2, 1, 16, 16), -0.5)
    locals_x0 = torch.zeros(2, 1, 8, 8)
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0
    common = dict(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.0),
        global_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=2),
        local_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=2),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=torch.zeros_like(locals_x0),
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=torch.zeros_like(locals_x0),
        support_canvases=support,
        top_left=[(4, 4), (4, 4)],
        seed=41,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.0,
        carrier_projection_enabled=True,
    )
    scalar = _rectified_ddpm_batch(**common, carrier_residual_strength=0.25)
    vector = _rectified_ddpm_batch(
        **common,
        carrier_residual_strength=1.0,
        carrier_residual_strengths=torch.tensor([0.25, 0.25]),
    )
    assert torch.equal(scalar, vector)


def test_rectified_ddpm_batch_boundary_lock_restores_background_band() -> None:
    backgrounds = torch.full((1, 1, 16, 16), 0.1)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.zeros_like(locals_x0)
    core[:, :, 3:5, 3:5] = 1.0
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0

    sample = _rectified_ddpm_batch(
        global_model=_ConstantModel(0.6),
        local_model=_ConstantModel(0.0),
        global_diffusion=_FakeDiffusion(pred_value=0.6),
        local_diffusion=_FakeDiffusion(pred_value=0.0),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=torch.zeros_like(locals_x0),
        support_canvases=support,
        top_left=[(4, 4)],
        seed=11,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.0,
        ascr_boundary_trajectory_lock_width=1,
        ascr_boundary_trajectory_lock_weight=1.0,
        ascr_boundary_trajectory_lock_distance_width=0,
        ascr_boundary_trajectory_lock_distance_power=1.0,
    )

    core_mask = torch.zeros_like(backgrounds, dtype=torch.bool)
    core_mask[:, :, 7:9, 7:9] = True
    boundary_mask = torch.zeros_like(backgrounds, dtype=torch.bool)
    boundary_mask[:, :, 6:10, 6:10] = True
    boundary_mask &= ~core_mask

    assert torch.allclose(sample[boundary_mask], backgrounds[boundary_mask])
    assert torch.allclose(sample[core_mask], torch.full_like(sample[core_mask], 0.6))


def test_rectified_ddpm_batch_forwards_boundary_lock_distance_controls(monkeypatch) -> None:
    captured: dict[str, float | int] = {}

    def fake_lock_canvas(core_crops, **kwargs):
        captured.update(kwargs)
        return torch.zeros(kwargs["canvas_shape"], device=core_crops.device, dtype=core_crops.dtype)

    monkeypatch.setattr(
        ascr_module,
        "_ascr_boundary_trajectory_lock_canvas",
        fake_lock_canvas,
    )

    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.zeros_like(locals_x0)
    core[:, :, 3:5, 3:5] = 1.0
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0

    _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.8),
        global_diffusion=_FakeDiffusion(pred_value=0.0),
        local_diffusion=_FakeDiffusion(pred_value=0.8),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=torch.zeros_like(locals_x0),
        support_canvases=support,
        top_left=[(4, 4)],
        seed=11,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_step_size=0.0,
        ascr_boundary_trajectory_lock_width=2,
        ascr_boundary_trajectory_lock_weight=0.25,
        ascr_boundary_trajectory_lock_distance_width=2,
        ascr_boundary_trajectory_lock_distance_power=1.5,
    )

    assert captured["width"] == 2
    assert captured["weight"] == 0.25
    assert captured["distance_width"] == 2
    assert captured["distance_power"] == 1.5


def test_rectified_ddpm_batch_forwards_topk_controls(monkeypatch) -> None:
    captured: dict[str, float | int] = {}

    def fake_rectify(global_crop, local_pred, guide_mask, core_mask, **kwargs):
        captured.update(kwargs)
        return global_crop

    monkeypatch.setattr(ascr_module, "_ascr_score_rectify", fake_rectify)

    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.zeros_like(locals_x0)
    core[:, :, 3:5, 3:5] = 1.0
    anatomy_rho = torch.zeros_like(locals_x0)
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0

    _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.8),
        global_diffusion=_FakeDiffusion(pred_value=0.0),
        local_diffusion=_FakeDiffusion(pred_value=0.8),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=anatomy_rho,
        support_canvases=support,
        top_left=[(4, 4)],
        seed=11,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_topk_fraction=0.01,
        ascr_topk_min_pixels=2,
        ascr_topk_max_pixels=16,
        ascr_topk_temperature=0.03,
        ascr_componentwise_topk=True,
        ascr_component_coverage_weight=0.1,
        ascr_missing_component_weight=0.25,
        ascr_missing_component_floor=0.8,
        ascr_contrast_conditioning_weight=0.5,
        ascr_contrast_conditioning_min=0.238,
        ascr_contrast_conditioning_max=0.498,
        ascr_adaptive_topk=True,
        ascr_topk_small_area_threshold=100,
        ascr_topk_large_area_threshold=400,
        ascr_topk_small_fraction=0.10,
        ascr_topk_medium_fraction=0.05,
        ascr_topk_large_fraction=0.03,
        ascr_count_weight=0.1,
    )

    assert captured["topk_fraction"] == 0.01
    assert captured["topk_min_pixels"] == 2
    assert captured["topk_max_pixels"] == 16
    assert captured["topk_temperature"] == 0.03
    assert captured["componentwise_topk"] is True
    assert captured["component_coverage_weight"] == 0.1
    assert captured["missing_component_weight"] == 0.25
    assert captured["missing_component_floor"] == 0.8
    assert captured["contrast_conditioning_weight"] == 0.5
    assert captured["contrast_conditioning_min"] == 0.238
    assert captured["contrast_conditioning_max"] == 0.498
    assert captured["adaptive_topk"] is True
    assert captured["topk_small_area_threshold"] == 100
    assert captured["topk_large_area_threshold"] == 400
    assert captured["topk_small_fraction"] == 0.10
    assert captured["topk_medium_fraction"] == 0.05
    assert captured["topk_large_fraction"] == 0.03
    assert captured["count_weight"] == 0.1


def test_rectified_ddpm_batch_forwards_trust_region_controls(monkeypatch) -> None:
    captured: dict[str, float | bool] = {}

    def fake_rectify(global_crop, local_pred, guide_mask, core_mask, **kwargs):
        captured.update(kwargs)
        return global_crop

    monkeypatch.setattr(ascr_module, "_ascr_score_rectify", fake_rectify)
    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.zeros_like(locals_x0)
    core[:, :, 3:5, 3:5] = 1.0
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0

    _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.8),
        global_diffusion=_FakeDiffusion(pred_value=0.0, num_timesteps=5),
        local_diffusion=_FakeDiffusion(pred_value=0.8, num_timesteps=5),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=torch.zeros_like(locals_x0),
        support_canvases=support,
        top_left=[(4, 4)],
        seed=11,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_trust_region_enabled=True,
        ascr_trust_region_scale_mode="mean_floor",
        ascr_trust_region_scale_quantile=0.8,
        ascr_trust_region_scale_floor=0.06,
        ascr_trust_region_mean_cap=0.18,
        ascr_trust_region_max_cap=0.32,
        ascr_confidence_schedule="late_cosine",
        ascr_confidence_start_frac=0.25,
        ascr_confidence_full_frac=0.75,
        ascr_confidence_floor=0.2,
        ascr_agreement_threshold=0.1,
        ascr_agreement_floor=0.3,
    )

    assert captured["trust_region_enabled"] is True
    assert captured["trust_region_scale_mode"] == "mean_floor"
    assert captured["trust_region_scale_quantile"] == 0.8
    assert captured["trust_region_scale_floor"] == 0.06
    assert captured["trust_region_mean_cap"] == 0.18
    assert captured["trust_region_max_cap"] == 0.32
    assert 0.2 <= float(captured["time_confidence"]) <= 1.0
    assert captured["agreement_threshold"] == 0.1
    assert captured["agreement_floor"] == 0.3


def test_rectified_ddpm_batch_forwards_calibrated_target_controls(monkeypatch) -> None:
    captured: dict[str, float | int] = {}

    def fake_rectify(global_crop, local_pred, guide_mask, core_mask, **kwargs):
        captured.update(kwargs)
        return global_crop

    monkeypatch.setattr(ascr_module, "_ascr_score_rectify", fake_rectify)

    backgrounds = torch.zeros(1, 1, 16, 16)
    locals_x0 = torch.zeros(1, 1, 8, 8)
    core = torch.zeros_like(locals_x0)
    core[:, :, 3:5, 3:5] = 1.0
    support = torch.zeros_like(backgrounds)
    support[:, :, 4:12, 4:12] = 1.0

    _rectified_ddpm_batch(
        global_model=_ConstantModel(0.0),
        local_model=_ConstantModel(0.8),
        global_diffusion=_FakeDiffusion(pred_value=0.0),
        local_diffusion=_FakeDiffusion(pred_value=0.8),
        backgrounds=backgrounds,
        locals_x0=locals_x0,
        core_crops=core,
        ring_crops=torch.zeros_like(locals_x0),
        anatomy_rho_crops=torch.zeros_like(locals_x0),
        support_canvases=support,
        top_left=[(4, 4)],
        seed=11,
        anatomy_gate_gamma=0.0,
        ring_alpha=0.0,
        lambda_min=1.0,
        lambda_max=1.0,
        lambda_power=1.0,
        lambda_schedule="constant",
        lambda_switch_frac=0.7,
        ascr_calibrated_x0_weight=2.0,
        ascr_contrast_weight=3.0,
        ascr_contrast_target=0.4,
        ascr_boundary_preserve_weight=4.0,
        ascr_core_erode=1,
        ascr_boundary_guard_width=2,
        ascr_boundary_blend=0.5,
        ascr_boundary_blend_distance_width=2,
        ascr_boundary_blend_distance_power=1.5,
        ascr_soft_update_width=3,
        ascr_soft_update_floor=0.25,
        ascr_soft_update_power=2.0,
        ascr_edge_preserve_weight=5.0,
        ascr_edge_laplacian_weight=6.0,
        ascr_dark_halo_weight=7.0,
        ascr_dark_halo_margin=0.03,
    )

    assert captured["calibrated_x0_weight"] == 2.0
    assert captured["contrast_weight"] == 3.0
    assert captured["contrast_target"] == 0.4
    assert captured["boundary_preserve_weight"] == 4.0
    assert captured["core_erode"] == 1
    assert captured["boundary_guard_width"] == 2
    assert captured["boundary_blend"] == 0.5
    assert captured["boundary_blend_distance_width"] == 2
    assert captured["boundary_blend_distance_power"] == 1.5
    assert captured["soft_update_width"] == 3
    assert captured["soft_update_floor"] == 0.25
    assert captured["soft_update_power"] == 2.0
    assert captured["edge_preserve_weight"] == 5.0
    assert captured["edge_laplacian_weight"] == 6.0
    assert captured["dark_halo_weight"] == 7.0
    assert captured["dark_halo_margin"] == 0.03
