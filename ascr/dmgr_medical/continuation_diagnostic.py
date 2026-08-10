"""Detector-free Local/Global continuation diagnostics for ASCR corrections."""

from __future__ import annotations

import math

import torch


def complete_tangent_basis(
    correction: torch.Tensor,
    mask: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct a deterministic complete basis orthogonal to each correction.

    The returned tensor has shape ``[max_rank, batch, channels, height, width]``.
    A support with ``d`` active scalar coordinates has rank ``d - 1``. One-pixel
    supports therefore have rank zero by construction instead of producing an
    unstable numerical tangent.
    """
    if correction.shape != mask.shape:
        raise ValueError("correction and mask must have matching shapes")
    batch = correction.shape[0]
    flat_correction = correction.flatten(1)
    flat_active = mask.flatten(1).to(device=correction.device).gt(float(eps))
    ranks = torch.zeros(batch, device=correction.device, dtype=torch.long)
    outside_fractions = torch.zeros(
        batch, device=correction.device, dtype=correction.dtype
    )
    item_bases: list[tuple[torch.Tensor, torch.Tensor]] = []
    max_rank = 0
    for item in range(batch):
        indices = torch.nonzero(flat_active[item], as_tuple=False).flatten()
        active_values = flat_correction[item, indices]
        full_norm = torch.linalg.vector_norm(flat_correction[item])
        outside_values = flat_correction[item].masked_fill(flat_active[item], 0.0)
        outside_fractions[item] = (
            torch.linalg.vector_norm(outside_values) / full_norm.clamp_min(float(eps))
        )
        dimension = int(indices.numel())
        active_norm = torch.linalg.vector_norm(active_values)
        if dimension < 2 or float(active_norm.detach().cpu()) <= float(eps):
            item_bases.append((indices, correction.new_zeros((dimension, 0))))
            continue
        unit = active_values / active_norm
        first = torch.zeros_like(unit)
        first[0] = 1.0
        reflector = first - unit
        reflector_norm_sq = reflector.square().sum()
        identity = torch.eye(dimension, device=correction.device, dtype=correction.dtype)
        if float(reflector_norm_sq.detach().cpu()) <= float(eps):
            householder = identity
        else:
            householder = identity - 2.0 * torch.outer(reflector, reflector) / reflector_norm_sq
        basis = householder[:, 1:]
        rank = dimension - 1
        ranks[item] = rank
        max_rank = max(max_rank, rank)
        item_bases.append((indices, basis))
    full_basis = correction.new_zeros((max_rank, *correction.shape))
    flat_basis = full_basis.flatten(2)
    for item, (indices, basis) in enumerate(item_bases):
        if basis.shape[1] > 0:
            flat_basis[: basis.shape[1], item, indices] = basis.T
    return full_basis, ranks, outside_fractions


def masked_mse_per_item(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return one mask-normalized mean-square error per batch item."""
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction, target, and mask must have matching shapes")
    weights = mask.to(device=prediction.device, dtype=prediction.dtype).clamp(0.0, 1.0)
    numerator = ((prediction - target).square() * weights).flatten(1).sum(dim=1)
    denominator = weights.flatten(1).sum(dim=1).clamp_min(float(eps))
    return numerator / denominator


def tangent_probe(
    correction: torch.Tensor,
    mask: torch.Tensor,
    *,
    seed: int,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw a deterministic unit tangent to the fixed-norm correction sphere."""
    if correction.shape != mask.shape:
        raise ValueError("correction and mask must have matching shapes")
    generator = torch.Generator(device=correction.device).manual_seed(int(seed))
    probe = torch.randn(
        correction.shape,
        device=correction.device,
        dtype=correction.dtype,
        generator=generator,
    )
    weights = mask.to(device=correction.device, dtype=correction.dtype).clamp(0.0, 1.0)
    correction_masked = correction * weights
    probe = probe * weights
    flat_correction = correction_masked.flatten(1)
    flat_probe = probe.flatten(1)
    correction_norm_sq = flat_correction.square().sum(dim=1, keepdim=True)
    projection = (
        (flat_probe * flat_correction).sum(dim=1, keepdim=True)
        / correction_norm_sq.clamp_min(float(eps))
    )
    flat_probe = flat_probe - projection * flat_correction
    probe_norm = torch.linalg.vector_norm(flat_probe, dim=1, keepdim=True)
    correction_norm = torch.sqrt(correction_norm_sq)
    valid = (correction_norm[:, 0] > float(eps)) & (probe_norm[:, 0] > float(eps))
    normalized = flat_probe / probe_norm.clamp_min(float(eps))
    normalized = normalized * valid[:, None].to(normalized.dtype)
    return normalized.reshape_as(correction), valid


def geodesic_pair(
    correction: torch.Tensor,
    unit_tangent: torch.Tensor,
    *,
    angle: float,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate a correction by ``+/- angle`` while preserving its L2 norm."""
    if correction.shape != unit_tangent.shape:
        raise ValueError("correction and tangent must have matching shapes")
    if not 0.0 < float(angle) < math.pi / 2.0:
        raise ValueError("probe angle must lie in (0, pi/2)")
    norm = torch.linalg.vector_norm(correction.flatten(1), dim=1).view(-1, 1, 1, 1)
    scaled_tangent = unit_tangent * norm
    cosine = math.cos(float(angle))
    sine = math.sin(float(angle))
    plus = cosine * correction + sine * scaled_tangent
    minus = cosine * correction - sine * scaled_tangent
    valid = norm > float(eps)
    plus = torch.where(valid, plus, correction)
    minus = torch.where(valid, minus, correction)
    return plus, minus


def transport_toward_direction(
    correction: torch.Tensor,
    target_unit_direction: torch.Tensor,
    mask: torch.Tensor,
    active: torch.Tensor,
    *,
    maximum_angle: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Transport a fixed-norm correction toward a persistent target direction.

    The target is reprojected into the tangent space of the *current* correction,
    so the transported state follows the changing native correction scale.  Each
    step moves by at most ``maximum_angle`` and never overshoots the target.
    Coordinates outside ``mask`` are copied from the native correction.
    """
    if correction.shape != target_unit_direction.shape or correction.shape != mask.shape:
        raise ValueError("correction, target direction, and mask must match")
    if active.shape != (correction.shape[0],):
        raise ValueError("active must contain one flag per batch item")
    if maximum_angle.shape != (correction.shape[0],):
        raise ValueError("maximum_angle must contain one value per batch item")
    if bool((maximum_angle < 0.0).any()) or bool((maximum_angle >= math.pi / 2.0).any()):
        raise ValueError("maximum transport angles must lie in [0, pi/2)")

    weights = mask.to(device=correction.device, dtype=correction.dtype).gt(float(eps))
    native_inside = correction * weights
    native_outside = correction * (~weights)
    target_inside = target_unit_direction * weights
    flat_native = native_inside.flatten(1)
    flat_target = target_inside.flatten(1)
    native_norm = torch.linalg.vector_norm(flat_native, dim=1)
    target_norm = torch.linalg.vector_norm(flat_target, dim=1)
    native_unit = flat_native / native_norm.clamp_min(float(eps))[:, None]
    target_unit = flat_target / target_norm.clamp_min(float(eps))[:, None]
    cosine = (native_unit * target_unit).sum(dim=1).clamp(-1.0, 1.0)
    angular_distance = torch.acos(cosine)

    tangent = target_unit - cosine[:, None] * native_unit
    tangent_norm = torch.linalg.vector_norm(tangent, dim=1)
    valid = (
        active.to(device=correction.device, dtype=torch.bool)
        & native_norm.gt(float(eps))
        & target_norm.gt(float(eps))
        & tangent_norm.gt(float(eps))
        & maximum_angle.to(device=correction.device).gt(0.0)
    )
    tangent_unit = tangent / tangent_norm.clamp_min(float(eps))[:, None]
    applied_angle = torch.minimum(
        angular_distance,
        maximum_angle.to(device=correction.device, dtype=correction.dtype),
    )
    candidate_unit = (
        torch.cos(applied_angle)[:, None] * native_unit
        + torch.sin(applied_angle)[:, None] * tangent_unit
    )
    candidate_inside = (candidate_unit * native_norm[:, None]).reshape_as(correction)
    candidate = candidate_inside + native_outside
    candidate = torch.where(valid.view(-1, 1, 1, 1), candidate, correction)
    candidate_norm = torch.linalg.vector_norm((candidate * weights).flatten(1), dim=1)
    relative_norm_error = (
        (candidate_norm - native_norm).abs() / native_norm.clamp_min(float(eps))
    )
    return candidate, {
        "transport_valid": valid,
        "transport_angular_distance": angular_distance,
        "transport_applied_angle": torch.where(valid, applied_angle, 0.0),
        "transport_native_norm": native_norm,
        "transport_candidate_norm": candidate_norm,
        "transport_norm_relative_error": relative_norm_error,
    }


def transport_along_tangent(
    correction: torch.Tensor,
    tangent_state: torch.Tensor,
    mask: torch.Tensor,
    active: torch.Tensor,
    *,
    angle: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply an integrated angular state in the current correction tangent space."""
    if correction.shape != tangent_state.shape or correction.shape != mask.shape:
        raise ValueError("correction, tangent state, and mask must match")
    if active.shape != (correction.shape[0],) or angle.shape != active.shape:
        raise ValueError("active and angle must contain one value per batch item")
    if bool((angle < 0.0).any()) or bool((angle >= math.pi / 2.0).any()):
        raise ValueError("integrated transport angles must lie in [0, pi/2)")
    weights = mask.to(device=correction.device).gt(float(eps))
    native_inside = correction * weights
    native_outside = correction * (~weights)
    velocity_inside = tangent_state * weights
    flat_native = native_inside.flatten(1)
    flat_velocity = velocity_inside.flatten(1)
    native_norm = torch.linalg.vector_norm(flat_native, dim=1)
    native_unit = flat_native / native_norm.clamp_min(float(eps))[:, None]
    velocity_tangent = flat_velocity - (
        (flat_velocity * native_unit).sum(dim=1, keepdim=True) * native_unit
    )
    velocity_norm = torch.linalg.vector_norm(velocity_tangent, dim=1)
    velocity_unit = velocity_tangent / velocity_norm.clamp_min(float(eps))[:, None]
    applied_angle = angle.to(device=correction.device, dtype=correction.dtype)
    valid = (
        active.to(device=correction.device, dtype=torch.bool)
        & native_norm.gt(float(eps))
        & velocity_norm.gt(float(eps))
        & applied_angle.gt(0.0)
    )
    candidate_unit = (
        torch.cos(applied_angle)[:, None] * native_unit
        + torch.sin(applied_angle)[:, None] * velocity_unit
    )
    candidate_inside = (candidate_unit * native_norm[:, None]).reshape_as(correction)
    candidate = candidate_inside + native_outside
    candidate = torch.where(valid.view(-1, 1, 1, 1), candidate, correction)
    candidate_norm = torch.linalg.vector_norm((candidate * weights).flatten(1), dim=1)
    relative_norm_error = (
        (candidate_norm - native_norm).abs() / native_norm.clamp_min(float(eps))
    )
    return candidate, {
        "transport_valid": valid,
        "transport_applied_angle": torch.where(valid, applied_angle, 0.0),
        "transport_native_norm": native_norm,
        "transport_candidate_norm": candidate_norm,
        "transport_norm_relative_error": relative_norm_error,
    }


def feasibility_feedback_phase(
    phase: torch.Tensor,
    base_angle: torch.Tensor,
    accepted: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Apply one deterministic up/down phase step on valid transport rows."""
    if not (phase.shape == base_angle.shape == accepted.shape == valid.shape):
        raise ValueError("phase feedback tensors must have matching shapes")
    if bool((phase < 0.0).any()) or bool((base_angle < 0.0).any()):
        raise ValueError("phase and base angle must be non-negative")
    phase_limit = math.nextafter(math.pi / 2.0, 0.0)
    increased = torch.clamp(phase + base_angle, max=phase_limit)
    decreased = torch.maximum(phase - base_angle, base_angle)
    return torch.where(
        accepted & valid,
        increased,
        torch.where(valid, decreased, phase),
    )


def probe_gradient_summary(
    local_derivatives: torch.Tensor,
    global_derivatives: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Summarize two objectives in the common finite-difference probe span."""
    if local_derivatives.shape != global_derivatives.shape:
        raise ValueError("Local and Global derivative matrices must match")
    if local_derivatives.ndim != 2:
        raise ValueError("derivatives must have shape [batch, probes]")
    local_norm = torch.linalg.vector_norm(local_derivatives, dim=1)
    global_norm = torch.linalg.vector_norm(global_derivatives, dim=1)
    valid = (local_norm > float(eps)) & (global_norm > float(eps))
    cosine_denominator = local_norm.clamp_min(float(eps)) * global_norm.clamp_min(
        float(eps)
    )
    cosine = (
        (local_derivatives * global_derivatives).sum(dim=1)
        / cosine_denominator
    ).clamp(-1.0, 1.0)
    local_unit = local_derivatives / local_norm[:, None].clamp_min(float(eps))
    global_unit = global_derivatives / global_norm[:, None].clamp_min(float(eps))
    balanced_descent = -(local_unit + global_unit)
    local_slope = (local_derivatives * balanced_descent).sum(dim=1)
    global_slope = (global_derivatives * balanced_descent).sum(dim=1)
    tolerance = float(eps) * torch.maximum(local_norm, global_norm).clamp_min(1.0)
    pareto = valid & (local_slope < -tolerance) & (global_slope < -tolerance)
    return {
        "local_gradient_norm": local_norm,
        "global_gradient_norm": global_norm,
        "gradient_cosine": cosine,
        "pareto_direction_exists": pareto,
        "local_balanced_descent_slope": local_slope,
        "global_balanced_descent_slope": global_slope,
        "gradient_valid": valid,
    }
