"""Detector-tail gradient conflict control for ASCR trajectory candidates."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from dmgr_medical.patch_models import build_patch_model
from dmgr_medical.strc_response import freeze_batch_norm


TAIL_GRADIENT_CONTROLLER_VERSION = 1


def detector_parameters(model: nn.Module) -> tuple[nn.Parameter, ...]:
    return tuple(parameter for parameter in model.parameters() if parameter.requires_grad)


def build_tail_parameter_gradients(
    model: nn.Module,
    negative_images: torch.Tensor,
    *,
    tail_fraction: float = 0.25,
) -> tuple[torch.Tensor, ...]:
    """Freeze the train-negative high-score-tail gradient for one detector."""

    if negative_images.ndim != 4 or negative_images.shape[1] != 1:
        raise ValueError("Tail-gradient negatives must have shape [N, 1, H, W]")
    if len(negative_images) < 1 or not 0.0 < float(tail_fraction) <= 1.0:
        raise ValueError("Tail-gradient control requires negatives and tail_fraction in (0, 1]")
    model.eval()
    freeze_batch_norm(model)
    parameters = detector_parameters(model)
    logits = model(negative_images)
    tail_count = max(1, int(math.ceil(len(logits) * float(tail_fraction))))
    tail_proxy = torch.topk(logits, tail_count).values.mean()
    gradients = torch.autograd.grad(tail_proxy, parameters, allow_unused=True)
    return tuple(
        torch.zeros_like(parameter) if gradient is None else gradient.detach().clone()
        for parameter, gradient in zip(parameters, gradients, strict=True)
    )


class TailGradientConflictController(nn.Module):
    """Penalize candidate updates opposed to a detector's normal-tail gradient."""

    def __init__(
        self,
        detector: nn.Module,
        tail_gradients: tuple[torch.Tensor, ...],
        *,
        ranking_margin: float = 0.0,
        loss_divisor: float = 66.0,
    ) -> None:
        super().__init__()
        if ranking_margin < 0.0 or loss_divisor <= 0.0:
            raise ValueError("Tail-gradient ranking margin/divisor are invalid")
        parameters = detector_parameters(detector)
        if len(parameters) != len(tail_gradients):
            raise ValueError("Tail-gradient tensors do not match detector parameters")
        self.detector = detector.eval()
        freeze_batch_norm(self.detector)
        self.ranking_margin = float(ranking_margin)
        self.loss_divisor = float(loss_divisor)
        for index, (parameter, gradient) in enumerate(
            zip(parameters, tail_gradients, strict=True)
        ):
            if gradient.shape != parameter.shape or not bool(torch.isfinite(gradient).all()):
                raise ValueError("Tail-gradient tensor is incompatible or non-finite")
            self.register_buffer(f"tail_gradient_{index}", gradient.detach().clone())

    def tail_gradients(self) -> tuple[torch.Tensor, ...]:
        return tuple(
            getattr(self, f"tail_gradient_{index}")
            for index in range(len(detector_parameters(self.detector)))
        )

    def conflict_loss(
        self,
        candidate: torch.Tensor,
        carrier: torch.Tensor,
        *,
        eps: float = 1e-12,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if candidate.shape != carrier.shape or candidate.ndim != 4:
            raise ValueError("Tail-gradient candidate/carrier tensors must match")
        pair_logits = self.detector(torch.cat([candidate, carrier.detach()], dim=0))
        batch = len(candidate)
        ranking = torch.nn.functional.softplus(
            pair_logits.new_tensor(self.ranking_margin)
            - (pair_logits[:batch] - pair_logits[batch:])
        ).mean() / self.loss_divisor
        parameters = detector_parameters(self.detector)
        candidate_gradients = torch.autograd.grad(
            ranking,
            parameters,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )
        dot = ranking.new_zeros(())
        candidate_norm = ranking.new_zeros(())
        tail_norm = ranking.new_zeros(())
        for parameter, candidate_gradient, tail_gradient in zip(
            parameters, candidate_gradients, self.tail_gradients(), strict=True
        ):
            gradient = (
                torch.zeros_like(parameter)
                if candidate_gradient is None
                else candidate_gradient
            )
            dot = dot + (gradient * tail_gradient).sum()
            candidate_norm = candidate_norm + gradient.square().sum()
            tail_norm = tail_norm + tail_gradient.square().sum()
        # Add epsilon inside the square root.  At an identical candidate/carrier
        # pair the parameter-gradient norm is exactly zero; sqrt(x).clamp_min()
        # still differentiates through sqrt(0) and produces NaN second-order
        # derivatives.
        cosine = dot / (
            (candidate_norm + eps).sqrt() * (tail_norm + eps).sqrt()
        )
        conflict = torch.relu(-cosine).square()
        return conflict, {
            "tail_gradient_dot": dot,
            "tail_gradient_cosine": cosine,
            "tail_gradient_conflict_loss": conflict,
        }


def save_tail_gradient_controller(
    path: Path,
    controller: TailGradientConflictController,
    *,
    architecture: str,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "ascr_tail_gradient_controller",
            "version": TAIL_GRADIENT_CONTROLLER_VERSION,
            "architecture": architecture,
            "detector_state_dict": controller.detector.state_dict(),
            "tail_gradients": [value.cpu() for value in controller.tail_gradients()],
            "ranking_margin": controller.ranking_margin,
            "loss_divisor": controller.loss_divisor,
            "metadata": metadata,
        },
        path,
    )


def load_tail_gradient_controller(
    path: Path, device: torch.device
) -> tuple[TailGradientConflictController, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != "ascr_tail_gradient_controller":
        raise ValueError("Not an ASCR tail-gradient controller")
    if int(payload.get("version", -1)) != TAIL_GRADIENT_CONTROLLER_VERSION:
        raise ValueError("Unsupported tail-gradient controller version")
    detector = build_patch_model(str(payload["architecture"])).to(device)
    detector.load_state_dict(payload["detector_state_dict"])
    detector.requires_grad_(True).eval()
    controller = TailGradientConflictController(
        detector,
        tuple(value.to(device) for value in payload["tail_gradients"]),
        ranking_margin=float(payload["ranking_margin"]),
        loss_divisor=float(payload["loss_divisor"]),
    ).to(device)
    return controller, dict(payload.get("metadata", {}))
