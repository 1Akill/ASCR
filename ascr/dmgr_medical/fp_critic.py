"""Differentiable candidate critic distilled from the locked HistGB reducer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from dmgr_medical.patch_models import build_patch_model


def save_fp_critic(
    path: Path,
    model: nn.Module,
    *,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "small_cnn",
            "state_dict": model.state_dict(),
            "input_range": "minus_one_to_one",
            "metadata": metadata,
        },
        path,
    )


def load_fp_critic(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("input_range") != "minus_one_to_one":
        raise ValueError("FP critic input range must be minus_one_to_one")
    model = build_patch_model(str(payload["architecture"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, dict(payload.get("metadata", {}))


def fp_critic_dual_margin_loss(
    critic: nn.Module,
    guided: torch.Tensor,
    original: torch.Tensor,
    *,
    target_probability: float,
    relative_margin: float,
    relative_weight: float = 1.0,
    hard_negative_probability: float | None = None,
    hard_negative_margin: float = 0.0,
    hard_negative_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Require a lesion-like absolute score and gain over its background anchor."""
    guided_probability = torch.sigmoid(critic(guided)).mean()
    with torch.no_grad():
        original_probability = torch.sigmoid(critic(original.detach())).mean()
    absolute = torch.relu(
        torch.as_tensor(target_probability, device=guided.device, dtype=guided.dtype)
        - guided_probability
    ).square()
    relative = torch.relu(
        torch.as_tensor(relative_margin, device=guided.device, dtype=guided.dtype)
        - (guided_probability - original_probability)
    ).square()
    if hard_negative_probability is None or float(hard_negative_weight) == 0.0:
        hard_negative = torch.zeros((), device=guided.device, dtype=guided.dtype)
    else:
        required_probability = min(
            float(hard_negative_probability) + float(hard_negative_margin), 1.0
        )
        hard_negative = torch.relu(
            torch.as_tensor(
                required_probability, device=guided.device, dtype=guided.dtype
            )
            - guided_probability
        ).square()
    loss = (
        absolute
        + float(relative_weight) * relative
        + float(hard_negative_weight) * hard_negative
    )
    return loss, {
        "critic_guided_probability": guided_probability,
        "critic_original_probability": original_probability,
        "critic_absolute_loss": absolute,
        "critic_relative_loss": relative,
        "critic_hard_negative_loss": hard_negative,
    }
