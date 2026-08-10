"""Feature-space lesion prototypes for ASCR hard-negative repulsion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from dmgr_medical.patch_models import SmallPatchCNN


class ContrastivePatchEncoder(nn.Module):
    """Small-CNN feature trunk with unit-normalized 128-D embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = SmallPatchCNN()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feature = self.trunk.features(image).flatten(1)
        return F.normalize(feature, dim=1)


def save_contrastive_critic(
    path: Path,
    encoder: ContrastivePatchEncoder,
    *,
    positive_prototype: torch.Tensor,
    negative_prototypes: torch.Tensor,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "small_cnn_feature_trunk",
            "state_dict": encoder.state_dict(),
            "input_range": "minus_one_to_one",
            "positive_prototype": F.normalize(
                positive_prototype.detach().cpu().reshape(1, -1), dim=1
            ),
            "negative_prototypes": F.normalize(
                negative_prototypes.detach().cpu(), dim=1
            ),
            "metadata": metadata,
        },
        path,
    )


def load_contrastive_critic(
    path: Path, device: torch.device
) -> tuple[ContrastivePatchEncoder, torch.Tensor, torch.Tensor, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("input_range") != "minus_one_to_one":
        raise ValueError("contrastive critic input range must be minus_one_to_one")
    if payload.get("architecture") != "small_cnn_feature_trunk":
        raise ValueError("unsupported contrastive critic architecture")
    encoder = ContrastivePatchEncoder().to(device)
    encoder.load_state_dict(payload["state_dict"])
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    positive = F.normalize(payload["positive_prototype"].to(device), dim=1)
    negative = F.normalize(payload["negative_prototypes"].to(device), dim=1)
    return encoder, positive, negative, dict(payload.get("metadata", {}))


def prototype_repulsion_loss(
    encoder: nn.Module,
    guided: torch.Tensor,
    positive_prototype: torch.Tensor,
    negative_prototypes: torch.Tensor,
    *,
    margin: float,
    positive_weight: float = 1.0,
    negative_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    embedding = encoder(guided)
    positive_similarity = (embedding * positive_prototype).sum(dim=1).mean()
    negative_similarity = (
        embedding @ negative_prototypes.transpose(0, 1)
    ).amax(dim=1).mean()
    attraction = (1.0 - positive_similarity).square()
    repulsion = torch.relu(
        negative_similarity - positive_similarity + float(margin)
    ).square()
    loss = float(positive_weight) * attraction + float(negative_weight) * repulsion
    return loss, {
        "prototype_positive_similarity": positive_similarity,
        "prototype_hard_negative_similarity": negative_similarity,
        "prototype_attraction_loss": attraction,
        "prototype_repulsion_loss": repulsion,
    }
