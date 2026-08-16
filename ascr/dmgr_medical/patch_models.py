"""Single-channel patch-classification model factory."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


MODEL_ARCHITECTURES = {"resnet18", "densenet121"}


class _SqueezedLogitModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image).squeeze(1)


def build_patch_model(
    architecture: str,
) -> nn.Module:
    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif architecture == "densenet121":
        model = models.densenet121(weights=None)
        model.features.conv0 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    else:
        raise ValueError(f"unknown model architecture: {architecture}")
    return _SqueezedLogitModel(model)
