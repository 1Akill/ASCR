"""Single-channel patch-classification model factory."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


MODEL_ARCHITECTURES = {
    "small_cnn", "resnet18", "densenet121", "efficientnet_b0", "convnext_tiny",
}


class SmallPatchCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(image).flatten(1)).squeeze(1)


class _SqueezedLogitModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image).squeeze(1)


def build_patch_model(architecture: str) -> nn.Module:
    if architecture == "small_cnn":
        return SmallPatchCNN()
    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif architecture == "densenet121":
        model = models.densenet121(weights=None)
        model.features.conv0 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        first = model.features[0][0]
        model.features[0][0] = nn.Conv2d(1, first.out_channels, first.kernel_size,
                                         first.stride, first.padding, bias=False)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    elif architecture == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        first = model.features[0][0]
        model.features[0][0] = nn.Conv2d(1, first.out_channels, first.kernel_size,
                                         first.stride, first.padding, bias=False)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    else:
        raise ValueError(f"unknown model architecture: {architecture}")
    return _SqueezedLogitModel(model)
