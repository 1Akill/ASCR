"""Compact SPADE-conditioned lesion inpainting baseline."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SpadeNorm(nn.Module):
    def __init__(self, channels: int, hidden: int = 64) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.shared = nn.Sequential(nn.Conv2d(1, hidden, 3, padding=1), nn.ReLU(True))
        self.gamma = nn.Conv2d(hidden, channels, 3, padding=1)
        self.beta = nn.Conv2d(hidden, channels, 3, padding=1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = F.interpolate(mask, size=features.shape[-2:], mode="nearest")
        condition = self.shared(mask)
        return self.norm(features) * (1 + self.gamma(condition)) + self.beta(condition)


class SpadeResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = SpadeNorm(channels)
        self.norm2 = SpadeNorm(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.leaky_relu(self.norm1(features, mask), 0.2))
        hidden = self.conv2(F.leaky_relu(self.norm2(hidden, mask), 0.2))
        return features + hidden


class SpadeLesionGenerator(nn.Module):
    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, base_channels, 5, padding=2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),
        )
        self.blocks = nn.ModuleList([SpadeResidualBlock(base_channels * 4) for _ in range(4)])
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True), nn.Conv2d(base_channels, 1, 5, padding=2), nn.Tanh(),
        )

    def forward(self, background: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        features = self.encoder(torch.cat([background, mask], dim=1))
        for block in self.blocks:
            features = block(features, mask)
        return self.decoder(features)


class ConditionalPatchDiscriminator(nn.Module):
    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = [2, base_channels, base_channels * 2, base_channels * 4]
        for index in range(3):
            layers.extend([
                nn.utils.spectral_norm(nn.Conv2d(channels[index], channels[index + 1], 4, 2, 1)),
                nn.LeakyReLU(0.2, True),
            ])
        layers.append(nn.utils.spectral_norm(nn.Conv2d(channels[-1], 1, 3, padding=1)))
        self.network = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat([image, mask], dim=1))


def composite_inside_mask(
    background: torch.Tensor, generated: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return background * (1.0 - mask) + generated * mask
