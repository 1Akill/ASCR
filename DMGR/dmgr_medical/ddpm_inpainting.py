"""Mask-conditioned pixel-space DDPM inpainting baseline."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def cosine_beta_schedule(steps: int, s: float = 0.008) -> torch.Tensor:
    x = torch.linspace(0, steps, steps + 1)
    cumulative = torch.cos(((x / steps + s) / (1 + s)) * math.pi * 0.5) ** 2
    cumulative = cumulative / cumulative[0]
    return (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-4, 0.999)


def _time_embedding(timestep: torch.Tensor, channels: int) -> torch.Tensor:
    half = channels // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=timestep.device) / max(half - 1, 1))
    angles = timestep.float()[:, None] * frequencies[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class _TimeBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_channels, out_channels)
        self.norm1 = nn.GroupNorm(min(8, out_channels), out_channels)
        self.norm2 = nn.GroupNorm(min(8, out_channels), out_channels)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, image: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.norm1(self.conv1(image)))
        hidden = hidden + self.time(time)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip(image)


class ConditionalInpaintingUNet(nn.Module):
    def __init__(self, base_channels: int = 32, time_channels: int = 128) -> None:
        super().__init__()
        self.time_channels = time_channels
        self.time_mlp = nn.Sequential(nn.Linear(time_channels, time_channels), nn.SiLU(), nn.Linear(time_channels, time_channels))
        self.enc1 = _TimeBlock(3, base_channels, time_channels)
        self.enc2 = _TimeBlock(base_channels, base_channels * 2, time_channels)
        self.enc3 = _TimeBlock(base_channels * 2, base_channels * 4, time_channels)
        self.middle = _TimeBlock(base_channels * 4, base_channels * 4, time_channels)
        self.dec2 = _TimeBlock(base_channels * 6, base_channels * 2, time_channels)
        self.dec1 = _TimeBlock(base_channels * 3, base_channels, time_channels)
        self.output = nn.Conv2d(base_channels, 1, 3, padding=1)

    def forward(self, noisy: torch.Tensor, background: torch.Tensor, mask: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        time = self.time_mlp(_time_embedding(timestep, self.time_channels))
        first = self.enc1(torch.cat([noisy, background, mask], dim=1), time)
        second = self.enc2(F.avg_pool2d(first, 2), time)
        third = self.enc3(F.avg_pool2d(second, 2), time)
        middle = self.middle(third, time)
        up_second = F.interpolate(middle, size=second.shape[-2:], mode="nearest")
        up_second = self.dec2(torch.cat([up_second, second], dim=1), time)
        up_first = F.interpolate(up_second, size=first.shape[-2:], mode="nearest")
        return self.output(self.dec1(torch.cat([up_first, first], dim=1), time))


@torch.no_grad()
def sample_inpainting(
    model: nn.Module,
    background: torch.Tensor,
    mask: torch.Tensor,
    betas: torch.Tensor,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    device = background.device
    betas = betas.to(device)
    alphas = 1.0 - betas
    cumulative = torch.cumprod(alphas, dim=0)
    image = torch.randn(background.shape, device=device, generator=generator)
    batch = background.shape[0]
    for index in reversed(range(len(betas))):
        timestep = torch.full((batch,), index, device=device, dtype=torch.long)
        predicted_noise = model(image, background, mask, timestep)
        alpha, cumulative_alpha, beta = alphas[index], cumulative[index], betas[index]
        mean = (image - beta / torch.sqrt(1 - cumulative_alpha) * predicted_noise) / torch.sqrt(alpha)
        if index > 0:
            noise = torch.randn(image.shape, device=device, generator=generator)
            image = mean + torch.sqrt(beta) * noise
            known_noise = torch.randn(background.shape, device=device, generator=generator)
            known = torch.sqrt(cumulative[index - 1]) * background + torch.sqrt(1 - cumulative[index - 1]) * known_noise
        else:
            image = mean
            known = background
        image = image * mask + known * (1 - mask)
    return image.clamp(-1, 1) * mask + background * (1 - mask)
