"""Sample Tail-Response Conditioning (STRC) utilities.

STRC predicts a sample's worst-context paired detector response and subtracts
the latent gradient of that prediction from ASCR's implied noise estimate.
Certificate construction and guidance remain independent for CPU testing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


STRC_CHECKPOINT_VERSION = 2
STRC_MIDDLE_TRACE_TIMESTEPS = (149, 124, 99, 74, 49)
STRC_GENERATION_METADATA_FIELDS = (
    "lesion_area_fraction",
    "support_area_fraction",
    "anatomy_mean",
    "anatomy_max",
    "local_mean",
    "local_std",
    "background_region_mean",
    "background_region_std",
    "top_fraction",
    "left_fraction",
    "patch_height_fraction",
    "patch_width_fraction",
    "density_normalized",
    "view_cc",
    "view_mlo",
    "laterality_left",
    "laterality_right",
    "calcification_indicator",
    "carrier_projection_enabled",
    "carrier_residual_strength",
)


@dataclass(frozen=True)
class STRCGuidanceConfig:
    """Runtime controls for optional middle-trajectory epsilon guidance."""

    guidance_scale: float = 0.0
    start_fraction: float = 0.25
    end_fraction: float = 0.75
    gradient_clip: float = 1.0
    support_only: bool = True

    def validate(self) -> None:
        if self.guidance_scale < 0.0:
            raise ValueError("STRC guidance_scale must be non-negative")
        if not 0.0 <= self.start_fraction <= self.end_fraction <= 1.0:
            raise ValueError(
                "STRC fractions must satisfy 0 <= start_fraction <= "
                "end_fraction <= 1"
            )
        if self.gradient_clip < 0.0:
            raise ValueError("STRC gradient_clip must be non-negative")


def tail_response_certificate(
    sensitivity_with: torch.Tensor,
    sensitivity_without: torch.Tensor,
    tail_with: torch.Tensor,
    tail_without: torch.Tensor,
    *,
    sensitivity_scale: float | torch.Tensor,
    tail_scale: float | torch.Tensor,
    quantile: float = 0.05,
) -> torch.Tensor:
    """Compute the lower-quantile simultaneous paired-response certificate.

    The leading dimension indexes samples. Remaining dimensions index the
    locked contexts (model, seed, and domain). Higher sensitivity is desirable;
    lower normal-tail response is desirable.
    """

    tensors = (
        sensitivity_with,
        sensitivity_without,
        tail_with,
        tail_without,
    )
    if any(value.shape != sensitivity_with.shape for value in tensors[1:]):
        raise ValueError("STRC paired response tensors must have identical shapes")
    if sensitivity_with.ndim < 2:
        raise ValueError("STRC response tensors require sample and context dimensions")
    if not all(bool(torch.isfinite(value).all()) for value in tensors):
        raise ValueError("STRC paired response tensors must be finite")
    if not 0.0 <= float(quantile) <= 1.0:
        raise ValueError("STRC quantile must be in [0, 1]")

    sensitivity_scale_tensor = torch.as_tensor(
        sensitivity_scale,
        device=sensitivity_with.device,
        dtype=sensitivity_with.dtype,
    )
    tail_scale_tensor = torch.as_tensor(
        tail_scale,
        device=sensitivity_with.device,
        dtype=sensitivity_with.dtype,
    )
    if not bool(torch.isfinite(sensitivity_scale_tensor).all()) or not bool(
        torch.isfinite(tail_scale_tensor).all()
    ):
        raise ValueError("STRC response scales must be finite")
    if bool((sensitivity_scale_tensor <= 0).any()) or bool(
        (tail_scale_tensor <= 0).any()
    ):
        raise ValueError("STRC response scales must be positive")

    sensitivity_gain = (sensitivity_with - sensitivity_without) / sensitivity_scale_tensor
    tail_reduction = (tail_without - tail_with) / tail_scale_tensor
    simultaneous = torch.minimum(sensitivity_gain, tail_reduction)
    contexts = simultaneous.reshape(simultaneous.shape[0], -1)
    return torch.quantile(
        contexts,
        float(quantile),
        dim=1,
        interpolation="lower",
    )


class STRCResponsePredictor(nn.Module):
    """Predict a calibrated response margin from latent statistics and context."""

    def __init__(
        self,
        *,
        input_channels: int = 1,
        metadata_dim: int = len(STRC_GENERATION_METADATA_FIELDS),
        hidden_dim: int = 256,
        num_hidden_layers: int = 3,
        timestep_embedding_dim: int = 16,
    ) -> None:
        super().__init__()
        if (
            input_channels < 1
            or metadata_dim < 0
            or hidden_dim < 1
            or num_hidden_layers < 1
            or timestep_embedding_dim < 2
            or timestep_embedding_dim % 2
        ):
            raise ValueError("Invalid STRC predictor dimensions")
        self.input_channels = int(input_channels)
        self.metadata_dim = int(metadata_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_hidden_layers = int(num_hidden_layers)
        self.timestep_embedding_dim = int(timestep_embedding_dim)
        feature_dim = (
            2 * self.input_channels
            + self.timestep_embedding_dim
            + self.metadata_dim
        )
        layers: list[nn.Module] = []
        for layer_index in range(self.num_hidden_layers):
            layers.extend(
                [
                    nn.Linear(
                        feature_dim if layer_index == 0 else self.hidden_dim,
                        self.hidden_dim,
                    ),
                    nn.GELU(),
                    nn.LayerNorm(self.hidden_dim),
                ]
            )
        layers.append(nn.Linear(self.hidden_dim, 1))
        self.network = nn.Sequential(*layers)
        self.register_buffer("calibration_scale", torch.ones(()))
        self.register_buffer("calibration_bias", torch.zeros(()))

    def architecture(self) -> dict[str, int]:
        return {
            "input_channels": self.input_channels,
            "metadata_dim": self.metadata_dim,
            "hidden_dim": self.hidden_dim,
            "num_hidden_layers": self.num_hidden_layers,
            "timestep_embedding_dim": self.timestep_embedding_dim,
        }

    def set_calibration(self, *, scale: float, bias: float) -> None:
        if not torch.isfinite(torch.tensor([scale, bias])).all():
            raise ValueError("STRC calibration parameters must be finite")
        self.calibration_scale.fill_(float(scale))
        self.calibration_bias.fill_(float(bias))

    def _timestep_embedding(self, fraction: torch.Tensor) -> torch.Tensor:
        if fraction.ndim != 1:
            raise ValueError("STRC timestep fraction must have shape [B]")
        if not bool(torch.isfinite(fraction).all()) or bool(
            ((fraction < 0.0) | (fraction > 1.0)).any()
        ):
            raise ValueError("STRC timestep fractions must be finite and in [0, 1]")
        half = self.timestep_embedding_dim // 2
        frequencies = torch.pow(
            torch.as_tensor(10_000.0, device=fraction.device, dtype=fraction.dtype),
            -torch.arange(half, device=fraction.device, dtype=fraction.dtype)
            / max(half - 1, 1),
        )
        angles = fraction[:, None] * frequencies[None, :] * (2.0 * torch.pi)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    def forward_raw(
        self,
        latent: torch.Tensor,
        timestep_fraction: torch.Tensor,
        metadata: torch.Tensor | None,
    ) -> torch.Tensor:
        if latent.ndim != 4 or latent.shape[1] != self.input_channels:
            raise ValueError(
                f"STRC latent must have shape [B, {self.input_channels}, H, W]"
            )
        return self.forward_pooled(
            latent.mean(dim=(-2, -1)),
            latent.amax(dim=(-2, -1)),
            timestep_fraction,
            metadata,
        )

    def forward_pooled(
        self,
        channel_mean: torch.Tensor,
        channel_max: torch.Tensor,
        timestep_fraction: torch.Tensor,
        metadata: torch.Tensor | None,
    ) -> torch.Tensor:
        """Predict from the exact pooled features used during generation."""

        expected = (timestep_fraction.shape[0], self.input_channels)
        if channel_mean.shape != expected or channel_max.shape != expected:
            raise ValueError(
                f"STRC pooled latent features must have shape {expected}"
            )
        if channel_mean.device != channel_max.device:
            raise ValueError("STRC pooled latent features must share a device")
        if not bool(torch.isfinite(channel_mean).all()) or not bool(
            torch.isfinite(channel_max).all()
        ):
            raise ValueError("STRC pooled latent features must be finite")
        if bool((channel_max < channel_mean).any()):
            raise ValueError("STRC channel maxima must not be below channel means")
        features = [
            channel_mean,
            channel_max,
            self._timestep_embedding(
                timestep_fraction.to(device=channel_mean.device, dtype=channel_mean.dtype)
            ),
        ]
        if self.metadata_dim:
            if metadata is None or metadata.shape != (expected[0], self.metadata_dim):
                raise ValueError(
                    f"STRC metadata must have shape [{expected[0]}, {self.metadata_dim}]"
                )
            if metadata.device != channel_mean.device:
                raise ValueError("STRC metadata and pooled features must share a device")
            if not bool(torch.isfinite(metadata).all()):
                raise ValueError("STRC metadata must be finite")
            features.append(metadata.to(dtype=channel_mean.dtype))
        elif metadata is not None and metadata.numel() != 0:
            raise ValueError("This STRC predictor was built without metadata inputs")
        return self.network(torch.cat(features, dim=1)).squeeze(1)

    def forward(
        self,
        latent: torch.Tensor,
        timestep_fraction: torch.Tensor,
        metadata: torch.Tensor | None,
    ) -> torch.Tensor:
        raw = self.forward_raw(latent, timestep_fraction, metadata)
        return raw * self.calibration_scale + self.calibration_bias


def save_strc_predictor(
    path: Path,
    predictor: STRCResponsePredictor,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a versioned predictor package for trajectory guidance."""

    if predictor.metadata_dim not in {0, len(STRC_GENERATION_METADATA_FIELDS)}:
        raise ValueError("STRC predictor metadata dimension is not checkpointable")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "dmgr_strc_response_predictor",
            "version": STRC_CHECKPOINT_VERSION,
            "architecture": predictor.architecture(),
            "state_dict": predictor.state_dict(),
            "input_range": "minus_one_to_one",
            "target": "worst_context_paired_response_margin",
            "feature_adapter": "channel_mean_max_v1",
            "generation_metadata_fields": list(STRC_GENERATION_METADATA_FIELDS),
            "metadata": dict(metadata or {}),
        },
        path,
    )


def load_strc_predictor(
    path: Path,
    device: torch.device,
) -> tuple[STRCResponsePredictor, dict[str, Any]]:
    """Load and freeze a versioned STRC predictor package."""

    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != "dmgr_strc_response_predictor":
        raise ValueError("Not a DMGR STRC predictor checkpoint")
    if int(payload.get("version", -1)) != STRC_CHECKPOINT_VERSION:
        raise ValueError("Unsupported STRC predictor checkpoint version")
    if payload.get("input_range") != "minus_one_to_one":
        raise ValueError("STRC predictor input range must be minus_one_to_one")
    if payload.get("target") != "worst_context_paired_response_margin":
        raise ValueError("STRC predictor target is incompatible")
    if payload.get("feature_adapter") != "channel_mean_max_v1":
        raise ValueError("STRC predictor feature adapter is incompatible")
    architecture = payload.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("STRC checkpoint is missing architecture metadata")
    predictor = STRCResponsePredictor(**architecture)
    metadata_fields = tuple(payload.get("generation_metadata_fields", ()))
    if predictor.metadata_dim and (
        metadata_fields != STRC_GENERATION_METADATA_FIELDS
        or predictor.metadata_dim != len(metadata_fields)
    ):
        raise ValueError("STRC checkpoint generation metadata schema is incompatible")
    predictor.load_state_dict(payload["state_dict"])
    predictor.to(device).eval().requires_grad_(False)
    metadata = dict(payload.get("metadata", {}))
    metadata["checkpoint_version"] = STRC_CHECKPOINT_VERSION
    metadata["architecture"] = architecture
    metadata["generation_metadata_fields"] = list(metadata_fields)
    return predictor, metadata


def _density_value(value: object) -> float:
    text = str(value or "").strip().upper()
    mapping = {"A": 0.25, "B": 0.50, "C": 0.75, "D": 1.0}
    if text in mapping:
        return mapping[text]
    for token in text.replace("BI-RADS", "").replace("BIRADS", "").split():
        try:
            numeric = float(token)
        except ValueError:
            continue
        if 1.0 <= numeric <= 4.0:
            return numeric / 4.0
    return 0.0


def build_strc_generation_metadata(
    *,
    backgrounds: torch.Tensor,
    locals_x0: torch.Tensor,
    core_crops: torch.Tensor,
    support_canvases: torch.Tensor,
    anatomy_rho_crops: torch.Tensor,
    top_left: list[tuple[int, int]],
    clinical_metadata: list[dict[str, str]],
    carrier_projection_enabled: bool = False,
    carrier_residual_strength: float = 1.0,
) -> torch.Tensor:
    """Encode the locked generation context using a fixed numeric schema."""

    if not 0.0 <= float(carrier_residual_strength) <= 1.0:
        raise ValueError("carrier_residual_strength must be in [0, 1]")
    batch = backgrounds.shape[0]
    tensors = (locals_x0, core_crops, anatomy_rho_crops)
    if backgrounds.ndim != 4 or any(value.ndim != 4 for value in tensors):
        raise ValueError("STRC metadata inputs must be four-dimensional tensors")
    if support_canvases.shape != backgrounds.shape:
        raise ValueError("STRC support canvases must match backgrounds")
    if not (
        locals_x0.shape[0]
        == core_crops.shape[0]
        == anatomy_rho_crops.shape[0]
        == batch
        == len(top_left)
        == len(clinical_metadata)
    ):
        raise ValueError("STRC metadata batch dimensions do not match")
    if not all(
        bool(torch.isfinite(value).all())
        for value in (backgrounds, locals_x0, core_crops, anatomy_rho_crops)
    ):
        raise ValueError("STRC metadata inputs must be finite")

    canvas_height, canvas_width = backgrounds.shape[-2:]
    patch_height, patch_width = locals_x0.shape[-2:]
    rows: list[list[float]] = []
    for item, ((top, left), metadata) in enumerate(
        zip(top_left, clinical_metadata, strict=True)
    ):
        bottom, right = top + patch_height, left + patch_width
        if top < 0 or left < 0 or bottom > canvas_height or right > canvas_width:
            raise ValueError("STRC metadata insertion coordinates are out of bounds")
        support_crop = support_canvases[
            item : item + 1, :, top:bottom, left:right
        ]
        background_crop = backgrounds[
            item : item + 1, :, top:bottom, left:right
        ]
        view = str(metadata.get("view", "")).strip().upper()
        laterality = str(metadata.get("laterality", "")).strip().upper()
        abnormality = " ".join(
            [
                str(metadata.get("abnormality_type", "")),
                str(metadata.get("calc_type", "")),
            ]
        ).upper()
        local = locals_x0[item]
        anatomy = anatomy_rho_crops[item]
        rows.append(
            [
                float(core_crops[item].mean()),
                float(support_crop.mean()),
                float(anatomy.mean()),
                float(anatomy.max()),
                float(local.mean()),
                float(local.std(unbiased=False)),
                float(background_crop.mean()),
                float(background_crop.std(unbiased=False)),
                float(top) / max(canvas_height - patch_height, 1),
                float(left) / max(canvas_width - patch_width, 1),
                float(patch_height) / canvas_height,
                float(patch_width) / canvas_width,
                _density_value(metadata.get("breast_density", "")),
                float("CC" in view),
                float("MLO" in view),
                float(laterality.startswith("L")),
                float(laterality.startswith("R")),
                float("CALC" in abnormality),
                float(bool(carrier_projection_enabled)),
                float(carrier_residual_strength),
            ]
        )
    result = torch.tensor(rows, device=backgrounds.device, dtype=backgrounds.dtype)
    expected = (batch, len(STRC_GENERATION_METADATA_FIELDS))
    if result.shape != expected:
        raise RuntimeError(f"STRC metadata encoder produced {result.shape}, expected {expected}")
    return result


def strc_step_active(
    step: int,
    total_steps: int,
    *,
    start_fraction: float = 0.25,
    end_fraction: float = 0.75,
) -> bool:
    """Return whether a reverse-diffusion timestep is in the active window."""

    config = STRCGuidanceConfig(
        start_fraction=start_fraction,
        end_fraction=end_fraction,
    )
    config.validate()
    if total_steps < 1 or not 0 <= int(step) < int(total_steps):
        raise ValueError("STRC step must be inside the diffusion trajectory")
    if int(step) == 0:
        return False
    progress = 1.0 if total_steps == 1 else 1.0 - float(step) / (total_steps - 1)
    tolerance = 1e-12
    return start_fraction - tolerance <= progress <= end_fraction + tolerance


def apply_strc_epsilon_guidance(
    x_t: torch.Tensor,
    pred_x0: torch.Tensor,
    predictor: nn.Module | None,
    *,
    diffusion: Any,
    timestep: torch.Tensor,
    total_steps: int,
    guidance_scale: float,
    support_mask: torch.Tensor | None = None,
    metadata: torch.Tensor | None = None,
    gradient_clip: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float | list[float]]]:
    """Subtract the response-margin gradient from epsilon prediction.

    The predictor differentiates the calibrated margin with respect to ``x_t``.
    Support-only RMS normalization uses only active support pixels, preventing
    lesion size from changing the effective guidance scale.
    """

    if guidance_scale < 0.0 or gradient_clip < 0.0:
        raise ValueError("STRC guidance scale and gradient clip must be non-negative")
    if predictor is None or guidance_scale == 0.0:
        return pred_x0, {
            "strc_active": 0.0,
            "strc_predicted_margin": 0.0,
            "strc_gradient_rms": 0.0,
            "strc_update_rms": 0.0,
            "_strc_predicted_margin_per_item": [],
            "_strc_gradient_rms_per_item": [],
            "_strc_update_rms_per_item": [],
        }
    if x_t.shape != pred_x0.shape:
        raise ValueError("STRC x_t and pred_x0 must have identical shapes")
    if support_mask is not None and support_mask.shape != x_t.shape:
        raise ValueError("STRC support mask must match x_t")
    if timestep.shape != (x_t.shape[0],):
        raise ValueError("STRC timestep must have shape [B]")
    if bool((timestep <= 0).any()):
        raise ValueError("STRC epsilon guidance is undefined at timestep zero")
    if total_steps < 1:
        raise ValueError("STRC total_steps must be positive")
    if not hasattr(diffusion, "_predict_eps_from_xstart") or not hasattr(
        diffusion, "_predict_xstart_from_eps"
    ):
        raise TypeError("STRC diffusion must expose epsilon/x0 conversion methods")

    # The sampler runs under inference_mode; explicitly create a normal autograd
    # island only for the small frozen response predictor.
    with torch.inference_mode(False), torch.enable_grad():
        latent = x_t.detach().clone().requires_grad_(True)
        base_pred_x0 = pred_x0.detach().clone()
        predictor_input = latent
        expected_channels = getattr(predictor, "input_channels", latent.shape[1])
        if expected_channels == latent.shape[1] + 1 and support_mask is not None:
            predictor_input = torch.cat(
                [latent, support_mask.detach().clone().to(dtype=latent.dtype)], dim=1
            )
        elif expected_channels != latent.shape[1]:
            raise ValueError(
                "STRC predictor channels do not match x_t; a single additional "
                "support-mask channel is supported"
            )
        timestep_fraction = timestep.to(dtype=latent.dtype) / max(total_steps - 1, 1)
        predicted_margin = predictor(
            predictor_input,
            timestep_fraction,
            metadata,
        )
        if predicted_margin.shape != (pred_x0.shape[0],):
            raise ValueError("STRC predictor must return one scalar per sample")
        if not bool(torch.isfinite(predicted_margin).all()):
            raise RuntimeError("STRC predictor produced non-finite margins")
        gradient = torch.autograd.grad(predicted_margin.sum(), latent)[0]
        if not bool(torch.isfinite(gradient).all()):
            raise RuntimeError("STRC predictor produced non-finite latent gradients")
        if support_mask is not None:
            active = support_mask.detach().clone().to(dtype=gradient.dtype)
            gradient = gradient * active
            active_count = active.flatten(1).sum(dim=1).clamp_min(1.0)
            gradient_rms = (
                gradient.square().flatten(1).sum(dim=1) / active_count
            ).sqrt()
        else:
            active = None
            gradient_rms = gradient.square().flatten(1).mean(dim=1).sqrt()
        normalized = gradient / gradient_rms.clamp_min(1e-8).view(-1, 1, 1, 1)
        if gradient_clip > 0.0:
            normalized = normalized.clamp(-float(gradient_clip), float(gradient_clip))
        epsilon = diffusion._predict_eps_from_xstart(
            latent.detach(), timestep, base_pred_x0
        )
        epsilon_update = -float(guidance_scale) * normalized
        guided_epsilon = epsilon + epsilon_update
        result = diffusion._predict_xstart_from_eps(
            latent.detach(), timestep, guided_epsilon
        )
        if active is not None:
            result = result * active + base_pred_x0 * (1.0 - active)
        if not bool(torch.isfinite(result).all()):
            raise RuntimeError("STRC epsilon guidance produced non-finite x0")

    diagnostics = {
        "strc_active": 1.0,
        "strc_predicted_margin": float(predicted_margin.detach().mean().cpu()),
        "strc_gradient_rms": float(gradient_rms.detach().mean().cpu()),
        "strc_update_rms": float(
            epsilon_update.detach().square().flatten(1).mean(dim=1).sqrt().mean().cpu()
        ),
        "_strc_predicted_margin_per_item": (
            predicted_margin.detach().cpu().tolist()
        ),
        "_strc_gradient_rms_per_item": gradient_rms.detach().cpu().tolist(),
        "_strc_update_rms_per_item": (
            epsilon_update.detach().square().flatten(1).mean(dim=1).sqrt().cpu().tolist()
        ),
    }
    return result.detach(), diagnostics


def guidance_metadata(config: STRCGuidanceConfig) -> dict[str, Any]:
    """Serialize runtime guidance settings without checkpoint weights."""

    config.validate()
    return asdict(config)
