"""EMA checkpoint loading and unconditional DDIM sampling helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn

from dmgr_medical.training import build_model_and_diffusion
from guided_diffusion.gaussian_diffusion import _extract_into_tensor


REQUIRED_CHECKPOINT_KEYS = {"step", "ema", "config"}
REQUIRED_MODEL_CONFIG_KEYS = {
    "image_size", "in_channels", "num_channels", "num_res_blocks",
    "channel_mult", "num_heads", "num_heads_upsample", "num_head_channels",
    "attention_resolutions", "dropout", "class_cond", "use_checkpoint",
    "use_scale_shift_norm", "resblock_updown", "use_fp16",
    "use_new_attention_order", "learn_sigma",
}
REQUIRED_DIFFUSION_CONFIG_KEYS = {
    "diffusion_steps",
    "noise_schedule",
    "timestep_respacing",
    "use_kl",
    "predict_xstart",
    "rescale_timesteps",
    "rescale_learned_sigmas",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_step(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Checkpoint step must be a non-negative int")
    return value


def save_sample_artifacts(
    samples: torch.Tensor,
    output_dir: Path,
    metadata: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Persist normalized single-channel samples and reproducibility metadata."""
    if samples.ndim != 4 or samples.shape[0] < 1 or samples.shape[1] != 1:
        raise ValueError("Samples must have shape (N, 1, H, W) with N >= 1")

    output_dir = Path(output_dir)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    existing_pngs = list(samples_dir.glob("*.png"))
    if existing_pngs and not overwrite:
        raise FileExistsError(f"Sample PNG files already exist in {samples_dir}")
    for path in existing_pngs:
        path.unlink()

    pixels = (
        ((samples.detach().cpu() + 1) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
    )
    height, width = pixels.shape[-2:]
    grid_side = math.ceil(math.sqrt(len(pixels)))
    grid = Image.new("L", (grid_side * width, grid_side * height))
    sample_sha256: dict[str, str] = {}
    for index, tensor in enumerate(pixels[:, 0]):
        image = Image.frombytes("L", (width, height), tensor.contiguous().numpy().tobytes())
        filename = f"sample_{index:05d}.png"
        path = samples_dir / filename
        image.save(path)
        grid.paste(image, ((index % grid_side) * width, (index // grid_side) * height))
        sample_sha256[filename] = _sha256(path)

    grid_path = output_dir / "grid.png"
    grid.save(grid_path)
    result = dict(metadata)
    result.update(
        {
            "num_samples": len(pixels),
            "sample_sha256": sample_sha256,
            "grid_sha256": _sha256(grid_path),
        }
    )
    metadata_path = output_dir / "metadata.json"
    temporary = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(metadata_path)
    return result


def sample_checkpoint(
    checkpoint: Path,
    output_dir: Path,
    num_samples: int,
    batch_size: int,
    ddim_steps: int,
    seed: int,
    device: str | torch.device,
    *,
    overwrite: bool = False,
    sampler: str = "ddim",
    class_idx: int | None = None,
) -> dict[str, Any]:
    """Export EMA weights, generate exactly requested batches, and save them."""
    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    samples_dir = output_dir / "samples"
    if list(samples_dir.glob("*.png")) and not overwrite:
        raise FileExistsError(f"Sample PNG files already exist in {samples_dir}")
    for name, value in (
        ("num_samples", num_samples),
        ("batch_size", batch_size),
        ("ddim_steps", ddim_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive int")
    if sampler not in {"ddim", "ddpm"}:
        raise ValueError("sampler must be 'ddim' or 'ddpm'")
    output_dir.mkdir(parents=True, exist_ok=True)
    ema_path = output_dir / "ema.pt"
    export_ema_checkpoint(checkpoint, ema_path)
    package = load_ema_package(ema_path)
    torch_device = torch.device(device)
    model, diffusion = build_ema_model(
        package, torch_device, ddim_steps if sampler == "ddim" else None
    )
    image_size = int(package["config"]["model"]["image_size"])

    started_at = time.perf_counter()
    batches = []
    for batch_start in range(0, num_samples, batch_size):
        current_batch_size = min(batch_size, num_samples - batch_start)
        sample_fn = ddim_sample if sampler == "ddim" else ddpm_sample
        batch = sample_fn(
            model,
            diffusion,
            (current_batch_size, 1, image_size, image_size),
            torch_device,
            seed + batch_start,
            class_idx=class_idx,
        )
        batches.append(batch.detach().cpu())
    samples = torch.cat(batches, dim=0)
    if len(samples) != num_samples:
        raise RuntimeError(
            f"Expected {num_samples} samples, got {len(samples)}"
        )
    elapsed_seconds = time.perf_counter() - started_at

    metadata = {
        "source_checkpoint": package.get(
            "source_checkpoint", str(checkpoint.resolve())
        ),
        "source_sha256": package["source_sha256"],
        "step": package["step"],
        "sample_shape": list(samples.shape[1:]),
        "batch_size": batch_size,
        "ddim_steps": ddim_steps if sampler == "ddim" else None,
        "sampler": sampler,
        "seed": seed,
        "device": str(torch_device),
        "elapsed_seconds": elapsed_seconds,
        "pytorch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    }
    return save_sample_artifacts(
        samples, output_dir, metadata, overwrite=overwrite
    )


def export_ema_checkpoint(source: Path, destination: Path) -> dict[str, Any]:
    source = Path(source).resolve()
    state = torch.load(source, map_location="cpu", weights_only=True)
    missing = REQUIRED_CHECKPOINT_KEYS - state.keys()
    if missing:
        raise ValueError(f"Checkpoint missing keys: {sorted(missing)}")
    package = {
        "step": _checkpoint_step(state["step"]),
        "ema": state["ema"],
        "config": state["config"],
        "source_checkpoint": str(source),
        "source_sha256": _sha256(source),
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(package, temporary)
    temporary.replace(destination)
    return package


def load_ema_package(path: Path) -> dict[str, Any]:
    package = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(package, Mapping):
        raise ValueError("EMA package must be a mapping")
    step = package.get("step")
    _checkpoint_step(step)
    ema = package.get("ema")
    if not isinstance(ema, Mapping) or not ema:
        raise ValueError("EMA state is absent or empty")
    config = package.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("Checkpoint config must be a mapping")
    model_config = config.get("model")
    if not isinstance(model_config, Mapping):
        raise ValueError("Checkpoint config.model must be a mapping")
    diffusion_config = config.get("diffusion")
    if not isinstance(diffusion_config, Mapping):
        raise ValueError("Checkpoint config.diffusion must be a mapping")
    missing_model = REQUIRED_MODEL_CONFIG_KEYS - model_config.keys()
    if missing_model:
        raise ValueError(
            f"Checkpoint config.model missing keys: {sorted(missing_model)}"
        )
    missing_diffusion = REQUIRED_DIFFUSION_CONFIG_KEYS - diffusion_config.keys()
    if missing_diffusion:
        raise ValueError(
            f"Checkpoint config.diffusion missing keys: {sorted(missing_diffusion)}"
        )
    image_size = model_config.get("image_size")
    if (
        isinstance(image_size, bool)
        or not isinstance(image_size, int)
        or image_size <= 0
    ):
        raise ValueError("Checkpoint model.image_size must be a positive int")
    in_channels = model_config.get("in_channels")
    if (
        isinstance(in_channels, bool)
        or not isinstance(in_channels, int)
        or in_channels != 1
    ):
        raise ValueError("Checkpoint model.in_channels must be 1")
    for key in ("num_channels", "num_res_blocks"):
        value = model_config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Checkpoint model.{key} must be a positive int")
    for key in ("num_heads", "num_heads_upsample", "num_head_channels"):
        value = model_config[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or (value != -1 and value <= 0)
        ):
            raise ValueError(
                f"Checkpoint model.{key} must be a positive int or -1"
            )
    for key in ("channel_mult", "attention_resolutions"):
        if not isinstance(model_config[key], str):
            raise ValueError(f"Checkpoint model.{key} must be a string")
    dropout = model_config["dropout"]
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not 0 <= dropout <= 1
    ):
        raise ValueError("Checkpoint model.dropout must be between 0 and 1")
    boolean_model_keys = (
        "class_cond", "use_checkpoint", "use_scale_shift_norm",
        "resblock_updown", "use_fp16", "use_new_attention_order", "learn_sigma",
    )
    for key in boolean_model_keys:
        if not isinstance(model_config[key], bool):
            raise ValueError(f"Checkpoint model.{key} must be a bool")
    if model_config.get("learn_sigma") is not True:
        raise ValueError("Checkpoint model.learn_sigma must be True")
    # class_cond may be True (morphology-conditioned models, path A)
    # or False (legacy unconditional models); both are valid.
    diffusion_steps = diffusion_config["diffusion_steps"]
    if (
        isinstance(diffusion_steps, bool)
        or not isinstance(diffusion_steps, int)
        or diffusion_steps <= 0
    ):
        raise ValueError(
            "Checkpoint diffusion.diffusion_steps must be a positive int"
        )
    noise_schedule = diffusion_config["noise_schedule"]
    if not isinstance(noise_schedule, str) or noise_schedule not in {"linear", "cosine"}:
        raise ValueError(
            "Checkpoint diffusion.noise_schedule must be 'linear' or 'cosine'"
        )
    if not isinstance(diffusion_config["timestep_respacing"], str):
        raise ValueError("Checkpoint diffusion.timestep_respacing must be a string")
    for key in (
        "use_kl", "predict_xstart", "rescale_timesteps", "rescale_learned_sigmas"
    ):
        if not isinstance(diffusion_config[key], bool):
            raise ValueError(f"Checkpoint diffusion.{key} must be a bool")
    return package


def build_ema_model(
    package: dict[str, Any], device: torch.device, ddim_steps: int | None
) -> tuple[nn.Module, Any]:
    config = copy.deepcopy(package["config"])
    if ddim_steps is None:
        config["diffusion"]["timestep_respacing"] = ""
    else:
        config["diffusion"]["timestep_respacing"] = f"ddim{ddim_steps}"
    model, diffusion = build_model_and_diffusion(config)
    model.load_state_dict(package["ema"])
    model.to(device)
    model.eval()
    return model, diffusion


@torch.inference_mode()
def ddim_sample(
    model: nn.Module,
    diffusion: Any,
    shape: tuple[int, ...],
    device: torch.device,
    seed: int,
    eta: float = 0.0,
    class_idx: int | None = None,
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(int(seed))
    image = torch.randn(shape, device=device, generator=generator)
    model_kwargs = {}
    if class_idx is not None:
        model_kwargs["y"] = torch.full(
            (shape[0],), int(class_idx), device=device, dtype=torch.long
        )
    for index in reversed(range(diffusion.num_timesteps)):
        timestep = torch.full(
            (shape[0],), index, device=device, dtype=torch.long
        )
        out = diffusion.p_mean_variance(
            model,
            image,
            timestep,
            clip_denoised=True,
            model_kwargs=model_kwargs,
        )
        epsilon = diffusion._predict_eps_from_xstart(
            image, timestep, out["pred_xstart"]
        )
        alpha = _extract_into_tensor(
            diffusion.alphas_cumprod, timestep, image.shape
        )
        alpha_previous = _extract_into_tensor(
            diffusion.alphas_cumprod_prev, timestep, image.shape
        )
        sigma = eta * torch.sqrt((1 - alpha_previous) / (1 - alpha))
        sigma *= torch.sqrt(1 - alpha / alpha_previous)
        mean = out["pred_xstart"] * torch.sqrt(alpha_previous)
        mean += torch.sqrt(
            torch.clamp(1 - alpha_previous - sigma.square(), min=0)
        ) * epsilon
        if eta and index:
            noise = torch.randn(
                image.shape, device=device, generator=generator
            )
            mean += sigma * noise
        image = mean
    if not torch.isfinite(image).all():
        raise FloatingPointError("DDIM produced non-finite samples")
    return image.clamp(-1, 1)


@torch.inference_mode()
def ddpm_sample(
    model: nn.Module,
    diffusion: Any,
    shape: tuple[int, ...],
    device: torch.device,
    seed: int,
    class_idx: int | None = None,
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(shape, device=device, generator=generator)
    sample = noise
    model_kwargs = {}
    if class_idx is not None:
        model_kwargs["y"] = torch.full(
            (shape[0],), int(class_idx), device=device, dtype=torch.long
        )
    for index in reversed(range(diffusion.num_timesteps)):
        timestep = torch.full(
            (shape[0],), index, device=device, dtype=torch.long
        )
        out = diffusion.p_mean_variance(
            model,
            sample,
            timestep,
            clip_denoised=True,
            model_kwargs=model_kwargs,
        )
        step_noise = torch.randn(
            sample.shape, device=device, generator=generator
        )
        nonzero_mask = (
            (timestep != 0).float().view(-1, *([1] * (len(sample.shape) - 1)))
        )
        sample = out["mean"] + nonzero_mask * torch.exp(
            0.5 * out["log_variance"]
        ) * step_noise
    if not torch.isfinite(sample).all():
        raise FloatingPointError("DDPM produced non-finite samples")
    return sample.clamp(-1, 1)
