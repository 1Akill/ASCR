"""Modern single-GPU diffusion training for CBIS-DDSM patches."""

from __future__ import annotations

import copy
import json
import os
import random
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler

from dmgr_medical.data.dataset import PatchManifestDataset
from guided_diffusion.resample import LossAwareSampler, create_named_schedule_sampler
from guided_diffusion.script_util import create_model_and_diffusion
from utils.config import Config


_ENV_VAR_PATTERN = re.compile(r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<plain>[A-Za-z_][A-Za-z0-9_]*))")


def _expand_config_paths(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand_config_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_config_paths(item) for key, item in value.items()}
    return value


def _unresolved_environment_variables(value: Any) -> set[str]:
    if isinstance(value, str):
        return {
            match.group("braced") or match.group("plain")
            for match in _ENV_VAR_PATTERN.finditer(value)
        }
    if isinstance(value, list):
        result: set[str] = set()
        for item in value:
            result.update(_unresolved_environment_variables(item))
        return result
    if isinstance(value, dict):
        result: set[str] = set()
        for item in value.values():
            result.update(_unresolved_environment_variables(item))
        return result
    return set()


def load_training_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Training config must contain a YAML mapping")
    expanded = _expand_config_paths(config)
    unresolved = _unresolved_environment_variables(expanded)
    if unresolved:
        names = ", ".join(sorted(unresolved))
        raise ValueError(f"Training config contains unresolved environment variables: {names}")
    return expanded


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_and_diffusion(config: dict[str, Any]):
    model_config = dict(config["model"])
    diffusion_config = dict(config["diffusion"])
    runtime_config = Config(
        default_config_dict={
            **diffusion_config,
            "image_size": model_config["image_size"],
            "respace_interpolate": False,
        },
        use_argparse=False,
    )
    return create_model_and_diffusion(
        **model_config,
        **diffusion_config,
        conf=runtime_config,
    )


def _infinite(loader: DataLoader) -> Iterator[dict[str, Any]]:
    while True:
        yield from loader


def _autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    if dtype is None:
        raise ValueError("precision must be one of: fp32, bf16, fp16")
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters(), strict=True):
        ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers(), strict=True):
        ema_buffer.copy_(buffer)


def _make_loader(
    config: dict[str, Any],
    split: str,
    shuffle: bool,
    random_flip: bool,
) -> DataLoader:
    model_config = dict(config["model"])
    data_config = config["data"]
    training_config = config["training"]
    dataset = PatchManifestDataset(
        manifest_path=data_config["patch_manifest"],
        kind=data_config["kind"],
        split=split,
        image_size=config["model"]["image_size"],
        random_horizontal_flip=random_flip,
        random_intensity_shift=(
            float(data_config.get("random_intensity_shift", 0.0)) if random_flip else 0.0
        ),
        random_contrast=(
            float(data_config.get("random_contrast", 0.0)) if random_flip else 0.0
        ),
        random_noise_std=(
            float(data_config.get("random_noise_std", 0.0)) if random_flip else 0.0
        ),
        random_translate_px=(
            int(data_config.get("random_translate_px", 0)) if random_flip else 0
        ),
        class_conditioning=bool(model_config.get("class_cond", False)),
        class_map_json=data_config.get("class_map_json"),
    )
    workers = int(training_config.get("num_workers", 4))
    generator = torch.Generator().manual_seed(int(config.get("seed", 42)))
    sampler = None
    if shuffle and bool(data_config.get("patient_balanced_sampling", False)):
        sampler = WeightedRandomSampler(
            weights=dataset.sample_weights(
                column=str(data_config.get("balance_column", "patient_id")),
                power=float(data_config.get("balance_power", 1.0)),
            ),
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=shuffle,
        persistent_workers=workers > 0,
        generator=generator,
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    diffusion,
    loader: DataLoader,
    device: torch.device,
    precision: str,
    max_batches: int,
) -> float:
    model.eval()
    losses: list[float] = []
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        timesteps = torch.randint(0, diffusion.num_timesteps, (images.shape[0],), device=device)
        model_kwargs = {}
        if "y" in batch:
            model_kwargs["y"] = batch["y"].to(device, non_blocking=True)
        with _autocast_context(device, precision):
            loss = diffusion.training_losses(
                model, images, timesteps, model_kwargs=model_kwargs
            )["loss"].mean()
        losses.append(float(loss))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def _checkpoint_state(
    step: int,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "step": step,
        "model": model.state_dict(),
        "ema": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config,
    }


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: dict[str, Any],
) -> Path:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    destination = checkpoint_dir / f"step_{step:07d}.pt"
    temporary = destination.with_suffix(".tmp")
    torch.save(
        _checkpoint_state(step, model, ema_model, optimizer, scaler, config),
        temporary,
    )
    temporary.replace(destination)
    latest = checkpoint_dir / "latest.pt"
    latest.unlink(missing_ok=True)
    latest.symlink_to(destination.name)
    return destination


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> int:
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    ema_model.load_state_dict(state["ema"])
    optimizer.load_state_dict(state["optimizer"])
    if state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    return int(state["step"])


def train(config: dict[str, Any]) -> Path:
    """Train one global or local diffusion model and return the final checkpoint."""
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    requested_device = str(config.get("device", "cuda:0"))
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

    model, diffusion = build_model_and_diffusion(config)
    model.to(device)
    model.train()
    ema_model = copy.deepcopy(model).eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)

    training_config = config["training"]
    precision = str(training_config.get("precision", "bf16"))
    if precision != "fp32" and bool(config["model"].get("use_checkpoint", False)):
        raise ValueError(
            "The legacy DMGR gradient checkpoint implementation is incompatible "
            "with autocast; set model.use_checkpoint=false for BF16/FP16 training."
        )
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 precision was requested but is not supported")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    optimizer = AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config.get("weight_decay", 0.0)),
    )
    schedule_sampler = create_named_schedule_sampler(
        str(training_config.get("schedule_sampler", "uniform")), diffusion
    )
    train_loader = _make_loader(
        config,
        split=str(config["data"].get("train_split", "train")),
        shuffle=True,
        random_flip=bool(config["data"].get("random_horizontal_flip", True)),
    )
    val_loader = _make_loader(
        config,
        split=str(config["data"].get("val_split", "val")),
        shuffle=False,
        random_flip=False,
    )
    train_iterator = _infinite(train_loader)

    start_step = 0
    resume = config.get("resume")
    if resume:
        start_step = load_checkpoint(resume, model, ema_model, optimizer, scaler, device)

    max_steps = int(training_config["max_steps"])
    grad_accumulation = int(training_config.get("gradient_accumulation_steps", 1))
    log_interval = int(training_config.get("log_interval", 50))
    val_interval = int(training_config.get("val_interval", 1000))
    save_interval = int(training_config.get("save_interval", 5000))
    max_val_batches = int(training_config.get("max_val_batches", 16))
    ema_decay = float(training_config.get("ema_decay", 0.9999))
    grad_clip = float(training_config.get("gradient_clip", 1.0))
    metrics_path = output_dir / "metrics.jsonl"
    final_checkpoint: Path | None = None

    for step in range(start_step + 1, max_steps + 1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(grad_accumulation):
            batch = next(train_iterator)
            images = batch["image"].to(device, non_blocking=True)
            timesteps, weights = schedule_sampler.sample(images.shape[0], device)
            model_kwargs = {}
            if "y" in batch:
                model_kwargs["y"] = batch["y"].to(device, non_blocking=True)
            with _autocast_context(device, precision):
                loss_terms = diffusion.training_losses(
                    model, images, timesteps, model_kwargs=model_kwargs
                )
                per_sample_loss = loss_terms["loss"]
                loss = (per_sample_loss * weights).mean() / grad_accumulation
            if isinstance(schedule_sampler, LossAwareSampler):
                schedule_sampler.update_with_all_losses(
                    timesteps.detach().cpu().numpy().tolist(),
                    per_sample_loss.detach().float().cpu().numpy().tolist(),
                )
            scaler.scale(loss).backward()
            accumulated_loss += float(loss.detach())

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        _update_ema(ema_model, model, ema_decay)

        metrics: dict[str, Any] = {
            "step": step,
            "train_loss": accumulated_loss,
            "seconds": time.perf_counter() - started,
        }
        if device.type == "cuda":
            metrics["gpu_memory_gib"] = torch.cuda.max_memory_allocated(device) / 1024**3
        if val_interval > 0 and step % val_interval == 0:
            metrics["val_loss"] = evaluate(
                ema_model,
                diffusion,
                val_loader,
                device,
                precision,
                max_val_batches,
            )
        if step == 1 or step % log_interval == 0 or "val_loss" in metrics:
            print(json.dumps(metrics, ensure_ascii=False), flush=True)
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        if save_interval > 0 and step % save_interval == 0:
            final_checkpoint = save_checkpoint(
                output_dir, step, model, ema_model, optimizer, scaler, config
            )

    if final_checkpoint is None or start_step < max_steps:
        final_checkpoint = save_checkpoint(
            output_dir, max_steps, model, ema_model, optimizer, scaler, config
        )
    return final_checkpoint
