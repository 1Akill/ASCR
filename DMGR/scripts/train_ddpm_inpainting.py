#!/usr/bin/env python
"""Train a mask-conditioned pixel DDPM on CBIS local/train patches."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.ddpm_inpainting import ConditionalInpaintingUNet, cosine_beta_schedule
from scripts.train_spade_lesion_generator import SpadeTrainingDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--diffusion-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=9501)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-every", type=int, default=250)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if str(device) == "auto": device = torch.device("cpu")
    dataset = SpadeTrainingDataset(args.local_manifest)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=2,
                        pin_memory=device.type == "cuda")
    model = ConditionalInpaintingUNet(args.base_channels).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    betas = cosine_beta_schedule(args.diffusion_steps).to(device)
    cumulative = torch.cumprod(1 - betas, dim=0)
    iterator = iter(loader); history = []
    for step in range(1, args.steps + 1):
        try: batch = next(iterator)
        except StopIteration: iterator = iter(loader); batch = next(iterator)
        target, background, mask = (batch[k].to(device) for k in ("target", "background", "mask"))
        timestep = torch.randint(args.diffusion_steps, (target.shape[0],), device=device)
        noise = torch.randn_like(target)
        alpha = cumulative[timestep][:, None, None, None]
        noisy = torch.sqrt(alpha) * target + torch.sqrt(1 - alpha) * noise
        predicted = model(noisy, background, mask, timestep)
        squared = (predicted - noise).square()
        loss = (squared * (1 + 4 * mask)).mean()
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        with torch.no_grad():
            for ema_parameter, parameter in zip(ema.parameters(), model.parameters()):
                ema_parameter.lerp_(parameter, 1 - args.ema_decay)
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "loss": float(loss.detach())}; history.append(row); print(json.dumps(row))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"ema_state_dict": ema.state_dict(), "model_state_dict": model.state_dict(), "args": vars(args)}, args.output_dir / "ddpm.pt")
    pd.DataFrame(history).to_csv(args.output_dir / "history.csv", index=False)
    with (args.output_dir / "config.json").open("w") as handle:
        json.dump({**vars(args), "device_resolved": str(device), "train_count": len(dataset)}, handle, indent=2, default=str)


if __name__ == "__main__":
    main()
