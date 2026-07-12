#!/usr/bin/env python
"""Train the SPADE lesion-inpainting baseline on CBIS local/train only."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.composition import lesion_mask
from dmgr_medical.spade_baseline import (
    ConditionalPatchDiscriminator,
    SpadeLesionGenerator,
    composite_inside_mask,
)


class SpadeTrainingDataset(Dataset):
    def __init__(self, manifest: Path, *, support_dilate: int = 5) -> None:
        frame = pd.read_csv(manifest)
        self.frame = frame[frame.kind.eq("local") & frame.split.eq("train")].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError("no local/train records")
        self.support_dilate = int(support_dilate)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image = np.asarray(Image.open(self.frame.iloc[index].image_path).convert("L"), dtype=np.uint8)
        lesion = lesion_mask(image).astype(np.uint8)
        kernel = np.ones((self.support_dilate, self.support_dilate), np.uint8)
        support = cv2.dilate(lesion, kernel, iterations=1)
        background = cv2.inpaint(image, support * 255, 3, cv2.INPAINT_TELEA)
        to_tensor = lambda value: torch.from_numpy(value.astype(np.float32)).unsqueeze(0)
        return {
            "target": to_tensor(image).div(127.5).sub(1.0),
            "background": to_tensor(background).div(127.5).sub(1.0),
            "mask": to_tensor(support),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda-l1", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=9401)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if str(device) == "auto": device = torch.device("cpu")
    dataset = SpadeTrainingDataset(args.local_manifest)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=2,
                        drop_last=True, pin_memory=device.type == "cuda")
    generator = SpadeLesionGenerator(args.base_channels).to(device)
    discriminator = ConditionalPatchDiscriminator(args.base_channels).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.0, 0.9))
    iterator = iter(loader); history = []
    for step in range(1, args.steps + 1):
        try: batch = next(iterator)
        except StopIteration: iterator = iter(loader); batch = next(iterator)
        background, mask, target = (batch[k].to(device) for k in ("background", "mask", "target"))
        generated = generator(background, mask)
        fake = composite_inside_mask(background, generated, mask)
        opt_d.zero_grad(set_to_none=True)
        d_loss = F.relu(1 - discriminator(target, mask)).mean() + F.relu(1 + discriminator(fake.detach(), mask)).mean()
        d_loss.backward(); opt_d.step()
        opt_g.zero_grad(set_to_none=True)
        adversarial = -discriminator(fake, mask).mean()
        absolute_error = torch.abs(fake - target)
        masked_error = (absolute_error * mask).sum() / mask.sum().clamp_min(1.0)
        reconstruction = absolute_error.mean() + 5.0 * masked_error
        g_loss = adversarial + args.lambda_l1 * reconstruction
        g_loss.backward(); opt_g.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "g_loss": float(g_loss.detach()), "d_loss": float(d_loss.detach()),
                   "adversarial": float(adversarial.detach()), "reconstruction": float(reconstruction.detach())}
            history.append(row); print(json.dumps(row))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"generator_state_dict": generator.state_dict(), "args": vars(args)}, args.output_dir / "generator.pt")
    pd.DataFrame(history).to_csv(args.output_dir / "history.csv", index=False)
    with (args.output_dir / "config.json").open("w") as handle:
        json.dump({**vars(args), "device_resolved": str(device), "train_count": len(dataset)}, handle, indent=2, default=str)


if __name__ == "__main__":
    main()
