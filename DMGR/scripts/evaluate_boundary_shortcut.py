#!/usr/bin/env python
"""Score core-removal and ring perturbation responses of frozen patch detectors."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.data.inbreast import extract_centered_patch
from dmgr_medical.evaluation.boundary_shortcut import (
    boundary_shortcut_metrics,
    core_removed,
    ring_perturbed,
)
from dmgr_medical.evaluation.froc import SmallPatchCNN


def _named_path(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError("manifest specifications must use NAME=PATH")
    name, path = spec.split("=", 1)
    if not name or not path:
        raise ValueError("manifest specifications must use non-empty NAME=PATH")
    return name, Path(path)


def _seed(path: Path) -> int:
    match = re.search(r"seed(\d+)", path.name)
    return int(match.group(1)) if match else -1


def _read(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _load_model(path: Path, device: torch.device) -> SmallPatchCNN:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = SmallPatchCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _probability(model: SmallPatchCNN, image: np.ndarray, device: torch.device) -> float:
    tensor = torch.from_numpy(image.astype(np.float32)).unsqueeze(0).unsqueeze(0).div_(127.5).sub_(1.0).to(device)
    return float(torch.sigmoid(model(tensor))[0].cpu())


def _lesion_crop(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        raise ValueError("boundary shortcut manifest contains an empty lesion mask")
    image_patch, mask_patch, _, _ = extract_centered_patch(
        image,
        mask,
        center_y=float(ys.mean()),
        center_x=float(xs.mean()),
        size=size,
    )
    return image_patch, mask_patch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--group", action="append", required=True)
    parser.add_argument("--source-manifest", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--core-radius", type=int, default=3)
    parser.add_argument("--ring-width", type=int, default=4)
    parser.add_argument("--blur-sigma", type=float, default=2.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    sources = [_named_path(spec) for spec in args.source_manifest]
    rows: list[dict[str, object]] = []
    for run_dir in args.run_dir:
        seed = _seed(run_dir)
        for group in args.group:
            model_path = run_dir / group / "model.pt"
            if not model_path.is_file():
                continue
            model = _load_model(model_path, device)
            for source_name, manifest_path in sources:
                frame = pd.read_csv(manifest_path)
                missing = {"sample_id", "image_path", "mask_path"} - set(frame.columns)
                if missing:
                    raise ValueError(f"Boundary manifest missing columns: {sorted(missing)}")
                for _, sample in frame.iterrows():
                    image = _read(Path(str(sample["image_path"])))
                    mask = _read(Path(str(sample["mask_path"])))
                    image, mask = _lesion_crop(image, mask, args.crop_size)
                    removed = core_removed(image, mask, radius=args.core_radius)
                    perturbed, _ = ring_perturbed(
                        image,
                        mask,
                        ring_width=args.ring_width,
                        blur_sigma=args.blur_sigma,
                    )
                    original_probability = _probability(model, image, device)
                    removed_probability = _probability(model, removed, device)
                    perturbed_probability = _probability(model, perturbed, device)
                    rows.append(
                        {
                            "seed": seed,
                            "group": group,
                            "source": source_name,
                            "sample_id": sample["sample_id"],
                            "patient_id": sample.get("patient_id", ""),
                            "original_probability": original_probability,
                            "core_removed_probability": removed_probability,
                            "ring_perturbed_probability": perturbed_probability,
                            **boundary_shortcut_metrics(
                                original_probability=original_probability,
                                core_removed_probability=removed_probability,
                                ring_perturbed_probability=perturbed_probability,
                            ),
                        }
                    )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No boundary shortcut scores were produced")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "boundary_shortcut_per_sample.csv", index=False)
    per_seed = (
        frame.groupby(["seed", "group", "source"], as_index=False)[
            ["original_probability", "core_removed_probability", "ring_perturbed_probability", "core_residual", "ring_drop"]
        ]
        .mean()
    )
    per_seed.to_csv(args.output_dir / "boundary_shortcut_per_seed.csv", index=False)
    summary = per_seed.groupby(["group", "source"])[["core_residual", "ring_drop"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(part for part in column if part) if isinstance(column, tuple) else column for column in summary.columns]
    summary.to_csv(args.output_dir / "boundary_shortcut_summary.csv", index=False)
    (args.output_dir / "config.json").write_text(json.dumps({**vars(args), "device_resolved": str(device)}, indent=2, default=str, sort_keys=True) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

