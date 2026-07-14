#!/usr/bin/env python
"""Generate Paired-ASCR v1 ring-only counterfactual crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.paired_ascr import (
    construct_ring_counterfactual,
    crop_tensor,
    dilated_ring,
    load_binary_mask,
    load_gray_unit,
    sha256_file,
    validate_pair_invariants,
)
from dmgr_medical.patch_models import build_patch_model


def resolve_path(value: object, base: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (base / path).resolve()


def save_gray(path: Path, tensor: torch.Tensor) -> None:
    array = tensor.detach().squeeze().clamp(0.0, 1.0).mul(255).round().byte().cpu().numpy()
    Image.fromarray(array).save(path)


def load_probe(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    model = build_patch_model("small_cnn")
    model.load_state_dict(state)
    return model.to(device).eval()


def generate(args: argparse.Namespace) -> Path:
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    for name in ("base", "low", "lesion_masks", "ring_masks"):
        (output / name).mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.ascr_manifest)
    required = {"sample_id", "image_path", "mask_path", "top", "left", "patch_size"}
    if missing := required - set(frame.columns):
        raise ValueError(f"ASCR manifest missing columns: {sorted(missing)}")
    if args.limit is not None:
        frame = frame.head(args.limit)
    if frame.empty or frame["sample_id"].duplicated().any():
        raise ValueError("ASCR manifest must contain unique samples")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    probe = load_probe(args.probe_checkpoint, device)
    epsilon = float(args.epsilon_over_255) / 255.0
    source_hash = sha256_file(args.ascr_manifest)
    probe_hash = sha256_file(args.probe_checkpoint)
    rows: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        sample_id = str(row["sample_id"])
        source_image = resolve_path(row["image_path"], args.ascr_manifest.parent)
        source_mask = resolve_path(row["mask_path"], args.ascr_manifest.parent)
        top, left, size = int(row["top"]), int(row["left"]), int(row["patch_size"])
        if size != args.image_size:
            raise ValueError(f"{sample_id}: patch_size={size}, expected {args.image_size}")
        base = crop_tensor(load_gray_unit(source_image), top=top, left=left, size=size).unsqueeze(0).to(device)
        lesion = crop_tensor(load_binary_mask(source_mask), top=top, left=left, size=size).unsqueeze(0).to(device)
        ring = dilated_ring(lesion, args.ring_width)
        low, objective = construct_ring_counterfactual(
            base, lesion, ring, probe, epsilon=epsilon, steps=args.pgd_steps,
        )
        validate_pair_invariants(base, low, lesion, ring, epsilon=epsilon)
        paths = {
            "base_path": output / "base" / f"{sample_id}.png",
            "low_path": output / "low" / f"{sample_id}.png",
            "lesion_mask_path": output / "lesion_masks" / f"{sample_id}.png",
            "ring_mask_path": output / "ring_masks" / f"{sample_id}.png",
        }
        save_gray(paths["base_path"], base)
        save_gray(paths["low_path"], low)
        save_gray(paths["lesion_mask_path"], lesion)
        save_gray(paths["ring_mask_path"], ring)
        rows.append({
            "sample_id": sample_id,
            **{name: str(path.resolve()) for name, path in paths.items()},
            "source_image_path": str(source_image), "source_mask_path": str(source_mask),
            "top": top, "left": left, "patch_size": size,
            "epsilon": epsilon, "epsilon_over_255": int(args.epsilon_over_255),
            "pgd_steps": int(args.pgd_steps), "ring_width": int(args.ring_width),
            "objective_initial": objective[0], "objective_final": objective[-1],
            "probe_checkpoint_sha256": probe_hash, "source_manifest_sha256": source_hash,
            "base_sha256": sha256_file(paths["base_path"]),
            "low_sha256": sha256_file(paths["low_path"]),
            "lesion_mask_sha256": sha256_file(paths["lesion_mask_path"]),
            "ring_mask_sha256": sha256_file(paths["ring_mask_path"]),
        })
    manifest = output / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device_resolved": str(device), "source_manifest_sha256": source_hash,
        "probe_checkpoint_sha256": probe_hash, "pair_count": len(rows),
        "frozen_test_used": False,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ascr-manifest", type=Path, required=True)
    parser.add_argument("--probe-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epsilon-over-255", type=int, choices=(2, 4, 8), required=True)
    parser.add_argument("--ring-width", type=int, default=8)
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=80)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    manifest = generate(parse_args())
    print(f"Saved paired manifest: {manifest}")


if __name__ == "__main__":
    main()
