#!/usr/bin/env python
"""Build fixed multi-crop and Real-only ensemble hard-negative manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.froc import SmallPatchCNN
from dmgr_medical.evaluation.hard_negatives import (
    build_candidate_frame,
    ensemble_probabilities,
    select_fixed_multicrop,
    select_hard_negatives,
    select_top_hard_negative,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_model(path: Path, device: torch.device) -> SmallPatchCNN:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    group = checkpoint.get("metrics", {}).get("group")
    if group is not None and group != "real_only":
        raise ValueError(f"mining checkpoint is not real_only: {path} ({group})")
    model = SmallPatchCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _load_candidate_batch(frame: pd.DataFrame) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    for _, candidate in frame.iterrows():
        with Image.open(Path(str(candidate["image_path"]))) as image:
            image = image.convert("L")
            left = int(candidate["crop_left"])
            top = int(candidate["crop_top"])
            size = int(candidate["crop_size"])
            crop = image.crop((left, top, left + size, top + size))
            array = torch.from_numpy(np.asarray(crop, dtype=np.float32).copy())
        tensors.append(array.unsqueeze(0).div_(127.5).sub_(1.0))
    return torch.stack(tensors)


def build_manifests(
    *,
    global_manifest: Path,
    model_paths: list[Path],
    output_dir: Path,
    batch_size: int,
    device: torch.device,
) -> None:
    if len(model_paths) < 3:
        raise ValueError("hard-negative mining requires at least three Real-only models")
    candidates = build_candidate_frame(global_manifest)
    models = [_load_model(path, device) for path in model_paths]
    scores = []
    for start in range(0, len(candidates), batch_size):
        batch_frame = candidates.iloc[start : start + batch_size]
        batch = _load_candidate_batch(batch_frame).to(device)
        scores.extend(ensemble_probabilities(models, batch).tolist())
    scored = candidates.copy()
    scored["ensemble_probability"] = scores
    fixed = select_fixed_multicrop(scored)
    hard = select_hard_negatives(scored)
    top1 = select_top_hard_negative(scored)
    summary = scored.groupby("source_patch_id")["ensemble_probability"].agg(
        ["min", "mean", "max", "std"]
    ).reset_index()

    output_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_dir / "candidates_scored.csv", index=False)
    fixed.to_csv(output_dir / "fixed_multicrop_manifest.csv", index=False)
    hard.to_csv(output_dir / "hard_negative_manifest.csv", index=False)
    top1.to_csv(output_dir / "hard_negative_top1_manifest.csv", index=False)
    summary.to_csv(output_dir / "score_summary.csv", index=False)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "global_manifest": str(global_manifest),
                "models": [
                    {"path": str(path), "sha256": _sha256(path)} for path in model_paths
                ],
                "batch_size": batch_size,
                "device_resolved": str(device),
                "candidate_count": len(scored),
                "source_count": int(scored["source_patch_id"].nunique()),
                "top1_count": len(top1),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    build_manifests(
        global_manifest=args.global_manifest,
        model_paths=args.model,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device=device,
    )


if __name__ == "__main__":
    main()
