#!/usr/bin/env python
"""Build an ASCR detector-tail controller from CBIS-train negatives only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.strc_response import load_detector, sha256_file
from dmgr_medical.tail_gradient_control import (
    TailGradientConflictController,
    build_tail_parameter_gradients,
    save_tail_gradient_controller,
)


def build_controller(
    *,
    detector_checkpoint: Path,
    real_batch_path: Path,
    output_path: Path,
    tail_fraction: float,
    ranking_margin: float,
    loss_divisor: float,
    expected_detector_seed: int,
    device: torch.device,
) -> dict[str, object]:
    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError("tail_fraction must be in (0, 1]")
    batch = torch.load(real_batch_path, map_location="cpu", weights_only=False)
    required = {"images", "labels", "sample_ids", "sources"}
    if not isinstance(batch, dict) or not required.issubset(batch):
        raise ValueError("Invalid locked real-batch artifact")
    images = batch["images"]
    labels = batch["labels"]
    sample_ids = [str(value) for value in batch["sample_ids"]]
    sources = [str(value) for value in batch["sources"]]
    if labels.shape != (len(images),) or len(sample_ids) != len(images):
        raise ValueError("Real-batch images, labels, and sample IDs do not match")
    if len(sources) != len(images) or any(
        source not in {"real_local_train", "real_global_train_normal_crop"}
        for source in sources
    ):
        raise ValueError("Controller construction accepts only locked CBIS-train data")

    detector, checkpoint = load_detector(detector_checkpoint, device)
    checkpoint_args = dict(checkpoint.get("args", {}))
    detector_seed = int(checkpoint_args.get("model_seed", -1))
    if detector_seed != int(expected_detector_seed):
        raise ValueError(
            f"Detector seed {detector_seed} does not match expected seed "
            f"{expected_detector_seed}"
        )
    batch_checkpoint_hash = batch.get("checkpoint_sha256")
    actual_checkpoint_hash = sha256_file(detector_checkpoint)
    if batch_checkpoint_hash not in {None, actual_checkpoint_hash}:
        raise ValueError("Real batch and detector checkpoint provenance do not match")

    negative_mask = labels < 0.5
    if any(
        source != "real_global_train_normal_crop"
        for source, is_negative in zip(sources, negative_mask.tolist(), strict=True)
        if is_negative
    ):
        raise ValueError("All controller negatives must be CBIS-train normal crops")
    negative_images = images[negative_mask].to(device)
    negative_ids = [
        sample_id
        for sample_id, is_negative in zip(
            sample_ids, negative_mask.tolist(), strict=True
        )
        if is_negative
    ]
    if len(negative_images) < 1:
        raise ValueError("Locked real batch contains no negative images")
    tail_gradients = build_tail_parameter_gradients(
        detector, negative_images, tail_fraction=tail_fraction
    )
    controller = TailGradientConflictController(
        detector,
        tail_gradients,
        ranking_margin=ranking_margin,
        loss_divisor=loss_divisor,
    )
    metadata: dict[str, object] = {
        "detector_checkpoint": str(detector_checkpoint.resolve()),
        "detector_checkpoint_sha256": actual_checkpoint_hash,
        "detector_seed": detector_seed,
        "real_batch_path": str(real_batch_path.resolve()),
        "real_batch_sha256": sha256_file(real_batch_path),
        "negative_sample_ids": negative_ids,
        "negative_count": len(negative_ids),
        "tail_fraction": float(tail_fraction),
        "source_split": "CBIS_train",
        "external_data_used": False,
    }
    architecture = str(checkpoint_args.get("model_arch", "small_cnn"))
    save_tail_gradient_controller(
        output_path,
        controller,
        architecture=architecture,
        metadata=metadata,
    )
    report = {
        "format": "ascr_tail_gradient_controller_build",
        "controller_checkpoint": str(output_path.resolve()),
        "controller_checkpoint_sha256": sha256_file(output_path),
        "architecture": architecture,
        "ranking_margin": float(ranking_margin),
        "loss_divisor": float(loss_divisor),
        "metadata": metadata,
    }
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector-checkpoint", type=Path, required=True)
    parser.add_argument("--real-batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tail-fraction", type=float, default=0.25)
    parser.add_argument("--ranking-margin", type=float, default=0.0)
    parser.add_argument("--loss-divisor", type=float, default=66.0)
    parser.add_argument("--expected-detector-seed", type=int, default=9204)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_controller(
        detector_checkpoint=args.detector_checkpoint,
        real_batch_path=args.real_batch,
        output_path=args.output,
        tail_fraction=args.tail_fraction,
        ranking_margin=args.ranking_margin,
        loss_divisor=args.loss_divisor,
        expected_detector_seed=args.expected_detector_seed,
        device=torch.device(args.device),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
