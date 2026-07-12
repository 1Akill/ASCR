#!/usr/bin/env python
"""Score fixed-grid ASCR intervention pairs and write a stratified subset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.counterfactual_froc import (
    candidate_regions,
    counterfactual_utility,
    load_intervention_pairs,
    select_by_stratum,
)
from dmgr_medical.evaluation.froc import SmallPatchCNN, _read_gray, _score_candidate_grid


def _checkpoint_specs(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--checkpoint must use FOLD=PATH")
        fold, path = value.split("=", 1)
        if not fold or not path:
            raise ValueError("--checkpoint must use non-empty FOLD=PATH")
        if fold in result:
            raise ValueError(f"Duplicate checkpoint fold: {fold}")
        result[fold] = Path(path)
    return result


def _load_model(path: Path, device: torch.device) -> SmallPatchCNN:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = SmallPatchCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fold-column")
    parser.add_argument("--checkpoint", action="append", default=[], help="FOLD=PATH")
    parser.add_argument(
        "--ensemble-checkpoint",
        action="append",
        default=[],
        help="Checkpoint for exploratory seed-ensemble scoring; not patient-fold valid.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--lesion-quantile", type=float, default=0.75)
    parser.add_argument("--background-quantile", type=float, default=0.90)
    parser.add_argument("--select-fraction", type=float, default=0.5)
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.crop_size <= 0 or args.stride <= 0 or args.batch_size <= 0:
        raise ValueError("crop-size, stride, and batch-size must be positive")
    if not 0 <= args.lesion_quantile <= 1 or not 0 <= args.background_quantile <= 1:
        raise ValueError("lesion-quantile and background-quantile must be in [0, 1]")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    strict_mode = bool(args.checkpoint)
    exploratory_mode = bool(args.ensemble_checkpoint)
    if strict_mode == exploratory_mode:
        raise ValueError("Use exactly one of --checkpoint or --ensemble-checkpoint")
    if strict_mode:
        if not args.fold_column:
            raise ValueError("--fold-column is required with --checkpoint")
        pairs = load_intervention_pairs(args.manifest, fold_column=args.fold_column)
        checkpoints = _checkpoint_specs(args.checkpoint)
        manifest_folds = set(pairs["fold"])
        missing = manifest_folds - set(checkpoints)
        if missing:
            raise ValueError(f"No checkpoint supplied for manifest folds: {sorted(missing)}")
        models = {fold: _load_model(path, device) for fold, path in checkpoints.items() if fold in manifest_folds}
        scoring_protocol = "patient_fold"
    else:
        if args.fold_column:
            raise ValueError("--fold-column is only valid with --checkpoint")
        pairs = load_intervention_pairs(args.manifest, fold_column="patient_id")
        models = [_load_model(Path(path), device) for path in args.ensemble_checkpoint]
        scoring_protocol = "seed_ensemble_exploratory"

    rows: list[dict[str, object]] = []
    for _, pair in pairs.iterrows():
        plus = _read_gray(Path(pair["image_path"]))
        minus = _read_gray(Path(pair["background_path"]))
        mask = _read_gray(Path(pair["mask_path"])) > 0
        support_mask = _read_gray(Path(pair["support_mask_path"])) > 0
        if plus.shape != minus.shape or plus.shape != mask.shape or plus.shape != support_mask.shape:
            raise ValueError(f"Pair image and mask dimensions differ for sample_id={pair['sample_id']}")
        active_models = [models[str(pair["fold"])]] if strict_mode else models
        plus_logits_by_model: list[np.ndarray] = []
        minus_logits_by_model: list[np.ndarray] = []
        boxes = None
        for model in active_models:
            plus_boxes, plus_logits = _score_candidate_grid(
                model, plus, crop_size=args.crop_size, stride=args.stride, batch_size=args.batch_size, device=device
            )
            minus_boxes, minus_logits = _score_candidate_grid(
                model, minus, crop_size=args.crop_size, stride=args.stride, batch_size=args.batch_size, device=device
            )
            if not np.array_equal(plus_boxes, minus_boxes):
                raise ValueError(f"Fixed candidate grid mismatch for sample_id={pair['sample_id']}")
            if boxes is not None and not np.array_equal(boxes, plus_boxes):
                raise ValueError(f"Candidate grid changes across models for sample_id={pair['sample_id']}")
            boxes = plus_boxes
            plus_logits_by_model.append(plus_logits)
            minus_logits_by_model.append(minus_logits)
        assert boxes is not None
        lesion_flags, ring_flags, far_background_flags = candidate_regions(
            boxes,
            mask,
            support_mask,
        )
        metrics = counterfactual_utility(
            plus_logits=np.stack(plus_logits_by_model),
            minus_logits=np.stack(minus_logits_by_model),
            lesion_flags=lesion_flags,
            ring_flags=ring_flags,
            far_background_flags=far_background_flags,
            eta=args.eta,
            lesion_quantile=args.lesion_quantile,
            background_quantile=args.background_quantile,
        )
        rows.append(
            {
                **pair.to_dict(),
                **metrics,
                "lesion_candidate_count": int(lesion_flags.sum()),
                "ring_candidate_count": int(ring_flags.sum()),
                "far_background_candidate_count": int(far_background_flags.sum()),
                "eta": args.eta,
                "lesion_quantile": args.lesion_quantile,
                "background_quantile": args.background_quantile,
                "scoring_protocol": scoring_protocol,
            }
        )

    scored = select_by_stratum(pd.DataFrame(rows), select_fraction=args.select_fraction)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output_dir / "cf_froc_utility.csv", index=False)
    scored.loc[scored["selected"]].to_csv(
        args.output_dir / "ascr_v3d_cf_selected_manifest.csv", index=False
    )


if __name__ == "__main__":
    main()
