#!/usr/bin/env python
"""Score canonical ASCR samples with train-only cross-fitted NTIS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.downstream.records import manifest_sha256, synthetic_positive_records
from dmgr_medical.ntis import (
    aggregate_scores, load_protocol, load_real_train_records, score_fold,
    split_patient_folds, state_dict_sha256, train_probe, write_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--folds", type=int)
    parser.add_argument("--probe-steps", type=int)
    parser.add_argument("--candidate-limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args.protocol)
    candidate_cfg = protocol["candidate"]
    cross_cfg = protocol["cross_fitting"]
    probe_cfg = protocol["probe"]
    influence_cfg = protocol["influence"]
    selection_cfg = protocol["selection"]
    candidate_manifest = args.candidate_manifest or Path(candidate_cfg["manifest"])
    expected_candidate_sha = str(candidate_cfg["manifest_sha256"])
    actual_candidate_sha = manifest_sha256(candidate_manifest)
    if actual_candidate_sha != expected_candidate_sha:
        raise ValueError(
            f"candidate manifest SHA256 mismatch: expected {expected_candidate_sha}, "
            f"found {actual_candidate_sha}"
        )
    limit = args.candidate_limit or int(candidate_cfg["limit"])
    folds = args.folds or int(cross_cfg["folds"])
    steps = args.probe_steps or int(probe_cfg["steps"])
    device = torch.device(args.device)

    candidate_frame = pd.read_csv(candidate_manifest).head(limit).copy()
    candidates = synthetic_positive_records(candidate_manifest, source="synthetic_ascr", limit=limit)
    positives, negatives = load_real_train_records(
        args.global_manifest, args.local_manifest, image_size=80, crop_seed=9101
    )
    partitions = split_patient_folds(
        positives, negatives, folds=folds, seed=int(cross_cfg["assignment_seed"])
    )
    fold_scores, probe_hashes = [], []
    for fold, (train_pos, train_neg, hold_pos, hold_neg) in enumerate(partitions):
        model = train_probe(
            train_pos + train_neg, steps=steps, batch_size=int(probe_cfg["batch_size"]),
            lr=float(probe_cfg["learning_rate"]), weight_decay=float(probe_cfg["weight_decay"]),
            model_seed=int(probe_cfg["model_seed"]) + fold,
            sampler_seed=int(probe_cfg["sampler_seed"]) + fold,
            augmentation_seed=int(probe_cfg["augmentation_seed"]) + fold,
            image_size=80, num_workers=args.num_workers, device=device,
        )
        probe_hashes.append(state_dict_sha256(model))
        fold_scores.append(score_fold(
            model, hold_pos, hold_neg, candidates, image_size=80, eval_batch_size=256,
            num_workers=args.num_workers, device=device,
            tail_fraction=float(influence_cfg["normal_tail_fraction"]),
        ))
        print(f"scored fold={fold} train={len(train_pos)+len(train_neg)} "
              f"hold_pos={len(hold_pos)} hold_neg={len(hold_neg)}", flush=True)
    scored, controls, gate = aggregate_scores(
        candidate_frame, fold_scores,
        favorable_folds=min(int(selection_cfg["favorable_folds_required"]), folds),
        minimum_selected=int(selection_cfg["minimum_selected"]),
        minimum_jaccard=float(selection_cfg["minimum_mean_pairwise_fold_jaccard"]),
        seed=int(cross_cfg["assignment_seed"]),
    )
    write_outputs(
        args.output_dir, scored, controls, gate, protocol_path=args.protocol,
        candidate_manifest=candidate_manifest, probe_hashes=probe_hashes,
        config={"global_manifest": str(args.global_manifest), "local_manifest": str(args.local_manifest),
                "global_manifest_sha256": manifest_sha256(args.global_manifest),
                "local_manifest_sha256": manifest_sha256(args.local_manifest),
                "folds": folds, "probe_steps": steps, "candidate_limit": limit,
                "selection_uses_only_real_train_folds": True},
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
