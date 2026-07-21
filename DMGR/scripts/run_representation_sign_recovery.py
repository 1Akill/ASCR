#!/usr/bin/env python
"""Run the locked train-only representation-sign recovery diagnostic."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.downstream.records import manifest_sha256, synthetic_positive_records
from dmgr_medical.ntis import load_real_train_records, score_fold, split_patient_folds
from dmgr_medical.patch_models import build_patch_model
from dmgr_medical.representation_sign_recovery import (
    classifier_parameters, clone_training_state, evaluate_gate, gradient_vector,
    intervention_image, last_conv_parameters, load_protocol, make_frozen_batch_specs,
    materialize_frozen_batches, objective_gradients, objective_values,
    response_estimate, run_intervention, train_base_probe, training_state_sha256, write_report,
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
    parser.add_argument("--base-steps", type=int)
    parser.add_argument("--intervention-updates", type=int)
    parser.add_argument("--candidate-limit", type=int)
    return parser.parse_args()


def _single_gradient(
    model: nn.Module, record, parameters: list[nn.Parameter], device: torch.device,
) -> torch.Tensor:
    from dmgr_medical.representation_sign_recovery import _dataset
    image = _dataset([record], train=False, seed=0)[0]["image"].unsqueeze(0).to(device)
    loss = nn.functional.binary_cross_entropy_with_logits(
        model(image), torch.ones(1, device=device)
    )
    return gradient_vector(loss, parameters).detach()


def _tracin_scores(
    checkpoint_states: dict[int, dict[str, torch.Tensor]], candidates, control_records,
    hold_pos, hold_neg, *, device: torch.device, tail_fraction: float, lr: float,
) -> dict[str, tuple[float, float]]:
    scores = {candidate.sample_id: [0.0, 0.0] for candidate in candidates}
    ordered = sorted(checkpoint_states.items())
    for checkpoint_index, (step, state) in enumerate(ordered):
        model = build_patch_model("small_cnn").to(device)
        model.load_state_dict(state)
        model.eval()
        parameters = last_conv_parameters(model)
        lesion_gradient, tail_gradient = objective_gradients(
            model, hold_pos, hold_neg, parameters, device, tail_fraction=tail_fraction
        )
        control_gradient = _single_gradient(
            model, control_records[checkpoint_index % len(control_records)], parameters, device
        )
        for candidate in candidates:
            candidate_gradient = _single_gradient(model, candidate, parameters, device)
            difference = candidate_gradient - control_gradient
            scores[candidate.sample_id][0] += lr * float(torch.dot(lesion_gradient, difference))
            scores[candidate.sample_id][1] += -lr * float(torch.dot(tail_gradient, difference))
        print(f"TracIn checkpoint={step}", flush=True)
    return {key: (value[0], value[1]) for key, value in scores.items()}


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args.protocol)
    candidate_cfg = protocol["candidate"]
    cross_cfg = protocol["cross_fitting"]
    base_cfg = protocol["base_probe"]
    intervention_cfg = protocol["intervention"]
    objective_cfg = protocol["objectives"]
    candidate_manifest = args.candidate_manifest or Path(candidate_cfg["manifest"])
    actual_sha = manifest_sha256(candidate_manifest)
    if actual_sha != str(candidate_cfg["manifest_sha256"]):
        raise ValueError("candidate manifest SHA256 does not match locked protocol")

    locked_ids = [str(value) for value in candidate_cfg["ids"]]
    if args.candidate_limit is not None:
        if args.candidate_limit < 1 or args.candidate_limit > len(locked_ids):
            raise ValueError("candidate-limit must be between 1 and the locked candidate count")
        locked_ids = locked_ids[:args.candidate_limit]
    candidate_frame = pd.read_csv(candidate_manifest)
    indexed = candidate_frame.assign(sample_id=candidate_frame["sample_id"].astype(str)).set_index("sample_id")
    missing = [sample_id for sample_id in locked_ids if sample_id not in indexed.index]
    if missing:
        raise ValueError(f"locked candidates missing from manifest: {missing}")
    selected_frame = indexed.loc[locked_ids].reset_index()
    temporary_manifest = args.output_dir / "locked_candidate_manifest.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_frame.to_csv(temporary_manifest, index=False)
    candidates = synthetic_positive_records(temporary_manifest, source="synthetic_ascr", limit=None)

    positives, negatives = load_real_train_records(
        args.global_manifest, args.local_manifest, image_size=80, crop_seed=9101
    )
    folds = split_patient_folds(
        positives, negatives, folds=int(cross_cfg["folds"]), seed=int(cross_cfg["assignment_seed"])
    )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    base_steps = args.base_steps or int(base_cfg["steps"])
    updates = args.intervention_updates or int(intervention_cfg["updates"])
    if updates < 5:
        raise ValueError("at least five intervention updates are required for locked estimators")
    checkpoint_steps = {int(value) for value in base_cfg["checkpoints"] if int(value) <= base_steps}
    if not checkpoint_steps or max(checkpoint_steps) != base_steps:
        raise ValueError("base-steps must end at a locked TracIn checkpoint")
    tail_fraction = float(objective_cfg["normal_tail_fraction"])
    lr, weight_decay = float(base_cfg["learning_rate"]), float(base_cfg["weight_decay"])
    all_rows = []
    base_hashes = []

    for fold, (train_pos, train_neg, hold_pos, hold_neg) in enumerate(folds):
        model, optimizer, checkpoint_states = train_base_probe(
            train_pos + train_neg, steps=base_steps, batch_size=int(base_cfg["batch_size"]),
            lr=lr, weight_decay=weight_decay,
            model_seed=int(base_cfg["model_seed"]) + fold,
            sampler_seed=int(base_cfg["sampler_seed"]) + fold,
            augmentation_seed=int(base_cfg["augmentation_seed"]) + fold,
            checkpoints=checkpoint_steps, num_workers=args.num_workers, device=device,
        )
        base_hash = training_state_sha256(model, optimizer)
        base_hashes.append(base_hash)
        specs = make_frozen_batch_specs(
            len(train_pos), len(train_neg), updates=updates,
            seed=int(intervention_cfg["sequence_seed"]) + fold,
            positives_per_batch=int(intervention_cfg["batch_positive"]),
            negatives_per_batch=int(intervention_cfg["batch_negative"]),
        )
        common, control_images = materialize_frozen_batches(
            train_pos, train_neg, specs, seed=int(intervention_cfg["augmentation_seed"]) + fold
        )
        control_records = [train_pos[spec.control_positive_index] for spec in specs]

        model.eval()
        last_parameters = last_conv_parameters(model)
        lesion_gradient, tail_gradient = objective_gradients(
            model, hold_pos, hold_neg, last_parameters, device, tail_fraction=tail_fraction
        )
        lesion_gradient, tail_gradient = lesion_gradient.cpu(), tail_gradient.cpu()

        ntis_rows = score_fold(
            copy.deepcopy(model), hold_pos, hold_neg, candidates, image_size=80,
            eval_batch_size=256, num_workers=args.num_workers, device=device,
            tail_fraction=tail_fraction,
        )
        ntis = {str(row["sample_id"]): row for row in ntis_rows}
        tracin = _tracin_scores(
            checkpoint_states, candidates, control_records, hold_pos, hold_neg,
            device=device, tail_fraction=tail_fraction, lr=lr,
        )

        control_model, control_optimizer = clone_training_state(
            model, optimizer, lr=lr, weight_decay=weight_decay
        )
        if training_state_sha256(control_model, control_optimizer) != base_hash:
            raise AssertionError("matched-control branch did not clone the base training state")
        control_model, _, control_snapshots = run_intervention(
            control_model, control_optimizer, common, control_images, device=device,
            capture_steps={1, 5, updates},
        )
        control_lesion, control_tail = objective_values(
            control_model, hold_pos, hold_neg, device, tail_fraction=tail_fraction
        )

        for candidate in candidates:
            candidate_model, candidate_optimizer = clone_training_state(
                model, optimizer, lr=lr, weight_decay=weight_decay
            )
            cloned_hash = training_state_sha256(candidate_model, candidate_optimizer)
            if cloned_hash != base_hash:
                raise AssertionError("candidate branch did not clone the base training state")
            inserted = [intervention_image(
                candidate, step=step, seed=int(intervention_cfg["augmentation_seed"]) + fold
            ) for step in range(updates)]
            candidate_model, _, candidate_snapshots = run_intervention(
                candidate_model, candidate_optimizer, common, inserted, device=device,
                capture_steps={1, 5, updates},
            )
            candidate_lesion, candidate_tail = objective_values(
                candidate_model, hold_pos, hold_neg, device, tail_fraction=tail_fraction
            )
            unroll_1 = response_estimate(
                lesion_gradient, tail_gradient, candidate_snapshots[1], control_snapshots[1]
            )
            unroll_5 = response_estimate(
                lesion_gradient, tail_gradient, candidate_snapshots[5], control_snapshots[5]
            )
            displacement = float(torch.linalg.vector_norm(
                candidate_snapshots[updates] - control_snapshots[updates]
            ))
            baseline = ntis[candidate.sample_id]
            row = {
                "fold": fold, "sample_id": candidate.sample_id,
                "actual_lesion_benefit": control_lesion - candidate_lesion,
                "actual_tail_change": candidate_tail - control_tail,
                "classifier_head_ntis_v1_lesion": float(baseline["lesion_influence"]),
                "classifier_head_ntis_v1_tail_change": -float(baseline["normal_tail_influence"]),
                "last_conv_unroll_1_lesion": unroll_1[0],
                "last_conv_unroll_1_tail_change": unroll_1[1],
                "last_conv_unroll_5_lesion": unroll_5[0],
                "last_conv_unroll_5_tail_change": unroll_5[1],
                "tracin_cp_last_conv_lesion": tracin[candidate.sample_id][0],
                "tracin_cp_last_conv_tail_change": tracin[candidate.sample_id][1],
                "last_conv_displacement_l2": displacement,
                "initial_state_match": cloned_hash == base_hash,
                "intervention_positive_count": specs[0].positive_count,
                "intervention_negative_count": specs[0].negative_count,
            }
            all_rows.append(row)
            print(
                f"fold={fold} candidate={candidate.sample_id} "
                f"actual_lesion={row['actual_lesion_benefit']:+.6g} "
                f"actual_tail={row['actual_tail_change']:+.6g}", flush=True,
            )
        pd.DataFrame(all_rows).to_csv(args.output_dir / "candidate_response_scores.partial.csv", index=False)

    rows = pd.DataFrame(all_rows)
    gate = evaluate_gate(rows, protocol)
    provenance = {
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": manifest_sha256(args.protocol),
        "global_manifest": str(args.global_manifest.resolve()),
        "global_manifest_sha256": manifest_sha256(args.global_manifest),
        "local_manifest": str(args.local_manifest.resolve()),
        "local_manifest_sha256": manifest_sha256(args.local_manifest),
        "candidate_manifest": str(candidate_manifest.resolve()),
        "candidate_manifest_sha256": actual_sha,
        "candidate_ids": locked_ids, "base_state_sha256": base_hashes,
        "base_steps": base_steps, "intervention_updates": updates,
        "device": str(device), "selection_and_outcomes_use_cbis_train_only": True,
        "cbis_validation_used": False, "frozen_cbis_test_used": False, "inbreast_used": False,
    }
    write_report(args.output_dir, rows, gate, provenance)
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
