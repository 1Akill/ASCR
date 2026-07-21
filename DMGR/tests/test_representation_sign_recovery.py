from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dmgr_medical.downstream.records import Record
from dmgr_medical.patch_models import build_patch_model
from dmgr_medical.representation_sign_recovery import (
    ESTIMATORS, clone_training_state, evaluate_gate, gradient_vector,
    last_conv_parameters, load_protocol, make_frozen_batch_specs, objective_gradients,
    objective_tensors, parameter_vector, run_intervention, training_state_sha256,
)


PROTOCOL = Path(__file__).parents[1] / "confs" / "representation_sign_recovery_v1.yml"


def test_locked_protocol_is_train_only_and_balanced():
    protocol = load_protocol(PROTOCOL)
    assert protocol["scope"]["outcome_data"] == "train_only"
    assert not protocol["scope"]["cbis_validation_used"]
    assert not protocol["scope"]["frozen_cbis_test_used"]
    assert not protocol["scope"]["inbreast_used"]
    assert len(protocol["candidate"]["ids"]) == 12
    assert protocol["intervention"]["batch_positive"] == 32
    assert protocol["intervention"]["batch_negative"] == 32


def test_frozen_sequences_are_deterministic_and_keep_class_ratio():
    first = make_frozen_batch_specs(50, 70, updates=20, seed=17)
    second = make_frozen_batch_specs(50, 70, updates=20, seed=17)
    assert first == second
    assert all(spec.positive_count == 32 and spec.negative_count == 32 for spec in first)
    assert all(spec.control_positive_index not in spec.positive_indices for spec in first)


def test_candidate_and_control_clone_identical_optimizer_then_displace_last_conv():
    torch.manual_seed(3)
    base = build_patch_model("small_cnn")
    optimizer = torch.optim.AdamW(base.parameters(), lr=3e-4, weight_decay=1e-4)
    image = torch.randn(64, 1, 80, 80)
    label = torch.cat([torch.ones(32), torch.zeros(32)])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(base(image), label)
    loss.backward()
    optimizer.step()
    expected = training_state_sha256(base, optimizer)
    control_model, control_optimizer = clone_training_state(
        base, optimizer, lr=3e-4, weight_decay=1e-4
    )
    candidate_model, candidate_optimizer = clone_training_state(
        base, optimizer, lr=3e-4, weight_decay=1e-4
    )
    assert training_state_sha256(control_model, control_optimizer) == expected
    assert training_state_sha256(candidate_model, candidate_optimizer) == expected
    common = [(torch.randn(31, 1, 80, 80), torch.randn(32, 1, 80, 80))]
    control_insert = [torch.zeros(1, 80, 80)]
    candidate_insert = [torch.ones(1, 80, 80)]
    _, _, control = run_intervention(
        control_model, control_optimizer, common, control_insert,
        device=torch.device("cpu"), capture_steps={1},
    )
    _, _, candidate = run_intervention(
        candidate_model, candidate_optimizer, common, candidate_insert,
        device=torch.device("cpu"), capture_steps={1},
    )
    assert torch.linalg.vector_norm(candidate[1] - control[1]) > 0
    assert parameter_vector(last_conv_parameters(candidate_model)).numel() == candidate[1].numel()


def test_gate_uses_two_coordinate_rank_recovery_and_permutation_control():
    protocol = load_protocol(PROTOCOL)
    values = np.arange(12, dtype=float)
    rows = []
    for fold in range(2):
        for index, value in enumerate(values):
            row = {
                "fold": fold, "sample_id": f"s{index:02d}",
                "actual_lesion_benefit": value - 1.0,
                "actual_tail_change": 1.0 - value,
                "last_conv_displacement_l2": 0.1,
            }
            for estimator in ESTIMATORS:
                if estimator == "classifier_head_ntis_v1":
                    row[f"{estimator}_lesion"] = -value
                    row[f"{estimator}_tail_change"] = value
                else:
                    row[f"{estimator}_lesion"] = value
                    row[f"{estimator}_tail_change"] = -value
            rows.append(row)
    gate = evaluate_gate(pd.DataFrame(rows), protocol)
    assert gate["diagnostic_gate_passed"]
    assert gate["stable_pareto_safe_count"] == 10
    assert gate["best_mean_gain_over_classifier_head"] >= 1.9
    assert abs(gate["permuted_mean_correlation"]) <= 0.10


def test_streaming_objective_gradients_match_fold_sized_graph(tmp_path):
    records = []
    for index in range(12):
        rng = np.random.default_rng(index)
        path = tmp_path / f"{index}.png"
        Image.fromarray(rng.integers(0, 256, (80, 80), dtype=np.uint8)).save(path)
        records.append(Record(
            image_path=str(path), label=1 if index < 5 else 0, source="test",
            crop_top=0, crop_left=0, crop_size=80, sample_id=str(index),
        ))
    model = build_patch_model("small_cnn")
    parameters = last_conv_parameters(model)
    lesion, tail = objective_tensors(
        model, records[:5], records[5:], torch.device("cpu"), tail_fraction=0.4
    )
    expected_lesion = gradient_vector(lesion, parameters).detach()
    expected_tail = gradient_vector(tail, parameters).detach()
    actual_lesion, actual_tail = objective_gradients(
        model, records[:5], records[5:], parameters, torch.device("cpu"), tail_fraction=0.4
    )
    assert torch.allclose(actual_lesion, expected_lesion, atol=1e-6, rtol=1e-5)
    assert torch.allclose(actual_tail, expected_tail, atol=1e-6, rtol=1e-5)


def test_runner_exposes_no_validation_test_or_inbreast_arguments():
    source = (Path(__file__).parents[1] / "scripts" / "run_representation_sign_recovery.py").read_text()
    assert "--cbis-val" not in source
    assert "--test-manifest" not in source
    assert "--inbreast" not in source
