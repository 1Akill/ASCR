import pandas as pd
import torch

from dmgr_medical.downstream.records import Record
from dmgr_medical.ntis import (
    PatientRecord, aggregate_scores, cosine_influence, pairwise_jaccards,
    split_patient_folds, upper_cvar,
)


def _patient(sample: str, patient: str, label: int) -> PatientRecord:
    return PatientRecord(Record(
        image_path=f"/{sample}.png", label=label, source="test", crop_top=0,
        crop_left=0, crop_size=80, sample_id=sample,
    ), patient)


def test_upper_cvar_uses_high_loss_tail():
    losses = torch.tensor([1.0, 4.0, 2.0, 3.0])
    assert float(upper_cvar(losses, 0.5)) == 3.5


def test_positive_gradient_alignment_is_favorable():
    target = torch.tensor([1.0, -2.0])
    assert cosine_influence(target, target) > 0.99
    assert cosine_influence(target, -target) < -0.99


def test_patient_cross_folds_are_disjoint_and_deterministic():
    positives = [_patient(f"p{i}", f"patient_{i}", 1) for i in range(20)]
    negatives = [_patient(f"n{i}", f"patient_{i}", 0) for i in range(20)]
    first = split_patient_folds(positives, negatives, folds=2, seed=19)
    second = split_patient_folds(positives, negatives, folds=2, seed=19)
    assert [[r.sample_id for part in fold for r in part] for fold in first] == [
        [r.sample_id for part in fold for r in part] for fold in second
    ]
    for train_pos, train_neg, hold_pos, hold_neg in first:
        train_patients = {r.sample_id[1:] for r in train_pos + train_neg}
        hold_patients = {r.sample_id[1:] for r in hold_pos + hold_neg}
        assert train_patients.isdisjoint(hold_patients)


def test_controls_are_count_matched_and_deterministic():
    candidates = pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(6)],
        "image_path": [f"/{i}.png" for i in range(6)],
        "top": 0, "left": 0, "patch_size": 80,
    })
    folds = []
    for fold in range(2):
        folds.append([
            {"sample_id": f"s{i}", "lesion_influence": 1.0 if i < 3 else -1.0,
             "normal_tail_influence": 1.0 if i < 3 else -1.0,
             "clean_bce_influence": float(i)}
            for i in range(6)
        ])
    one = aggregate_scores(candidates, folds, favorable_folds=2, minimum_selected=2,
                           minimum_jaccard=0.5, seed=7)
    two = aggregate_scores(candidates, folds, favorable_folds=2, minimum_selected=2,
                           minimum_jaccard=0.5, seed=7)
    assert len(one[1]["ntis_pareto_safe"]) == 3
    assert len(one[1]["random_count_matched"]) == 3
    assert len(one[1]["clean_bce_count_matched"]) == 3
    assert one[1]["random_count_matched"]["sample_id"].tolist() == two[1]["random_count_matched"]["sample_id"].tolist()
    assert one[1]["shuffled_normal_tail"]["sample_id"].tolist() == two[1]["shuffled_normal_tail"]["sample_id"].tolist()
    assert one[2]["selection_gate_passed"]


def test_empty_fold_safe_sets_do_not_claim_stability():
    assert pairwise_jaccards([set(), set()]) == [0.0]
