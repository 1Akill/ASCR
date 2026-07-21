import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from dmgr_medical.evaluation.full_mammogram import (
    Mammogram, audit_cbis_manifest, build_validation_lock, candidate_lesion_hits,
    evaluate_locked, load_cbis_mammograms, load_protocol, metrics_at_threshold,
    score_boxes, select_candidates, sha256, threshold_for_fp, tissue_boxes, verify_lock,
)


PROTOCOL = Path(__file__).parents[1] / "confs" / "full_mammogram_evaluation_v1.yml"


def test_protocol_locks_full_mammogram_units_and_no_training():
    protocol = load_protocol(PROTOCOL)
    assert protocol["scope"]["evaluation_unit"] == "full_mammogram"
    assert not protocol["scope"]["train_new_models"]
    assert protocol["evaluation"]["fp_targets"] == [0.25, 0.5, 1.0, 2.0, 4.0]
    assert protocol["evaluation"]["threshold_source"].startswith("per_group_seed_cbis_validation")
    assert protocol["inference"]["score_domain"] == "logit"


def test_scoring_keeps_logits_instead_of_saturating_sigmoid():
    class HighLogit(torch.nn.Module):
        def forward(self, image):
            return torch.full((len(image),), 20.0, device=image.device)

    image = np.full((80, 80), 100, dtype=np.uint8)
    boxes = np.asarray([[0, 0, 80, 80]], dtype=np.float32)
    scores = score_boxes(
        HighLogit(), image, boxes, batch_size=1, device=torch.device("cpu")
    )
    assert scores.tolist() == [20.0]


def test_tissue_windows_remove_air_and_cover_last_border():
    image = np.zeros((170, 170), dtype=np.uint8)
    image[80:, 80:] = 100
    boxes = tissue_boxes(
        image, crop_size=80, stride=32, tissue_threshold=5, minimum_tissue_fraction=0.25
    )
    assert not np.any(np.all(boxes == np.asarray([0, 0, 80, 80]), axis=1))
    assert np.any(np.all(boxes == np.asarray([90, 90, 170, 170]), axis=1))


def test_candidate_hits_are_lesion_level_and_false_positives_are_complement():
    first = np.zeros((160, 160), dtype=bool)
    second = np.zeros((160, 160), dtype=bool)
    first[20:25, 20:25] = True
    second[100:105, 100:105] = True
    boxes = np.asarray([[0, 0, 80, 80], [80, 80, 160, 160], [40, 40, 120, 120]], dtype=float)
    hits = candidate_lesion_hits(boxes, [first, second])
    assert hits.tolist() == [[True, False], [False, True], [False, True]]
    assert (~hits.any(axis=1)).tolist() == [False, False, False]


def test_candidate_selection_accepts_float64_scores_with_float32_boxes():
    image = np.full((160, 160), 100, dtype=np.uint8)
    boxes = np.asarray([[0, 0, 80, 80], [32, 0, 112, 80], [80, 80, 160, 160]], dtype=np.float32)
    scores = np.asarray([0.9, 0.8, 0.7], dtype=np.float64)
    selected_boxes, selected_scores, saturated = select_candidates(
        image, boxes, scores, pre_nms_topk=3, retained_candidates=3,
        nms_iou=0.3, component_filter="off",
    )
    assert len(selected_boxes) == 2
    assert selected_scores.dtype == np.float64
    assert not saturated


def test_full_mammogram_threshold_and_metrics_count_lesions_not_images():
    mask_a = np.zeros((80, 80), dtype=bool)
    mask_b = np.zeros((80, 80), dtype=bool)
    mammograms = [
        Mammogram("i1", "p1", Path("/i1"), np.zeros((80, 80), np.uint8),
                   [mask_a, mask_b], ["l1", "l2"], {"dataset": "x", "split": "test"}),
        Mammogram("i2", "p2", Path("/i2"), np.zeros((80, 80), np.uint8),
                   [mask_a], ["l3"], {"dataset": "x", "split": "test"}),
    ]
    candidates = pd.DataFrame([
        {"image_id": "i1", "score": 0.9, "is_false_positive": False, "lesion_ids": "l1|l2"},
        {"image_id": "i1", "score": 0.8, "is_false_positive": True, "lesion_ids": ""},
        {"image_id": "i2", "score": 0.7, "is_false_positive": False, "lesion_ids": "l3"},
        {"image_id": "i2", "score": 0.6, "is_false_positive": True, "lesion_ids": ""},
    ])
    threshold = threshold_for_fp(candidates, ["i1", "i2"], 0.5)
    assert threshold == pytest.approx(0.8)
    metrics = metrics_at_threshold(candidates, mammograms, threshold)
    assert metrics["sensitivity"] == pytest.approx(2 / 3)
    assert metrics["fp_per_full_mammogram"] == pytest.approx(0.5)


def test_cbis_loader_groups_annotations_and_resizes_mask(tmp_path):
    image_path = tmp_path / "image.png"
    mask_one = tmp_path / "m1.png"
    mask_two = tmp_path / "m2.png"
    Image.fromarray(np.full((160, 120), 100, np.uint8)).save(image_path)
    first = np.zeros((160, 120), np.uint8)
    first[20:25, 30:35] = 255
    second = np.zeros((80, 60), np.uint8)
    second[50:55, 40:45] = 255
    Image.fromarray(first).save(mask_one)
    Image.fromarray(second).save(mask_two)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([
        {"split": "val", "patient_id": "p1", "case_id": "c1", "abnormality_id": 1,
         "full_image_path": image_path, "roi_mask_path": mask_one, "is_complete": True},
        {"split": "val", "patient_id": "p1", "case_id": "c2", "abnormality_id": 2,
         "full_image_path": image_path, "roi_mask_path": mask_two, "is_complete": True},
    ]).to_csv(manifest, index=False)
    loaded = load_cbis_mammograms(manifest, split="val", mask_threshold=127)
    assert len(loaded) == 1
    assert len(loaded[0].lesion_masks) == 2
    assert all(mask.shape == (160, 120) and mask.any() for mask in loaded[0].lesion_masks)


def test_validation_lock_detects_protocol_or_checkpoint_change(tmp_path):
    protocol_path = tmp_path / "protocol.yml"
    protocol_path.write_bytes(PROTOCOL.read_bytes())
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    candidates_path = tmp_path / "candidates.csv"
    candidates = pd.DataFrame([
        {"group": "ascr", "seed": 1, "image_id": "i", "score": 0.8,
         "is_false_positive": True, "lesion_ids": ""},
    ])
    candidates.to_csv(candidates_path, index=False)
    mammogram = Mammogram("i", "p", Path("/i"), np.zeros((80, 80), np.uint8),
                           [np.zeros((80, 80), bool)], ["l"], {"dataset": "x", "split": "val"})
    protocol = load_protocol(protocol_path)
    protocol["models"] = {"seeds": [1], "groups": {"ascr": str(checkpoint)}}
    lock = build_validation_lock(
        candidates, [mammogram], protocol, protocol_path=protocol_path,
        checkpoint_map={("ascr", 1): checkpoint}, candidates_path=candidates_path,
    )
    verify_lock(lock, protocol_path, {("ascr", 1): checkpoint})
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint set changed"):
        verify_lock(lock, protocol_path, {("ascr", 1): checkpoint})


def test_manifest_audit_rejects_patient_overlap(tmp_path):
    manifest = tmp_path / "manifest.csv"
    rows = []
    for split, patient in (("train", "p0"), ("val", "shared"), ("test", "shared")):
        rows.append({"split": split, "patient_id": patient, "full_image_path": f"/{split}.png",
                     "is_complete": True})
    pd.DataFrame(rows).to_csv(manifest, index=False)
    audit = audit_cbis_manifest(manifest)
    assert audit["overlaps"]["val_test_patient_overlap"] == 1
    assert not audit["audit_passed"]
