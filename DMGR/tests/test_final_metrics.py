from __future__ import annotations

import numpy as np
import pandas as pd

from dmgr_medical.evaluation.final_metrics import (
    lesion_location_metrics,
    paired_patient_bootstrap,
)


def test_lesion_location_metrics_perfect_candidate(monkeypatch) -> None:
    image = np.zeros((8, 8), dtype=np.uint8)
    lesion = np.zeros((8, 8), dtype=bool)
    lesion[3:5, 3:5] = True
    support = lesion.copy()
    monkeypatch.setattr(
        "dmgr_medical.evaluation.final_metrics.calcification_candidate_mask",
        lambda _image, _support: lesion.copy(),
    )
    result = lesion_location_metrics(image, lesion, support)
    assert result["lesion_iou"] == 1.0
    assert result["component_recall"] == 1.0
    assert result["mask_spill_ratio"] == 0.0


def test_patient_bootstrap_preserves_patient_clusters() -> None:
    rows = []
    for method, detected_by_patient in {
        "repaired": {"p1": 1, "p2": 1},
        "baseline": {"p1": 0, "p2": 1},
    }.items():
        for seed in range(9201, 9206):
            for target in (0.25, 0.5, 1.0, 2.0, 4.0):
                for patient, detected in detected_by_patient.items():
                    rows.append(
                        {
                            "method": method,
                            "seed": seed,
                            "fp_target": target,
                            "patient_id": patient,
                            "sample_id": patient,
                            "detected": detected,
                        }
                    )
    _, methods, comparisons = paired_patient_bootstrap(
        pd.DataFrame(rows),
        methods=("repaired", "baseline"),
        reference="repaired",
        comparisons=("baseline",),
        replicates=1000,
        seed=7,
    )
    assert methods.set_index("method").loc["repaired", "point_cpm"] == 1.0
    assert comparisons.iloc[0]["point_delta_cpm"] == 0.5
    assert comparisons.iloc[0]["patient_bootstrap_ci95_low"] >= 0.0
