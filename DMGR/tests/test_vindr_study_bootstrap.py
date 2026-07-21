from __future__ import annotations

import pandas as pd

from scripts.bootstrap_vindr_by_study import clustered_metric_bootstrap


def test_clustered_metric_bootstrap_resamples_intact_studies() -> None:
    rows = []
    for method, values in {"repaired": {"p1": 2.0, "p2": 2.0}, "real": {"p1": 0.0, "p2": 2.0}}.items():
        for seed in range(9201, 9206):
            for target in (0.25, 0.5, 1.0, 2.0, 4.0):
                for patient, value in values.items():
                    rows.append({"method": method, "seed": seed, "fp_target": target,
                                 "patient_id": patient, "sample_id": patient, "fp": value})
    methods, comparisons = clustered_metric_bootstrap(
        pd.DataFrame(rows), value_column="fp", reference="repaired",
        comparisons=("real",), replicates=1000, seed=7,
    )
    assert methods.set_index("method").loc["repaired", "point_estimate"] == 2.0
    assert comparisons.iloc[0].point_delta == 1.0
    assert comparisons.iloc[0].study_bootstrap_ci95_low >= 0.0
