from __future__ import annotations

import pandas as pd

from scripts.analyze_vindr_external import DATASETS, FP_TARGETS, METHODS, SEEDS, select_locked_runs


def test_select_locked_runs_excludes_duplicate_baseline_ascr() -> None:
    groups = {
        "repaired_ascr": ("rect_step_020", "seed{seed}"),
        "original_ascr": ("ascr", "seed{seed}"),
        "no_gradient": ("global_local_no_grad", "seed{seed}"),
        "real_only": ("real_only", "augmentation-baselines-seed{seed}-patch-classifier"),
        "gcdm": ("gcdm", "seed{seed}"),
        "lefusion": ("lefusion", "seed{seed}"),
    }
    rows = []
    for method in METHODS:
        group, run = groups[method]
        for seed in SEEDS:
            for dataset in DATASETS:
                for target in FP_TARGETS:
                    rows.append({"group": group, "run_name": run.format(seed=seed), "seed": seed,
                                 "dataset": dataset, "fp_target": target})
    for seed in SEEDS:
        for dataset in DATASETS:
            for target in FP_TARGETS:
                rows.append({"group": "ascr", "run_name": f"augmentation-baselines-seed{seed}-patch-classifier",
                             "seed": seed, "dataset": dataset, "fp_target": target})
    selected, excluded = select_locked_runs(pd.DataFrame(rows))
    assert len(selected) == len(METHODS) * len(SEEDS) * len(DATASETS) * len(FP_TARGETS)
    assert len(excluded) == len(SEEDS) * len(DATASETS) * len(FP_TARGETS)
    assert set(selected.method) == set(METHODS)
