from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_signal_gray_experiment import build_per_seed_metrics, paired_deltas
from scripts.run_signal_gray_experiment import (
    build_experiment_matrix,
    build_training_command,
    run_experiment,
)


def _args(tmp_path: Path, *, dry_run: bool = False) -> Namespace:
    return Namespace(
        global_manifest=tmp_path / "global.csv",
        local_manifest=tmp_path / "local.csv",
        copy_paste_manifest=tmp_path / "copy.csv",
        simple_insert_manifest=tmp_path / "simple.csv",
        baseline_ascr_manifest=tmp_path / "baseline.csv",
        calibrated_ascr_manifest=tmp_path / "calibrated.csv",
        output_root=tmp_path / "runs",
        steps=800,
        device="cpu",
        dry_run=dry_run,
    )


def test_matrix_routes_four_conditions_over_five_seeds(tmp_path: Path) -> None:
    matrix = build_experiment_matrix()
    assert len(matrix) == 20
    assert {item.condition for item in matrix} == {
        "ascr_baseline", "ascr_signal_calibrated", "ascr_calibrated_gray_robust",
        "ascr_baseline_mild_gray_robust",
    }
    assert {item.model_seed for item in matrix} == set(range(9201, 9206))
    args = _args(tmp_path)
    commands = {item.condition: " ".join(build_training_command(item, args)) for item in matrix if item.model_seed == 9201}
    assert str(args.baseline_ascr_manifest) in commands["ascr_baseline"]
    assert str(args.calibrated_ascr_manifest) in commands["ascr_signal_calibrated"]
    assert "--random-gamma-min 0.7" in commands["ascr_calibrated_gray_robust"]
    assert "--random-gamma-max 1.4" in commands["ascr_calibrated_gray_robust"]
    assert "--random-contrast 0.2" in commands["ascr_calibrated_gray_robust"]
    mild = commands["ascr_baseline_mild_gray_robust"]
    assert str(args.baseline_ascr_manifest) in mild
    assert "--random-contrast 0.1" in mild
    assert "--random-intensity-shift 0.05" in mild
    assert "--random-noise-std 0.015" in mild
    assert "--random-gamma-min 0.85" in mild
    assert "--random-gamma-max 1.2" in mild


def test_runner_resumes_and_dry_run_is_side_effect_free(tmp_path: Path) -> None:
    args = _args(tmp_path)
    first = build_experiment_matrix()[0]
    checkpoint = args.output_root / first.run_name / "ascr/model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    calls: list[list[str]] = []
    run_experiment(args, runner=lambda command, check: calls.append(command))
    assert len(calls) == 19
    dry = _args(tmp_path / "dry", dry_run=True)
    run_experiment(dry, runner=lambda command, check: None)
    assert not dry.output_root.exists()


def test_analysis_computes_both_sequential_paired_deltas() -> None:
    conditions = ["ascr_baseline", "ascr_signal_calibrated", "ascr_calibrated_gray_robust"]
    values = {
        (9201, conditions[0]): 0.40, (9201, conditions[1]): 0.45, (9201, conditions[2]): 0.48,
        (9202, conditions[0]): 0.30, (9202, conditions[1]): 0.38, (9202, conditions[2]): 0.36,
    }
    matrix_rows, froc_rows = [], []
    for (seed, condition), value in values.items():
        run = f"{condition}-seed{seed}-patch-classifier"
        matrix_rows.append({"run_name": run, "condition": condition, "model_seed": seed})
        for target in (0.25, 0.5, 1.0, 2.0, 4.0):
            froc_rows.extend([
                {"run_name": run, "group": "ascr", "dataset": "inbreast_positive", "fp_target": target, "sensitivity": value},
                {"run_name": run, "group": "ascr", "dataset": "real_lesion_val", "fp_target": target, "sensitivity": 0.5},
                {"run_name": run, "group": "ascr", "dataset": "inbreast_normal", "fp_target": target, "nonlesion_fp_per_image": 3.0},
            ])
    per_seed = build_per_seed_metrics(pd.DataFrame(froc_rows), pd.DataFrame(matrix_rows))
    deltas = paired_deltas(per_seed)
    signal = deltas[deltas.comparison == "signal_vs_baseline"].sort_values("model_seed")
    gray = deltas[deltas.comparison == "gray_vs_signal"].sort_values("model_seed")
    np.testing.assert_allclose(signal.delta_inbreast_cpm, [0.05, 0.08])
    np.testing.assert_allclose(gray.delta_inbreast_cpm, [0.03, -0.02])
