from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.analyze_hard_negative_experiment import (
    build_per_seed_metrics,
    paired_deltas,
)
from scripts.run_hard_negative_experiment import (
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
        ascr_manifest=tmp_path / "ascr.csv",
        fixed_multicrop_manifest=tmp_path / "fixed.csv",
        hard_negative_manifest=tmp_path / "hard.csv",
        output_root=tmp_path / "runs",
        steps=800,
        device="cpu",
        dry_run=dry_run,
    )


def test_experiment_matrix_pairs_three_conditions_across_five_seeds() -> None:
    matrix = build_experiment_matrix()

    assert len(matrix) == 15
    assert len({item.run_name for item in matrix}) == 15
    assert {item.condition for item in matrix} == {
        "ascr_single_crop",
        "ascr_fixed_multicrop",
        "ascr_hard_negative",
    }
    assert {item.model_seed for item in matrix} == {9201, 9202, 9203, 9204, 9205}
    assert all(len([item for item in matrix if item.model_seed == seed]) == 3 for seed in range(9201, 9206))


def test_training_commands_route_only_multicrop_manifests(tmp_path: Path) -> None:
    args = _args(tmp_path)
    by_condition = {item.condition: item for item in build_experiment_matrix() if item.model_seed == 9201}

    single = " ".join(build_training_command(by_condition["ascr_single_crop"], args))
    fixed = " ".join(build_training_command(by_condition["ascr_fixed_multicrop"], args))
    hard = " ".join(build_training_command(by_condition["ascr_hard_negative"], args))

    assert "--negative-crop-manifest" not in single
    assert f"--negative-crop-manifest {args.fixed_multicrop_manifest}" in fixed
    assert f"--negative-crop-manifest {args.hard_negative_manifest}" in hard
    for command in (single, fixed, hard):
        assert "--include-group ascr" in command
        assert "--model-seed 9201" in command
        assert "--sampler-seed 9101" in command
        assert "--augmentation-seed 9101" in command
        assert "--negative-crop-seed 9101" in command


def test_experiment_resume_skips_complete_checkpoint(tmp_path: Path) -> None:
    args = _args(tmp_path)
    first = build_experiment_matrix()[0]
    checkpoint = args.output_root / first.run_name / "ascr/model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    calls: list[list[str]] = []

    run_experiment(args, runner=lambda command, check: calls.append(command))

    assert len(calls) == 14
    assert (args.output_root / "experiment_matrix.csv").is_file()


def test_experiment_dry_run_has_no_side_effects(tmp_path: Path) -> None:
    args = _args(tmp_path, dry_run=True)
    calls: list[list[str]] = []

    run_experiment(args, runner=lambda command, check: calls.append(command))

    assert calls == []
    assert not args.output_root.exists()


def _analysis_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    matrix_rows = []
    metric_rows = []
    values = {
        (9201, "ascr_single_crop"): (0.40, 0.50, 4.0),
        (9201, "ascr_fixed_multicrop"): (0.45, 0.51, 3.8),
        (9201, "ascr_hard_negative"): (0.50, 0.50, 3.5),
        (9202, "ascr_single_crop"): (0.30, 0.48, 4.2),
        (9202, "ascr_fixed_multicrop"): (0.32, 0.49, 4.0),
        (9202, "ascr_hard_negative"): (0.42, 0.47, 3.7),
    }
    for (seed, condition), (external, cbis, normal_fp) in values.items():
        run_name = f"{condition}-seed{seed}-patch-classifier"
        matrix_rows.append({"run_name": run_name, "condition": condition, "model_seed": seed})
        for target in (0.25, 0.5, 1.0, 2.0, 4.0):
            metric_rows.extend(
                [
                    {"run_name": run_name, "group": "ascr", "dataset": "inbreast_positive", "dataset_type": "positive", "fp_target": target, "sensitivity": external},
                    {"run_name": run_name, "group": "ascr", "dataset": "real_lesion_val", "dataset_type": "positive", "fp_target": target, "sensitivity": cbis},
                    {"run_name": run_name, "group": "ascr", "dataset": "inbreast_normal", "dataset_type": "positive", "fp_target": target, "nonlesion_fp_per_image": normal_fp},
                ]
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(matrix_rows)


def test_analysis_pairs_conditions_within_same_model_seed() -> None:
    froc, matrix = _analysis_fixture()

    per_seed = build_per_seed_metrics(froc, matrix)
    deltas = paired_deltas(per_seed)

    hard = deltas[deltas["condition"] == "ascr_hard_negative"].sort_values("model_seed")
    np.testing.assert_allclose(hard["delta_inbreast_cpm"], [0.10, 0.12])
    np.testing.assert_allclose(hard["delta_inbreast_fp_per_image"], [-0.5, -0.5])


def test_analysis_rejects_missing_seed_condition_cell() -> None:
    froc, matrix = _analysis_fixture()
    matrix = matrix.iloc[:-1]
    froc = froc[froc["run_name"].isin(matrix["run_name"])]

    with pytest.raises(ValueError, match="complete condition"):
        build_per_seed_metrics(froc, matrix)
