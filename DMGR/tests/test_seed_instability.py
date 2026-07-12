from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest
import numpy as np
import pandas as pd

from dmgr_medical.evaluation.seed_instability import (
    factor_deltas,
    patient_bootstrap,
    patient_mean_bootstrap,
    seed_matrix,
)
from scripts.run_seed_instability_matrix import build_training_command, run_matrix
from scripts.analyze_seed_instability import _largest_factor_range, build_froc_metric_table


def _runner_args(tmp_path: Path, *, dry_run: bool = False) -> Namespace:
    return Namespace(
        global_manifest=tmp_path / "global.csv",
        local_manifest=tmp_path / "local.csv",
        copy_paste_manifest=tmp_path / "copy.csv",
        simple_insert_manifest=tmp_path / "simple.csv",
        ascr_manifest=tmp_path / "ascr.csv",
        output_root=tmp_path / "runs",
        device="cpu",
        steps=800,
        synthetic_limit=66,
        dry_run=dry_run,
    )


def test_seed_matrix_has_predeclared_nine_unique_configurations() -> None:
    matrix = seed_matrix()

    assert len(matrix) == 9
    assert len({item.name for item in matrix}) == 9
    assert matrix[0].name == "reference"
    assert matrix[0].seed_tuple == (9101, 9101, 9101, 9101)
    assert sum(item.model_seed != 9101 for item in matrix) == 2
    assert sum(item.sampler_seed != 9101 for item in matrix) == 2
    assert sum(item.augmentation_seed != 9101 for item in matrix) == 2
    assert sum(item.negative_crop_seed != 9101 for item in matrix) == 2


@pytest.mark.parametrize(
    "alternates",
    [
        (9102,),
        (9102, 9103, 9104),
        (9102, 9102),
        (9101, 9102),
    ],
)
def test_seed_matrix_rejects_invalid_alternates(alternates: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="alternate"):
        seed_matrix(reference=9101, alternates=alternates)


def test_training_command_contains_exact_component_seeds(tmp_path: Path) -> None:
    config = seed_matrix()[4]

    command = build_training_command(config, _runner_args(tmp_path))
    joined = " ".join(command)

    assert "--include-group ascr" in joined
    assert "--include-group simple_insert" in joined
    assert "--synthetic-limit 66" in joined
    assert "--steps 800" in joined
    assert f"--model-seed {config.model_seed}" in joined
    assert f"--sampler-seed {config.sampler_seed}" in joined
    assert f"--augmentation-seed {config.augmentation_seed}" in joined
    assert f"--negative-crop-seed {config.negative_crop_seed}" in joined


def test_run_matrix_resumes_only_complete_configurations(tmp_path: Path) -> None:
    args = _runner_args(tmp_path)
    reference = args.output_root / "seeddiag-reference-seed9101-patch-classifier"
    (reference / "ascr").mkdir(parents=True)
    (reference / "simple_insert").mkdir(parents=True)
    (reference / "ascr/model.pt").touch()
    (reference / "simple_insert/model.pt").touch()
    calls: list[list[str]] = []

    run_matrix(args, runner=lambda command, check: calls.append(command))

    assert len(calls) == 8
    assert (args.output_root / "training_matrix.csv").is_file()


def test_run_matrix_dry_run_does_not_launch_or_create_output(tmp_path: Path) -> None:
    args = _runner_args(tmp_path, dry_run=True)
    calls: list[list[str]] = []

    run_matrix(args, runner=lambda command, check: calls.append(command))

    assert calls == []
    assert not args.output_root.exists()


def test_factor_deltas_pair_methods_within_configuration() -> None:
    metrics = pd.DataFrame(
        [
            {"run_name": "reference", "group": "ascr", "cpm": 0.50},
            {"run_name": "reference", "group": "simple_insert", "cpm": 0.40},
            {"run_name": "model-9102", "group": "ascr", "cpm": 0.35},
            {"run_name": "model-9102", "group": "simple_insert", "cpm": 0.38},
        ]
    )
    matrix = pd.DataFrame(
        [
            {"run_name": "reference", "name": "reference", "factor": "reference", "level": 9101},
            {"run_name": "model-9102", "name": "model-9102", "factor": "model", "level": 9102},
        ]
    )

    result = factor_deltas(metrics, matrix)

    ascr = result[(result.group == "ascr") & (result.configuration == "model-9102")].iloc[0]
    simple = result[(result.group == "simple_insert") & (result.configuration == "model-9102")].iloc[0]
    assert np.isclose(ascr.delta_from_reference, -0.15)
    assert np.isclose(simple.delta_from_reference, -0.02)
    assert np.isclose(ascr.method_specific_delta, -0.13)
    assert np.isclose(simple.method_specific_delta, -0.13)


def test_factor_deltas_reject_missing_method_pair() -> None:
    metrics = pd.DataFrame(
        [
            {"run_name": "reference", "group": "ascr", "cpm": 0.50},
            {"run_name": "reference", "group": "simple_insert", "cpm": 0.40},
            {"run_name": "model-9102", "group": "ascr", "cpm": 0.35},
        ]
    )
    matrix = pd.DataFrame(
        [
            {"run_name": "reference", "name": "reference", "factor": "reference", "level": 9101},
            {"run_name": "model-9102", "name": "model-9102", "factor": "model", "level": 9102},
        ]
    )

    with pytest.raises(ValueError, match="missing method pairs"):
        factor_deltas(metrics, matrix)


def test_patient_bootstrap_is_deterministic_and_patient_level() -> None:
    frame = pd.DataFrame(
        {
            "patient_id": ["a", "a", "b", "b", "c", "c"],
            "detected": [1, 1, 0, 0, 1, 0],
        }
    )

    first = patient_bootstrap(
        frame,
        "detected",
        lambda sample: float(sample.groupby("patient_id")["detected"].mean().mean()),
        samples=200,
        seed=20260711,
    )
    second = patient_bootstrap(
        frame,
        "detected",
        lambda sample: float(sample.groupby("patient_id")["detected"].mean().mean()),
        samples=200,
        seed=20260711,
    )

    assert first == second
    assert first[1] <= first[0] <= first[2]


def test_patient_bootstrap_rejects_missing_patient_ids() -> None:
    frame = pd.DataFrame({"patient_id": ["", ""], "detected": [1, 0]})

    with pytest.raises(ValueError, match="patient_id"):
        patient_bootstrap(frame, "detected", lambda sample: float(sample["detected"].mean()))


def test_vectorized_patient_mean_bootstrap_matches_generic_result() -> None:
    frame = pd.DataFrame(
        {
            "patient_id": ["a", "a", "b", "c", "c", "c"],
            "detected": [1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        }
    )
    generic = patient_bootstrap(
        frame,
        "detected",
        lambda sample: float(sample["detected"].mean()),
        samples=200,
        seed=20260711,
    )

    vectorized = patient_mean_bootstrap(
        frame,
        "detected",
        samples=200,
        seed=20260711,
    )

    np.testing.assert_allclose(vectorized, generic)


def test_build_froc_metric_table_separates_cpm_and_false_positives() -> None:
    frame = pd.DataFrame(
        [
            {"run_name": "r", "group": "ascr", "dataset": "inbreast_positive", "dataset_type": "positive", "fp_target": 0.25, "sensitivity": 0.2},
            {"run_name": "r", "group": "ascr", "dataset": "inbreast_positive", "dataset_type": "positive", "fp_target": 0.50, "sensitivity": 0.6},
            {"run_name": "r", "group": "ascr", "dataset": "inbreast_normal", "dataset_type": "positive", "fp_target": 0.25, "sensitivity": 0.0, "nonlesion_fp_per_image": 1.5},
            {"run_name": "r", "group": "ascr", "dataset": "inbreast_normal", "dataset_type": "positive", "fp_target": 0.50, "sensitivity": 0.0, "nonlesion_fp_per_image": 2.5},
            {"run_name": "r", "group": "ascr", "dataset": "real_global_val_normal", "dataset_type": "normal", "fp_target": 0.25, "fp_per_image": 0.2},
            {"run_name": "r", "group": "ascr", "dataset": "real_global_val_normal", "dataset_type": "normal", "fp_target": 0.50, "fp_per_image": 0.4},
        ]
    )

    result = build_froc_metric_table(frame)

    assert np.isclose(result.loc[0, "cpm__inbreast_positive"], 0.4)
    assert np.isclose(result.loc[0, "fp_per_image__inbreast_normal"], 2.0)
    assert np.isclose(result.loc[0, "fp_per_image__real_global_val_normal"], 0.3)


def test_largest_factor_range_includes_reference_level() -> None:
    deltas = pd.DataFrame(
        [
            {"group": "ascr", "metric": "cpm", "factor": "crop", "delta_from_reference": -0.36},
            {"group": "ascr", "metric": "cpm", "factor": "crop", "delta_from_reference": -0.21},
            {"group": "ascr", "metric": "cpm", "factor": "sampler", "delta_from_reference": -0.34},
            {"group": "ascr", "metric": "cpm", "factor": "sampler", "delta_from_reference": -0.12},
        ]
    )

    result = _largest_factor_range(deltas, "cpm")

    assert result == ("crop", 0.36)
