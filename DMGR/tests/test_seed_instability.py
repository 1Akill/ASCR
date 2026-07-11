from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest

from dmgr_medical.evaluation.seed_instability import seed_matrix
from scripts.run_seed_instability_matrix import build_training_command, run_matrix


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
