from __future__ import annotations

from argparse import Namespace
from pathlib import Path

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
