from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from scripts.run_mixed_hard_negative_experiment import (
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
        hard_negative_manifest=tmp_path / "top1.csv",
        output_root=tmp_path / "runs",
        steps=800,
        device="cpu",
        dry_run=dry_run,
    )


def test_mixed_matrix_has_three_ratios_for_five_seeds() -> None:
    matrix = build_experiment_matrix()

    assert len(matrix) == 15
    assert len({item.run_name for item in matrix}) == 15
    assert {(item.condition, item.hard_fraction) for item in matrix} == {
        ("hard_0", 0.0),
        ("hard_25", 0.25),
        ("hard_50", 0.5),
    }
    assert {item.model_seed for item in matrix} == set(range(9201, 9206))


def test_mixed_commands_use_fixed_seeds_and_top1_manifest(tmp_path: Path) -> None:
    args = _args(tmp_path)

    for run in build_experiment_matrix():
        command = " ".join(build_training_command(run, args))
        assert f"--hard-negative-fraction {run.hard_fraction}" in command
        assert f"--model-seed {run.model_seed}" in command
        assert "--sampler-seed 9101" in command
        assert "--augmentation-seed 9101" in command
        assert "--negative-crop-seed 9101" in command
        if run.hard_fraction:
            assert f"--hard-negative-manifest {args.hard_negative_manifest}" in command
        else:
            assert "--hard-negative-manifest" not in command


def test_mixed_runner_resumes_and_dry_run_has_no_side_effects(tmp_path: Path) -> None:
    args = _args(tmp_path)
    first = build_experiment_matrix()[0]
    checkpoint = args.output_root / first.run_name / "ascr/model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    calls: list[list[str]] = []
    run_experiment(args, runner=lambda command, check: calls.append(command))
    assert len(calls) == 14

    dry = _args(tmp_path / "dry", dry_run=True)
    dry_calls: list[list[str]] = []
    run_experiment(dry, runner=lambda command, check: dry_calls.append(command))
    assert dry_calls == []
    assert not dry.output_root.exists()
