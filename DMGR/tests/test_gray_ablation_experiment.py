from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from scripts.run_gray_ablation_experiment import (
    build_experiment_matrix,
    build_training_command,
)


def test_gray_ablation_matrix_has_five_components_and_five_seeds(tmp_path: Path) -> None:
    matrix = build_experiment_matrix()
    assert len(matrix) == 25
    assert {run.condition for run in matrix} == {
        "gamma", "contrast_brightness", "noise", "gamma_contrast_brightness", "all",
    }
    assert {run.model_seed for run in matrix} == set(range(9201, 9206))

    args = Namespace(
        global_manifest=tmp_path / "global.csv",
        local_manifest=tmp_path / "local.csv",
        copy_paste_manifest=tmp_path / "copy.csv",
        simple_insert_manifest=tmp_path / "simple.csv",
        ascr_manifest=tmp_path / "ascr.csv",
        output_root=tmp_path / "runs",
        steps=800,
        device="cpu",
        dry_run=False,
    )
    commands = {
        run.condition: build_training_command(run, args)
        for run in matrix if run.model_seed == 9201
    }
    joined = {name: " ".join(command) for name, command in commands.items()}
    assert "--random-gamma-min 0.7" in joined["gamma"]
    assert "--random-contrast 0.0" in joined["gamma"]
    assert "--random-contrast 0.2" in joined["contrast_brightness"]
    assert "--random-gamma-min 1.0" in joined["contrast_brightness"]
    assert "--random-noise-std 0.03" in joined["noise"]
    assert "--random-intensity-shift 0.0" in joined["noise"]
    assert "--random-noise-std 0.0" in joined["gamma_contrast_brightness"]
    assert "--random-noise-std 0.03" in joined["all"]
    assert all("--photometric-probability 1.0" in value for value in joined.values())
