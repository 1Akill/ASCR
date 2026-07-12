from argparse import Namespace
from pathlib import Path

from scripts.run_gray_shrink_experiment import build_experiment_matrix, build_training_command


def test_gray_shrink_matrix_has_two_mild_conditions(tmp_path: Path) -> None:
    matrix = build_experiment_matrix()
    assert len(matrix) == 10
    assert {run.condition for run in matrix} == {"noise_mild", "all_mild"}
    args = Namespace(
        global_manifest=tmp_path / "global.csv", local_manifest=tmp_path / "local.csv",
        copy_paste_manifest=tmp_path / "copy.csv", simple_insert_manifest=tmp_path / "simple.csv",
        ascr_manifest=tmp_path / "ascr.csv", output_root=tmp_path / "runs",
        steps=800, device="cpu", dry_run=False,
    )
    commands = {
        run.condition: " ".join(build_training_command(run, args))
        for run in matrix if run.model_seed == 9201
    }
    assert "--random-noise-std 0.015" in commands["noise_mild"]
    assert "--random-contrast 0.0" in commands["noise_mild"]
    assert "--random-contrast 0.1" in commands["all_mild"]
    assert "--random-intensity-shift 0.05" in commands["all_mild"]
    assert "--random-gamma-min 0.85" in commands["all_mild"]
    assert "--random-gamma-max 1.2" in commands["all_mild"]
    assert all("--photometric-probability 0.5" in command for command in commands.values())
