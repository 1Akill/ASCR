from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from scripts.run_paired_ascr_grid import (
    DELTAS,
    EPSILONS,
    LAMBDAS,
    build_tasks,
    train_dir,
)


def _args(tmp_path: Path) -> Namespace:
    return Namespace(
        global_manifest=Path("global.csv"),
        local_manifest=Path("local.csv"),
        ascr_manifest=Path("ascr.csv"),
        probe_checkpoint=Path("probe.pt"),
        output_root=tmp_path,
        seed=[9201, 9202, 9203, 9204, 9205],
        synthetic_limit=66,
        steps=800,
        num_workers=2,
        device="cuda",
    )


def test_grid_has_locked_36_configs_and_five_seeds(tmp_path: Path) -> None:
    tasks = build_tasks(_args(tmp_path))
    assert len(tasks) == len(EPSILONS) * len(DELTAS) * len(LAMBDAS) * 5 == 180
    assert len({(task.epsilon, task.delta, task.pair_lambda) for task in tasks}) == 36


def test_grid_trains_only_paired_condition_and_has_no_test_arguments(tmp_path: Path) -> None:
    task = build_tasks(_args(tmp_path))[0]
    command = list(task.command)
    assert command[command.index("--condition") + 1] == "paired_ascr"
    assert "--test-manifest" not in command
    assert "--positive-manifest" not in command
    assert "inbreast" not in " ".join(command).lower()


def test_center_configuration_reuses_existing_directory_name(tmp_path: Path) -> None:
    assert train_dir(tmp_path, 4, 0.05, 0.05, 9201) == (
        tmp_path / "train_eps4_d0.05_l0.05_seed9201"
    )
