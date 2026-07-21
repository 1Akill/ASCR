from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import torch
from PIL import Image

from dmgr_medical.downstream.records import Record
from dmgr_medical.downstream.trainer import scanner_consistency_penalty, train_group
import scripts.evaluate_scanner_stress_fp as scanner_stress
from scripts.evaluate_scanner_stress_fp import _transform
from scripts.run_ascr_external_fp_repair import (
    analyze,
    froc_command,
    load_screen,
    run_dirs,
    stress_command,
    train_command,
)


def test_external_fp_protocol_is_validation_only_and_has_locked_weights() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "confs/ascr_external_fp_repair_v1.yml"
    screen, base = load_screen(path)

    assert screen["evaluation_scope"] == "validation_only"
    assert base["evaluation_scope"] == "validation_only"
    assert list(screen["candidates"]) == [
        "rect_step_020_legacy",
        "rect_step_020_w100",
        "rect_step_020_w050",
        "rect_step_020_w025",
    ]
    assert screen["candidates"]["rect_step_020_w050"]["synthetic_loss_weight"] == 0.5


def test_external_fp_train_command_enables_new_protocol_only_for_repair() -> None:
    root = Path(__file__).resolve().parents[1]
    screen, base = load_screen(root / "confs/ascr_external_fp_repair_v1.yml")
    legacy = train_command(
        screen,
        base,
        Path("/tmp/output"),
        group="rect_step_020_legacy",
        seed=9201,
        device="cpu",
        workers=0,
    )
    repaired = train_command(
        screen,
        base,
        Path("/tmp/output"),
        group="rect_step_020_w050",
        seed=9201,
        device="cpu",
        workers=0,
    )

    assert "--fresh-augmentation-per-draw" not in legacy
    assert "--source-balanced-batches" not in legacy
    assert "--fresh-augmentation-per-draw" in repaired
    assert "--source-balanced-batches" in repaired
    assert repaired[repaired.index("--synthetic-loss-weight") + 1] == "0.5"


def test_external_fp_confirmation_can_select_two_groups_and_multiple_seeds() -> None:
    root = Path(__file__).resolve().parents[1]
    screen, base = load_screen(root / "confs/ascr_external_fp_repair_v1.yml")
    candidates = ["rect_step_020_legacy", "rect_step_020_w100"]
    seeds = [9201, 9202, 9203]
    output = Path("/tmp/output")

    paths = run_dirs(screen, output, seeds, candidates)
    command = froc_command(screen, base, output, seeds, candidates, "cpu")

    assert len(paths) == 6
    assert output / "downstream/rect_step_020_w100/seed9203" in paths
    assert "rect_step_020_w050" not in command
    assert command.count("--run-dir") == 6
    assert command.count("--group") == 2


def test_factorial_protocol_is_two_by_two_and_requests_positive_stress() -> None:
    root = Path(__file__).resolve().parents[1]
    screen = yaml.safe_load(
        (root / "confs/ascr_external_fp_factorial_v2.yml").read_text()
    )
    _, base = load_screen(root / "confs/ascr_external_fp_repair_v1.yml")
    flags = {
        (
            candidate["fresh_augmentation_per_draw"],
            candidate["source_balanced_batches"],
        )
        for candidate in screen["candidates"].values()
    }
    command = stress_command(
        screen,
        base,
        Path("/tmp/output"),
        [9201],
        list(screen["candidates"]),
        "cpu",
    )

    assert flags == {(False, False), (True, False), (False, True), (True, True)}
    assert "--positive-manifest" in command
    assert command.count("--positive-fp-target") == 5


def test_negative_fresh_protocol_refreshes_only_negative_draws() -> None:
    root = Path(__file__).resolve().parents[1]
    screen = yaml.safe_load(
        (root / "confs/ascr_external_fp_negative_fresh_v1.yml").read_text()
    )
    _, base = load_screen(root / "confs/ascr_external_fp_repair_v1.yml")
    command = train_command(
        screen,
        base,
        Path("/tmp/output"),
        group="rect_step_020_balance_negfresh",
        seed=9201,
        device="cpu",
        workers=0,
    )

    assert "--fresh-negative-augmentation-per-draw" in command
    assert "--fresh-augmentation-per-draw" not in command
    assert "--source-balanced-batches" in command


def test_bilateral_consistency_protocol_has_one_fixed_candidate() -> None:
    root = Path(__file__).resolve().parents[1]
    screen = yaml.safe_load(
        (root / "confs/ascr_external_fp_bilateral_consistency_v1.yml").read_text()
    )
    _, base = load_screen(root / "confs/ascr_external_fp_repair_v1.yml")
    group = "rect_step_020_bilateral_consistency"
    command = train_command(
        screen,
        base,
        Path("/tmp/output"),
        group=group,
        seed=9201,
        device="cpu",
        workers=0,
    )

    assert command[command.index("--scanner-consistency-weight") + 1] == "0.25"
    assert command[command.index("--scanner-consistency-margin") + 1] == "0.1"
    assert command[command.index("--random-blur-sigma-max") + 1] == "0.6"


def test_positive_weighted_consistency_protocol_freezes_four_x_multiplier() -> None:
    root = Path(__file__).resolve().parents[1]
    screen = yaml.safe_load(
        (root / "confs/ascr_external_fp_bilateral_consistency_v2.yml").read_text()
    )
    _, base = load_screen(root / "confs/ascr_external_fp_repair_v1.yml")
    assert screen["status"] == "completed_gate_failed"
    assert screen["diagnostic_result"]["verdict"] == "stop_consistency_branch"
    command = train_command(
        screen,
        base,
        Path("/tmp/output"),
        group="rect_step_020_bilateral_pos4",
        seed=9201,
        device="cpu",
        workers=0,
    )

    assert command[
        command.index("--scanner-positive-consistency-multiplier") + 1
    ] == "4.0"


def test_bilateral_consistency_penalty_has_correct_class_direction() -> None:
    clean = torch.tensor([2.0, -2.0, 1.0, -1.0])
    perturbed = torch.tensor([0.0, 0.0, 1.2, -1.2])
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])

    penalty = scanner_consistency_penalty(
        clean, perturbed, labels, margin=0.1
    )

    assert penalty[0] > 0
    assert penalty[1] > 0
    assert penalty[2] == 0
    assert penalty[3] == 0


def test_scanner_stress_can_gate_positive_cpm(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "seed9201"
    model_path = run_dir / "candidate/model.pt"
    model_path.parent.mkdir(parents=True)
    model_path.touch()
    positive_manifest = tmp_path / "positive.csv"
    positive_manifest.write_text(
        "image_path,mask_path\npositive_a.png,mask_a.png\npositive_b.png,mask_b.png\n"
    )

    monkeypatch.setattr(scanner_stress, "_normal_paths", lambda *_: [Path("n1"), Path("n2")])
    monkeypatch.setattr(scanner_stress, "_load_model", lambda *_: object())
    monkeypatch.setattr(
        scanner_stress,
        "_collect_normal_candidates",
        lambda *_, **__: [np.asarray([0.9, 0.1]), np.asarray([0.9, 0.1])],
    )
    monkeypatch.setattr(
        scanner_stress,
        "_collect_positive_candidates",
        lambda *_, **__: [
            {"scores": np.asarray([0.9]), "hits": np.asarray([True])},
            {"scores": np.asarray([0.9]), "hits": np.asarray([True])},
        ],
    )
    monkeypatch.setattr(
        scanner_stress,
        "_read_gray",
        lambda *_: np.full((80, 80), 128, dtype=np.float32),
    )
    monkeypatch.setattr(
        scanner_stress,
        "_predict_candidates",
        lambda *_, **__: (
            np.asarray([[0, 0, 80, 80]], dtype=np.float32),
            np.asarray([0.9]),
        ),
    )

    summary = scanner_stress.evaluate(
        global_manifest=tmp_path / "global.csv",
        run_dirs=[run_dir],
        groups=["candidate"],
        output_dir=tmp_path / "stress",
        device=torch.device("cpu"),
        fp_target=1.0,
        crop_size=80,
        stride=32,
        batch_size=2,
        nms_iou=0.3,
        component_filter="light",
        positive_manifest=positive_manifest,
    )

    assert summary.loc[0, "clean_cpm"] == 0.6
    assert summary.loc[0, "worst_stress_cpm"] == 0.6
    assert (tmp_path / "stress/scanner_stress_positive_rows.csv").is_file()


def test_joint_gate_rejects_normal_fp_gain_that_loses_positive_stress_cpm(
    tmp_path: Path,
) -> None:
    (tmp_path / "froc").mkdir()
    (tmp_path / "scanner_stress").mkdir()
    pd.DataFrame(
        [
            {"seed": 9201, "group": "legacy", "dataset": "cbis_val", "dataset_type": "positive", "sensitivity": 0.65},
            {"seed": 9201, "group": "candidate", "dataset": "cbis_val", "dataset_type": "positive", "sensitivity": 0.65},
        ]
    ).to_csv(tmp_path / "froc/froc_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "seed": 9201,
                "group": "legacy",
                "mean_stress_fp": 2.0,
                "worst_stress_fp": 3.0,
                "clean_cpm": 0.65,
                "mean_stress_cpm": 0.62,
                "worst_stress_cpm": 0.60,
                "worst_stress_cpm_drop_from_clean": -0.05,
            },
            {
                "seed": 9201,
                "group": "candidate",
                "mean_stress_fp": 1.0,
                "worst_stress_fp": 1.5,
                "clean_cpm": 0.65,
                "mean_stress_cpm": 0.50,
                "worst_stress_cpm": 0.45,
                "worst_stress_cpm_drop_from_clean": -0.20,
            },
        ]
    ).to_csv(tmp_path / "scanner_stress/scanner_stress_summary.csv", index=False)
    screen = {
        "selection_gate": {
            "reference": "legacy",
            "maximum_cpm_drop": 0.01,
            "maximum_worst_stress_cpm_drop": 0.01,
            "maximum_mean_stress_cpm_drop": 0.01,
            "maximum_stress_cpm_drop_from_clean": 0.10,
        }
    }

    analyze(screen, tmp_path)
    summary = pd.read_csv(tmp_path / "analysis/candidate_summary.csv").set_index("group")

    assert not bool(summary.loc["candidate", "selection_gate_passed"])


def test_scanner_stress_transforms_are_deterministic_and_nontrivial() -> None:
    image = np.arange(64, dtype=np.float32).reshape(8, 8) * 4.0
    for name in ("gamma_085", "gamma_115", "blur_080", "noise_004"):
        first = _transform(image, name, seed=7)
        repeated = _transform(image, name, seed=7)
        assert np.array_equal(first, repeated)
        assert not np.array_equal(first, image)


def test_source_balanced_weighted_training_runs_one_cpu_step(tmp_path: Path) -> None:
    paths = []
    for index, value in enumerate((32, 64, 96, 128, 160, 192)):
        path = tmp_path / f"image_{index}.png"
        Image.fromarray(np.full((80, 80), value, dtype=np.uint8)).save(path)
        paths.append(path)
    train_records = [
        Record(str(paths[0]), 1, "real_positive", 0, 0, 80, "real-0"),
        Record(str(paths[1]), 1, "real_positive", 0, 0, 80, "real-1"),
        Record(str(paths[2]), 1, "synthetic_smoke", 0, 0, 80, "synthetic-0"),
        Record(str(paths[3]), 0, "real_negative", 0, 0, 80, "negative-0"),
        Record(str(paths[4]), 0, "real_negative", 0, 0, 80, "negative-1"),
    ]
    val_records = [
        Record(str(paths[1]), 1, "real_positive", 0, 0, 80, "val-positive"),
        Record(str(paths[5]), 0, "real_negative", 0, 0, 80, "val-negative"),
    ]
    args = Namespace(
        model_seed=1,
        augmentation_seed=2,
        sampler_seed=3,
        image_size=80,
        no_train_augmentation=False,
        random_translate_px=0,
        random_intensity_shift=0.0,
        random_contrast=0.0,
        random_noise_std=0.01,
        random_gamma_min=1.0,
        random_gamma_max=1.0,
        photometric_probability=1.0,
        negative_photometric_scale=1.0,
        fresh_augmentation_per_draw=True,
        fresh_negative_augmentation_per_draw=False,
        random_blur_sigma_min=0.2,
        random_blur_sigma_max=0.6,
        random_blur_probability=0.5,
        scanner_consistency_weight=0.25,
        scanner_consistency_margin=0.1,
        scanner_positive_consistency_multiplier=4.0,
        source_balanced_batches=True,
        synthetic_positive_per_batch=1,
        synthetic_loss_weight=0.5,
        hard_negative_fraction=None,
        batch_size=4,
        steps=1,
        num_workers=0,
        eval_batch_size=2,
        model_arch="small_cnn",
        lr=3e-4,
        weight_decay=1e-4,
        log_every=1,
    )

    result = train_group(
        group_name="smoke",
        train_records=train_records,
        val_records=val_records,
        args=args,
        output_dir=tmp_path / "output",
        device=torch.device("cpu"),
    )

    assert result["source_balanced_batches"] is True
    assert result["fresh_augmentation_per_draw"] is True
    assert result["synthetic_loss_weight"] == 0.5
    assert result["scanner_consistency_weight"] == 0.25
    assert result["scanner_positive_consistency_multiplier"] == 4.0
    assert (tmp_path / "output/smoke/model.pt").is_file()
