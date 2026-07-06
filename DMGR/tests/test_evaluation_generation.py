import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dmgr_medical.evaluation.generation import evaluate_branch

from dmgr_medical.quality import (
    compare_distributions,
    image_metrics,
    screen_nearest_neighbors,
    summarize_distribution,
)


def make_tiny_patch_manifest(
    tmp_path: Path, kind: str, image_size: int
) -> Path:
    rows: list[dict[str, str]] = []
    for split, values in (("train", (40, 120, 200)), ("val", (70, 150))):
        for index, value in enumerate(values):
            path = tmp_path / "patches" / kind / split / f"{index}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(
                np.full((image_size, image_size), value, np.uint8), mode="L"
            ).save(path)
            rows.append(
                {"kind": kind, "split": split, "image_path": str(path)}
            )
    manifest = tmp_path / "patch_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def test_evaluate_branch_writes_complete_report(tmp_path: Path) -> None:
    manifest = make_tiny_patch_manifest(tmp_path, kind="local", image_size=16)
    samples = tmp_path / "samples"
    samples.mkdir()
    for index, value in enumerate((60, 100, 160, 210)):
        Image.fromarray(
            np.full((16, 16), value, np.uint8), mode="L"
        ).save(samples / f"sample_{index:05d}.png")
    (tmp_path / "metadata.json").write_text(
        json.dumps({"step": 123, "source_checkpoint": "/checkpoints/local.pt"})
    )

    result = evaluate_branch(
        "local", samples, manifest, tmp_path / "report", expected_count=4
    )

    assert result["kind"] == "local"
    assert result["sample_count"] == 4
    assert result["metadata"]["step"] == 123
    assert set(result["flags"]) == {
        "periodicity_count",
        "repetition_count",
        "memorization_count",
    }
    assert (tmp_path / "report" / "metrics.json").is_file()
    assert (tmp_path / "report" / "report.md").is_file()
    assert (tmp_path / "report" / "intensity.png").is_file()
    assert (tmp_path / "report" / "spectrum.png").is_file()
    assert (tmp_path / "report" / "nearest_neighbors.png").is_file()
    saved = json.loads((tmp_path / "report" / "metrics.json").read_text())
    json.dumps(saved, allow_nan=False)
    report = (tmp_path / "report" / "report.md").read_text()
    assert "生成样本与验证集指标" in report
    assert "周期性风险" in report
    assert "重复风险" in report
    assert "记忆风险" in report
    assert (
        "这些指标用于生成质量筛查，不证明临床真实性、病灶诊断价值或隐私泄漏；"
        "最终结论需要人工影像复核和后续下游实验。"
    ) in report


def test_evaluate_branch_rejects_wrong_generated_count(tmp_path: Path) -> None:
    manifest = make_tiny_patch_manifest(tmp_path, kind="global", image_size=16)
    samples = tmp_path / "samples"
    samples.mkdir()
    Image.fromarray(np.zeros((16, 16), np.uint8), mode="L").save(
        samples / "sample_00000.png"
    )

    with pytest.raises(ValueError, match="Expected 4 generated PNG files, found 1"):
        evaluate_branch(
            "global", samples, manifest, tmp_path / "report", expected_count=4
        )


def test_evaluate_generation_cli_help_lists_required_arguments() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/evaluate_generation.py", "--help"],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    for option in (
        "--manifest",
        "--global-dir",
        "--local-dir",
        "--output-dir",
        "--expected-count",
    ):
        assert option in result.stdout


def test_evaluate_generation_cli_accepts_custom_expected_count(
    tmp_path: Path,
) -> None:
    manifest = make_tiny_patch_manifest(tmp_path, kind="global", image_size=16)
    local_rows = []
    for split, values in (("train", (20, 100, 180)), ("val", (60, 140))):
        for index, value in enumerate(values):
            path = tmp_path / "patches" / "local" / split / f"{index}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((16, 16), value, np.uint8), mode="L").save(path)
            local_rows.append(
                {"kind": "local", "split": split, "image_path": str(path)}
            )
    frame = pd.read_csv(manifest)
    pd.concat([frame, pd.DataFrame(local_rows)], ignore_index=True).to_csv(
        manifest, index=False
    )
    for branch in ("global", "local"):
        samples = tmp_path / branch / "samples"
        samples.mkdir(parents=True)
        for index, value in enumerate((50, 90, 130, 170)):
            Image.fromarray(
                np.full((16, 16), value, np.uint8), mode="L"
            ).save(samples / f"sample_{index:05d}.png")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_generation.py",
            "--manifest",
            str(manifest),
            "--global-dir",
            str(tmp_path / "global"),
            "--local-dir",
            str(tmp_path / "local"),
            "--output-dir",
            str(tmp_path / "report"),
            "--expected-count",
            "4",
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "report" / "report.md").is_file()


def test_high_frequency_metrics_distinguish_checkerboard_from_constant() -> None:
    constant = np.full((32, 32), 128, dtype=np.uint8)
    checkerboard = ((np.indices((32, 32)).sum(axis=0) % 2) * 255).astype(np.uint8)

    flat = image_metrics(constant, "global")
    periodic = image_metrics(checkerboard, "global")

    assert periodic["laplacian_variance"] > flat["laplacian_variance"]
    assert periodic["high_frequency_ratio"] > flat["high_frequency_ratio"]
    assert periodic["periodic_peak_ratio"] > flat["periodic_peak_ratio"]


def test_local_bright_spot_counter_detects_small_bright_islands() -> None:
    image = np.full((32, 32), 30, dtype=np.uint8)
    image[8:10, 9:11] = 240
    image[20, 22] = 255

    assert image_metrics(image, "local")["bright_spot_count"] == 2


def test_image_metrics_report_normalized_intensity_statistics() -> None:
    image = np.array([[0, 64], [128, 255]], dtype=np.uint8)

    metrics = image_metrics(image, "global")
    normalized = image.astype(np.float64) / 255.0

    assert metrics["intensity_mean"] == pytest.approx(float(normalized.mean()))
    assert metrics["intensity_std"] == pytest.approx(float(normalized.std()))
    for percentile in (1, 5, 50, 95, 99):
        assert metrics[f"intensity_p{percentile:02d}"] == pytest.approx(
            float(np.percentile(normalized, percentile))
        )


def test_local_constant_at_maximum_has_no_bright_spots() -> None:
    image = np.full((32, 32), 255, dtype=np.uint8)

    assert image_metrics(image, "local")["bright_spot_count"] == 0


def test_summarize_distribution_aggregates_each_scalar_metric() -> None:
    images = [
        np.full((32, 32), 0, dtype=np.uint8),
        np.full((32, 32), 255, dtype=np.uint8),
    ]

    summary = summarize_distribution(images, "global")

    assert len(summary["rows"]) == 2
    assert summary["metrics"]["intensity_mean"] == pytest.approx(
        {"mean": 0.5, "std": 0.5, "p05": 0.05, "p50": 0.5, "p95": 0.95}
    )
    assert summary["intensity_cdf"].shape == (256,)
    assert summary["radial_log_power_mean"].ndim == 1
    assert np.isfinite(summary["radial_log_power_mean"]).all()
    assert set(summary["metrics"]) == set(summary["rows"][0])
    assert all(
        set(statistics) == {"mean", "std", "p05", "p50", "p95"}
        for statistics in summary["metrics"].values()
    )


def test_periodic_peak_ratio_detects_mid_frequency_stripes() -> None:
    coordinates = np.arange(64, dtype=np.float64)
    phase_x, phase_y = np.meshgrid(coordinates, coordinates)
    frequency = 4.0 * 2.0 * np.pi / 64.0
    stripes = 0.5 + (
        np.sin(frequency * phase_x)
        + np.sin(frequency * phase_y)
        + np.sin(frequency * (phase_x + phase_y))
        + np.sin(frequency * (phase_x - phase_y))
    ) / 8.0
    constant = np.full((64, 64), 0.5, dtype=np.float64)

    assert image_metrics(stripes, "global")["periodic_peak_ratio"] > 1.0
    assert image_metrics(constant, "global")["periodic_peak_ratio"] == 0.0


def test_compare_distributions_accepts_summaries_and_reports_expected_shifts() -> None:
    validation = summarize_distribution(
        [
            np.full((32, 32), 0, dtype=np.uint8),
            np.full((32, 32), 128, dtype=np.uint8),
            np.full((32, 32), 255, dtype=np.uint8),
        ],
        "global",
    )
    generated = summarize_distribution(
        [np.full((32, 32), 255, dtype=np.uint8)] * 3,
        "global",
    )

    comparison = compare_distributions(generated, validation)

    validation_means = np.array([0.0, 128.0 / 255.0, 1.0])
    expected_shift = (1.0 - np.median(validation_means)) / (
        np.percentile(validation_means, 75) - np.percentile(validation_means, 25)
    )
    assert comparison["intensity_cdf_l1"] > 0.0
    assert np.isfinite(comparison["radial_log_spectrum_mae"])
    assert comparison["intensity_mean_z_shift"] == pytest.approx(expected_shift)


def test_compare_identical_summaries_has_zero_distribution_distances() -> None:
    summary = summarize_distribution(
        [
            np.zeros((32, 32), dtype=np.uint8),
            np.eye(32, dtype=np.uint8) * 255,
        ],
        "global",
    )

    comparison = compare_distributions(summary, summary)

    assert comparison["intensity_cdf_l1"] == pytest.approx(0.0)
    assert comparison["radial_log_spectrum_mae"] == pytest.approx(0.0)
    assert all(value == pytest.approx(0.0) for value in comparison.values())


def test_intensity_cdf_l1_is_the_sum_of_absolute_bin_differences() -> None:
    black = summarize_distribution([np.zeros((32, 32), dtype=np.uint8)], "global")
    white = summarize_distribution(
        [np.full((32, 32), 255, dtype=np.uint8)], "global"
    )

    comparison = compare_distributions(black, white)

    assert comparison["intensity_cdf_l1"] == pytest.approx(255.0)


def test_non_finite_images_raise_value_error() -> None:
    image = np.zeros((32, 32), dtype=np.float64)
    image[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        image_metrics(image, "global")


def test_compare_distributions_rejects_non_finite_summary_values() -> None:
    summary = summarize_distribution([np.zeros((32, 32), dtype=np.uint8)], "global")
    invalid = dict(summary)
    invalid["intensity_cdf"] = summary["intensity_cdf"].copy()
    invalid["intensity_cdf"][0] = np.inf

    with pytest.raises(ValueError, match="finite"):
        compare_distributions(invalid, summary)


def test_compare_distributions_rejects_non_finite_aggregate_metrics() -> None:
    summary = summarize_distribution([np.zeros((32, 32), dtype=np.uint8)], "global")
    invalid = {
        **summary,
        "metrics": {
            **summary["metrics"],
            "intensity_mean": {
                **summary["metrics"]["intensity_mean"],
                "p50": np.nan,
            },
        },
    }

    with pytest.raises(ValueError, match="finite"):
        compare_distributions(invalid, summary)


def test_nearest_neighbor_screen_flags_exact_training_copy() -> None:
    train = [np.full((16, 16), value, np.uint8) for value in (20, 80, 140, 220)]
    validation = [np.full((16, 16), value, np.uint8) for value in (50, 110, 180)]
    generated = [train[2].copy(), np.full((16, 16), 170, np.uint8)]

    result = screen_nearest_neighbors(
        generated,
        validation,
        train,
        ["copy.png", "novel.png"],
        [f"train-{index}" for index in range(4)],
    )

    assert result["matches"][0]["training_name"] == "train-2"
    assert result["matches"][0]["distance"] == 0.0
    assert result["matches"][0]["suspicious"] is True
    assert result["baseline_percentile_01"] > 0.0


def test_nearest_neighbor_screen_reports_generated_near_duplicates() -> None:
    base = np.tile(np.arange(0, 180, 20, dtype=np.uint8), (8, 1))
    near = base.copy()
    near[:2, 4] = 45
    generated = [base, base.copy(), near]
    training = [
        np.zeros((8, 9), dtype=np.uint8),
        np.full((8, 9), 255, dtype=np.uint8),
    ]
    validation = [
        np.full((8, 9), 64, dtype=np.uint8),
        np.full((8, 9), 192, dtype=np.uint8),
    ]

    result = screen_nearest_neighbors(
        generated,
        validation,
        training,
        ["base.png", "copy.png", "near.png"],
        ["black.png", "white.png"],
    )

    assert result["generated_neighbors"][0] == {
        "generated_name": "base.png",
        "neighbor_name": "copy.png",
        "distance": 0.0,
    }
    assert {
        (pair["first_name"], pair["second_name"], pair["hamming_distance"])
        for pair in result["duplicate_pairs"]
    } == {
        ("base.png", "copy.png", 0),
        ("base.png", "near.png", 2),
        ("copy.png", "near.png", 2),
    }
    assert result["duplicate_pairs"][0]["exact"] is True
    json.dumps(result, allow_nan=False)


def test_nearest_neighbor_screen_prefers_exact_copy_over_single_pixel_change() -> None:
    query = np.full((256, 256), 30_000, dtype=np.uint16)
    changed = query.copy()
    changed[0, 0] += 1

    result = screen_nearest_neighbors(
        [query],
        [np.full((256, 256), 20_000, dtype=np.uint16)],
        [changed, query.copy()],
        ["query.png"],
        ["changed.png", "exact.png"],
    )

    assert result["matches"][0]["training_name"] == "exact.png"
    assert result["matches"][0]["distance"] == 0.0


def test_nearest_neighbor_screen_reports_exact_copy_source_on_feature_tie() -> None:
    exact = np.zeros((64, 64), dtype=np.uint8)
    feature_tie = exact.copy()
    exact[0, 0] = 255
    feature_tie[0, 1] = 255
    generated = [exact.copy()]

    result = screen_nearest_neighbors(
        generated,
        [np.full((64, 64), 128, dtype=np.uint8)],
        [feature_tie, exact.copy()],
        ["generated.png"],
        ["feature-tie.png", "exact.png"],
    )

    match = result["matches"][0]
    assert match["exact_training_match"] is True
    assert match["training_name"] == "exact.png"
    assert match["distance"] == 0.0


@pytest.mark.parametrize(
    (
        "generated",
        "validation",
        "training",
        "generated_names",
        "training_names",
        "message",
    ),
    [
        ([], [np.zeros((2, 2))], [np.zeros((2, 2))], [], ["train"], "generated"),
        ([np.zeros((2, 2))], [], [np.zeros((2, 2))], ["gen"], ["train"], "validation"),
        ([np.zeros((2, 2))], [np.zeros((2, 2))], [], ["gen"], [], "training"),
        (
            [np.zeros((2, 2))],
            [np.zeros((2, 2))],
            [np.zeros((2, 2))],
            [],
            ["train"],
            "generated_names",
        ),
        (
            [np.zeros((2, 2))],
            [np.zeros((2, 2))],
            [np.zeros((2, 2))],
            ["gen"],
            [],
            "training_names",
        ),
    ],
)
def test_nearest_neighbor_screen_rejects_invalid_collection_sizes(
    generated: list[np.ndarray],
    validation: list[np.ndarray],
    training: list[np.ndarray],
    generated_names: list[str],
    training_names: list[str],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        screen_nearest_neighbors(
            generated,
            validation,
            training,
            generated_names,
            training_names,
        )


def test_nearest_neighbor_screen_finds_exact_copy_in_second_training_chunk() -> None:
    query = np.full((16, 16), 123, dtype=np.uint8)
    training = [np.zeros((16, 16), dtype=np.uint8) for _ in range(256)]
    training.append(query.copy())

    result = screen_nearest_neighbors(
        [query],
        [np.full((16, 16), 200, dtype=np.uint8)],
        training,
        ["query.png"],
        [f"train-{index}" for index in range(257)],
    )

    assert result["matches"][0]["training_name"] == "train-256"
    assert result["matches"][0]["distance"] == 0.0


def test_nearest_neighbor_screen_flags_exact_copy_when_baseline_is_zero() -> None:
    train = [np.zeros((16, 16), dtype=np.uint8)]
    validation = [train[0].copy()]
    generated = [train[0].copy()]

    result = screen_nearest_neighbors(
        generated,
        validation,
        train,
        ["generated-copy.png"],
        ["train-zero.png"],
    )

    assert result["baseline_percentile_01"] == 0.0
    assert result["matches"][0]["distance"] == 0.0
    assert result["matches"][0]["suspicious"] is True
