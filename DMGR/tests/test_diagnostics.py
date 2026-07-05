import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dmgr_medical.diagnostics import (
    build_gpu_comparison_commands,
    compare_local_morphology,
    diagnose_local_patches,
    extract_bright_components,
    summarize_training_log,
)


def _write_patch(path: Path, value: int, bright: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((16, 16), value, dtype=np.uint8)
    if bright:
        image[7:9, 7:9] = 255
    Image.fromarray(image, mode="L").save(path)


def test_diagnose_local_patches_summarizes_train_and_val(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    for split, values in {"train": [40, 80, 120], "val": [60, 100]}.items():
        for index, value in enumerate(values):
            path = tmp_path / "patches" / "local" / split / f"{index}.png"
            _write_patch(path, value, bright=index % 2 == 0)
            rows.append({"kind": "local", "split": split, "image_path": str(path)})
    manifest = tmp_path / "patch_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    result = diagnose_local_patches(
        manifest,
        tmp_path / "report",
        max_per_split=2,
        seed=123,
    )

    assert result["kind"] == "local_patch_diagnostics"
    assert result["splits"]["train"]["sample_count"] == 2
    assert result["splits"]["val"]["sample_count"] == 2
    assert "bright_spot_count" in result["splits"]["train"]["metrics"]
    assert (tmp_path / "report" / "local_patch_diagnostics.json").is_file()
    assert (tmp_path / "report" / "local_patch_grid_train.png").is_file()
    assert (tmp_path / "report" / "local_patch_grid_val.png").is_file()
    json.dumps(result, allow_nan=False)


def test_summarize_training_log_reports_loss_trend(tmp_path: Path) -> None:
    log = tmp_path / "metrics.jsonl"
    rows = [
        {"step": 1, "train_loss": 1.0},
        {"step": 50, "train_loss": 0.5},
        {"step": 100, "train_loss": 0.25, "val_loss": 0.4},
        {"step": 150, "train_loss": 0.2},
        {"step": 200, "train_loss": 0.1, "val_loss": 0.2},
    ]
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    summary = summarize_training_log(log, branch="local")

    assert summary["branch"] == "local"
    assert summary["steps"] == {"first": 1, "last": 200, "count": 5}
    assert summary["train_loss"]["first"] == 1.0
    assert summary["train_loss"]["last"] == 0.1
    assert summary["train_loss"]["last_over_first"] == pytest.approx(0.1)
    assert summary["val_loss"]["count"] == 2
    assert summary["val_loss"]["best_step"] == 200


def test_build_gpu_comparison_commands_lists_ddpm_and_ddim() -> None:
    commands = build_gpu_comparison_commands(
        checkpoint=Path("/ckpt.pt"),
        output_root=Path("/out"),
        branch="local",
        num_samples=64,
        batch_size=16,
        seed=4301,
    )

    assert "ddim100" in commands
    assert "ddpm1000" in commands
    assert "--sampler ddim" in commands["ddim100"]
    assert "--ddim-steps 100" in commands["ddim100"]
    assert "--sampler ddpm" in commands["ddpm1000"]
    assert "--num-samples 64" in commands["ddpm1000"]



def test_extract_bright_components_reports_shape_contrast_and_edge() -> None:
    image = np.full((32, 32), 40, dtype=np.uint8)
    image[14:17, 15:18] = 220

    components = extract_bright_components(image)

    assert len(components) == 1
    component = components[0]
    assert component["area"] == 9
    assert component["equivalent_diameter"] == pytest.approx(3.385, rel=1e-3)
    assert 0.6 <= component["circularity"] <= 1.1
    assert component["peak_intensity"] == pytest.approx(220 / 255)
    assert component["local_contrast"] > 0.6
    assert component["edge_gradient"] > 0.0


def test_compare_local_morphology_writes_report_and_flags_large_blobs(
    tmp_path: Path,
) -> None:
    real_dir = tmp_path / "real"
    gen_dir = tmp_path / "generated"
    rows = []
    for index in range(4):
        real_path = real_dir / f"real_{index}.png"
        _write_patch(real_path, 45, bright=True)
        rows.append({"kind": "local", "split": "val", "image_path": str(real_path)})
        image = np.full((16, 16), 45, dtype=np.uint8)
        image[4:12, 4:12] = 245
        gen_path = gen_dir / "samples" / f"sample_{index:05d}.png"
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image, mode="L").save(gen_path)
    manifest = tmp_path / "patch_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    result = compare_local_morphology(
        manifest=manifest,
        generated_samples=gen_dir / "samples",
        output_dir=tmp_path / "morphology",
        max_real=4,
        max_generated=4,
        seed=1,
    )

    assert result["real"]["image_count"] == 4
    assert result["generated"]["image_count"] == 4
    assert result["generated_vs_real"]["largest_area_ratio"] > 1.0
    assert result["flags"]["large_blob_count"] >= 1
    assert (tmp_path / "morphology" / "morphology_report.md").is_file()
    assert (tmp_path / "morphology" / "morphology_metrics.json").is_file()
    assert (tmp_path / "morphology" / "suspicious_generated_blobs.png").is_file()
    json.dumps(result, allow_nan=False)
