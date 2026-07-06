import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.evaluation.composites import evaluate_composites


def _write_gray(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(value.astype(np.uint8), mode="L").save(path)


def test_evaluate_composites_writes_assessment_strata(tmp_path: Path) -> None:
    rows = []
    for index, assessment in enumerate(("4", "2")):
        background = np.full((16, 16), 90, dtype=np.uint8)
        image = background.copy()
        mask = np.zeros((16, 16), dtype=np.uint8)
        support = np.zeros((16, 16), dtype=np.uint8)
        mask[6:9, 6:9] = 255
        support[5:10, 5:10] = 255
        image[mask > 0] = 220
        image_path = tmp_path / f"image_{index}.png"
        background_path = tmp_path / f"background_{index}.png"
        mask_path = tmp_path / f"mask_{index}.png"
        support_path = tmp_path / f"support_{index}.png"
        _write_gray(image_path, image)
        _write_gray(background_path, background)
        _write_gray(mask_path, mask)
        _write_gray(support_path, support)
        rows.append(
            {
                "sample_id": f"s{index}",
                "mode": "trajectory_x0_ascr_score_rect",
                "image_path": str(image_path),
                "background_path": str(background_path),
                "mask_path": str(mask_path),
                "support_mask_path": str(support_path),
                "assessment": assessment,
                "pathology": "MALIGNANT" if assessment == "4" else "BENIGN",
            }
        )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    result = evaluate_composites(
        manifest=manifest,
        output_dir=tmp_path / "report",
        reference_manifest=None,
        reference_kind="global",
        train_split="train",
        val_split="val",
        tissue_threshold=5,
        boundary_width=1,
    )

    assert result["stratified_metrics"]["assessment"]["4"]["count"] == 1
    assert (tmp_path / "report" / "metrics_by_assessment.csv").is_file()
    saved = json.loads((tmp_path / "report" / "metrics.json").read_text())
    assert saved["stratified_metrics"]["assessment"]["4"]["count"] == 1
    report = (tmp_path / "report" / "report.md").read_text()
    assert "Assessment-Stratified Metrics" in report
    assert "| 4 | 1 |" in report


def test_ascr_config_dry_run_expands_ascr_only_sampling_command() -> None:
    repo = Path(__file__).parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_rectification_config.py",
            "--config",
            "confs/cbis_ascr.yml",
            "--dry-run",
        ],
        cwd=repo,
        env={**os.environ, "DMGR_DATA_ROOT": "/tmp/dmgr-data"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "sample_global_local_rectified.py" in result.stdout
    assert "--injection-mode ascr_score_rect" in result.stdout
    assert "--output-dir /tmp/dmgr-data/synthetic/ascr_main" in result.stdout
    assert "--legacy-blend" not in result.stdout
    assert "--final-cleanup" not in result.stdout
    assert "--posterior-cleanup" not in result.stdout
    assert "--calc-specific-mode" not in result.stdout
