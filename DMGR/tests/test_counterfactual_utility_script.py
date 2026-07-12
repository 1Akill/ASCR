from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dmgr_medical.evaluation.froc import SmallPatchCNN
from scripts.score_counterfactual_utility import main


def _write_gray(path: Path, value: int) -> None:
    Image.fromarray(np.full((32, 32), value, dtype=np.uint8), mode="L").save(path)


def test_utility_script_writes_scores_and_selected_manifest(tmp_path: Path, monkeypatch) -> None:
    plus = tmp_path / "plus.png"
    minus = tmp_path / "minus.png"
    mask = tmp_path / "mask.png"
    support = tmp_path / "support.png"
    _write_gray(plus, 160)
    _write_gray(minus, 100)
    mask_array = np.zeros((32, 32), dtype=np.uint8)
    mask_array[:8, :8] = 255
    Image.fromarray(mask_array, mode="L").save(mask)
    support_array = np.zeros((32, 32), dtype=np.uint8)
    support_array[:16, :32] = 255
    Image.fromarray(support_array, mode="L").save(support)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "sample_id": "sample-1",
                "patient_id": "patient-1",
                "fold": "fold0",
                "image_path": str(plus),
                "background_path": str(minus),
                "mask_path": str(mask),
                "support_mask_path": str(support),
                "assessment": "4",
                "pathology": "MALIGNANT",
            }
        ]
    ).to_csv(manifest, index=False)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model_state_dict": SmallPatchCNN().state_dict()}, checkpoint)
    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        "sys.argv",
        [
            "score_counterfactual_utility.py",
            "--manifest",
            str(manifest),
            "--fold-column",
            "fold",
            "--checkpoint",
            f"fold0={checkpoint}",
            "--output-dir",
            str(output_dir),
            "--crop-size",
            "16",
            "--stride",
            "16",
            "--device",
            "cpu",
        ],
    )

    main()

    scores = pd.read_csv(output_dir / "cf_froc_utility.csv")
    selected = pd.read_csv(output_dir / "ascr_v3d_cf_selected_manifest.csv")
    assert set(
        [
            "fold",
            "lesion_margin",
            "ring_drift",
            "background_drift",
            "far_background_drift",
            "utility",
            "selected",
        ]
    ) <= set(scores.columns)
    assert len(scores) == len(selected) == 1
    assert bool(selected.loc[0, "selected"])


def test_utility_script_marks_seed_ensemble_output_as_exploratory(tmp_path: Path, monkeypatch) -> None:
    plus = tmp_path / "plus.png"
    minus = tmp_path / "minus.png"
    mask = tmp_path / "mask.png"
    support = tmp_path / "support.png"
    _write_gray(plus, 160)
    _write_gray(minus, 100)
    mask_array = np.zeros((32, 32), dtype=np.uint8)
    mask_array[:8, :8] = 255
    Image.fromarray(mask_array, mode="L").save(mask)
    support_array = np.zeros((32, 32), dtype=np.uint8)
    support_array[:16, :32] = 255
    Image.fromarray(support_array, mode="L").save(support)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [{"sample_id": "sample-1", "patient_id": "patient-1", "image_path": str(plus),
          "background_path": str(minus), "mask_path": str(mask), "support_mask_path": str(support),
          "assessment": "4", "pathology": "MALIGNANT"}]
    ).to_csv(manifest, index=False)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model_state_dict": SmallPatchCNN().state_dict()}, checkpoint)
    output_dir = tmp_path / "output"
    monkeypatch.setattr("sys.argv", [
        "score_counterfactual_utility.py", "--manifest", str(manifest),
        "--ensemble-checkpoint", str(checkpoint), "--output-dir", str(output_dir),
        "--crop-size", "16", "--stride", "16", "--device", "cpu",
    ])

    main()

    scores = pd.read_csv(output_dir / "cf_froc_utility.csv")
    assert scores.loc[0, "scoring_protocol"] == "seed_ensemble_exploratory"
