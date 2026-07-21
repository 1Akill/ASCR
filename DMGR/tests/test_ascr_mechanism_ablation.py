from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from dmgr_medical import ascr
from dmgr_medical.ascr_pipeline import _prepare_locked_records, run
from dmgr_medical.evaluation.mechanism_audit import (
    _pixel_edge_perimeter,
    audit,
    sample_metrics,
)


class _OneStepDiffusion:
    num_timesteps = 1

    def q_sample(self, x, t, noise):
        return x + noise

    def p_mean_variance(self, model, sample, t, clip_denoised, model_kwargs):
        return {
            "pred_xstart": model(sample),
            "log_variance": torch.zeros_like(sample),
        }

    def q_posterior_mean_variance(self, x_start, x_t, t):
        return x_start, None, None


class _ZeroModel(torch.nn.Module):
    def forward(self, value, *args, **kwargs):
        return torch.zeros_like(value)


def _save(path: Path, array: np.ndarray) -> str:
    Image.fromarray(array.astype(np.uint8)).save(path)
    return str(path)


def _pair_fixture(tmp_path: Path) -> Path:
    background = np.arange(64, dtype=np.uint8).reshape(8, 8) + 30
    local = np.full((4, 4), 180, dtype=np.uint8)
    lesion_crop = np.zeros((4, 4), dtype=np.uint8)
    lesion_crop[1:3, 1:3] = 255
    support_crop = np.zeros((4, 4), dtype=np.uint8)
    support_crop[0:4, 0:4] = 255
    lesion = np.zeros((8, 8), dtype=np.uint8)
    support = np.zeros((8, 8), dtype=np.uint8)
    alpha = np.zeros((8, 8), dtype=np.uint8)
    lesion[2:6, 2:6] = lesion_crop
    support[2:6, 2:6] = support_crop
    alpha[2:6, 2:6] = support_crop
    row = {
        "sample_id": "locked_0",
        "background_path": _save(tmp_path / "background.png", background),
        "local_path": _save(tmp_path / "local.png", local),
        "mask_path": _save(tmp_path / "mask.png", lesion),
        "support_mask_path": _save(tmp_path / "support.png", support),
        "alpha_mask_path": _save(tmp_path / "alpha.png", alpha),
        "top": 2, "left": 2, "patch_size": 4,
    }
    path = tmp_path / "pair.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    return path


def test_local_x0_blend_does_not_call_gradient_rectification(monkeypatch):
    monkeypatch.setattr(
        ascr,
        "_ascr_score_rectify",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("called")),
    )
    output = ascr._rectified_ddpm_batch(
        global_model=_ZeroModel(), local_model=_ZeroModel(),
        global_diffusion=_OneStepDiffusion(), local_diffusion=_OneStepDiffusion(),
        backgrounds=torch.zeros(1, 1, 4, 4),
        locals_x0=torch.zeros(1, 1, 2, 2),
        core_crops=torch.ones(1, 1, 2, 2),
        ring_crops=torch.zeros(1, 1, 2, 2),
        anatomy_rho_crops=torch.zeros(1, 1, 2, 2),
        support_canvases=torch.ones(1, 1, 4, 4), top_left=[(1, 1)],
        seed=1, anatomy_gate_gamma=0.0, ring_alpha=0.0,
        lambda_min=1.0, lambda_max=1.0, lambda_power=1.0,
        lambda_schedule="linear", lambda_switch_frac=0.5,
        ascr_step_size=0.1, ascr_hf_weight=0.0,
        ascr_sparse_boost=0.0, ascr_dc_weight=0.0,
        coupling_mode="local_x0_blend",
    )
    assert output.shape == (1, 1, 4, 4)


def test_local_repaint_restores_outside_support_exactly():
    background = torch.linspace(-1, 1, 16).reshape(1, 1, 4, 4)
    support = torch.zeros_like(background)
    support[:, :, 1:3, 1:3] = 1
    output = ascr._local_repaint_batch(
        local_model=_ZeroModel(), local_diffusion=_OneStepDiffusion(),
        background_crops=background, support_masks=support, seed=2,
    )
    outside = support == 0
    assert torch.equal(output[outside], background[outside])


def test_rectification_trace_does_not_change_output():
    global_crop = torch.zeros(1, 1, 8, 8)
    local = torch.zeros_like(global_crop)
    local[:, :, 3:5, 3:5] = 0.8
    mask = torch.zeros_like(global_crop)
    mask[:, :, 2:6, 2:6] = 1.0
    kwargs = dict(
        step_size=0.04, hf_weight=0.2, sparse_boost=1.0, dc_weight=3.0,
        x0_target_weight=1.0, calibrated_x0_weight=1.0,
        contrast_weight=4.0, contrast_target=0.28, count_weight=0.1,
    )
    expected = ascr._ascr_score_rectify(global_crop, local, mask, mask, **kwargs)
    diagnostics = {}
    traced = ascr._ascr_score_rectify(
        global_crop, local, mask, mask, diagnostics=diagnostics, **kwargs
    )
    assert torch.equal(expected, traced)
    assert diagnostics["update_abs_mean"] == pytest.approx(0.04)
    assert "grad_abs_mean_contrast" in diagnostics
    assert "cos_calibrated_x0__contrast" in diagnostics


def test_late_linear_decay_reduces_rectification_step_toward_zero():
    values = [
        ascr._rectification_step_size(
            0.4, step, 1000, schedule="late_linear_decay", lambda_switch_frac=0.8
        )
        for step in (199, 100, 0)
    ]
    assert values[0] == pytest.approx(0.4)
    assert values[0] > values[1] > values[2] > 0.0
    assert ascr._rectification_step_size(
        0.4, 0, 1000, schedule="constant", lambda_switch_frac=0.8
    ) == pytest.approx(0.4)


def test_locked_records_preserve_sources_and_coordinates(tmp_path):
    manifest = _pair_fixture(tmp_path)
    records = _prepare_locked_records(
        pair_manifest=manifest, count=1, anatomy_complexity_window=3,
        anatomy_complexity_tissue_mask=True,
    )
    assert records[0]["sample_id"] == "locked_0"
    assert (records[0]["top"], records[0]["left"]) == (2, 2)
    assert records[0]["background_path"] == tmp_path / "background.png"
    assert records[0]["local_path"] == tmp_path / "local.png"


def test_local_posthoc_changes_nothing_outside_support(tmp_path):
    pair = _pair_fixture(tmp_path)
    protocol = yaml.safe_load(
        (Path(__file__).parents[1] / "confs/ascr_mechanism_ablation_v1.yml").read_text()
    )
    values = dict(protocol["generation"])
    for key in (
        "global_checkpoint", "local_checkpoint", "background_dir", "local_dir",
        "background_manifest", "local_manifest", "pair_manifest", "output_dir",
    ):
        if key in values:
            values[key] = Path(values[key])
    values.update(
        pair_manifest=pair, count=1, batch_size=1, injection_mode="local_posthoc",
        output_dir=tmp_path / "generated", overwrite=False, device="cpu",
    )
    result = run(argparse.Namespace(**values))
    row = pd.read_csv(result["manifest"]).iloc[0]
    metrics = sample_metrics(row, Path(result["manifest"]))
    assert metrics["outside_support_max_abs"] == 0.0


def test_audit_rejects_pair_lock_mismatch(tmp_path):
    pair = _pair_fixture(tmp_path)
    changed = pd.read_csv(pair)
    changed.loc[0, "left"] = 3
    changed_path = tmp_path / "changed.csv"
    changed.to_csv(changed_path, index=False)
    with pytest.raises(ValueError, match="pair.*lock"):
        audit(
            {"changed": changed_path}, pair, pair, tmp_path / "audit", limit=1
        )


def test_protocol_is_validation_only_and_has_no_forbidden_input_paths():
    path = Path(__file__).parents[1] / "confs/ascr_mechanism_ablation_v1.yml"
    protocol = yaml.safe_load(path.read_text())
    assert protocol["evaluation_scope"] == "validation_only"
    assert protocol["evaluation"]["fp_targets"] == [0.25, 0.5, 1.0, 2.0, 4.0]
    input_paths = "\n".join(
        str(value).lower()
        for key, value in protocol["inputs"].items()
        if not key.endswith("sha256")
    )
    assert "real-256-test" not in input_paths
    assert "cbis_frozen_test" not in input_paths
    assert "inbreast" not in input_paths


def test_pixel_edge_perimeter_is_defined_for_single_pixel_component():
    component = np.zeros((3, 3), dtype=np.uint8)
    component[1, 1] = 1
    assert _pixel_edge_perimeter(component) == 4.0
