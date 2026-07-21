from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from scripts.run_ascr_rectification_diagnosis import (
    confirmation_selection,
    summarize_trace,
    training_command,
)


def _protocols():
    root = Path(__file__).parents[1]
    diagnosis = yaml.safe_load(
        (root / "confs/ascr_rectification_diagnosis_v1.yml").read_text()
    )
    base = yaml.safe_load(
        (root / "confs/ascr_mechanism_ablation_v1.yml").read_text()
    )
    return diagnosis, base


def test_trust_region_protocol_is_validation_only_and_keeps_repaired_control():
    root = Path(__file__).parents[1]
    protocol = yaml.safe_load(
        (root / "confs/ascr_rectification_trust_region_v1.yml").read_text()
    )

    assert protocol["evaluation_scope"] == "validation_only"
    candidates = protocol["screen"]["candidates"]
    assert set(candidates) == {
        "rect_step_020", "rect_trust_cap_v1", "rect_trust_conf_v1",
        "rect_trust_cap_v2", "rect_trust_conf_v2",
        "rect_trust_cap_v3", "rect_trust_conf_v3",
    }
    assert candidates["rect_step_020"]["ascr_trust_region_enabled"] is False
    assert candidates["rect_trust_cap_v1"]["ascr_trust_region_enabled"] is True
    assert (
        candidates["rect_trust_conf_v1"]["ascr_confidence_schedule"]
        == "late_cosine"
    )


def test_missing_component_protocol_keeps_global_topk_and_uses_formal_budget():
    root = Path(__file__).resolve().parents[1]
    protocol = yaml.safe_load(
        (root / "confs/ascr_missing_component_hinge_v1.yml").read_text()
    )

    assert protocol["evaluation_scope"] == "validation_only"
    assert protocol["diagnostic_downstream"]["steps"] == 800
    candidates = protocol["screen"]["candidates"]
    assert candidates["rect_step_020"]["ascr_missing_component_weight"] == 0.0
    assert candidates["rect_missing_component_060"]["ascr_componentwise_topk"] is False
    assert candidates["rect_missing_component_060"]["ascr_missing_component_floor"] == 0.60
    assert candidates["rect_missing_component_080"]["ascr_missing_component_floor"] == 0.80


def test_mean_floor_protocol_changes_only_locked_scale_family():
    root = Path(__file__).parents[1]
    protocol = yaml.safe_load(
        (
            root / "confs/ascr_rectification_trust_region_mean_floor_v1.yml"
        ).read_text()
    )
    candidates = protocol["screen"]["candidates"]

    assert protocol["evaluation_scope"] == "validation_only"
    assert set(candidates) == {
        "rect_step_020",
        "rect_trust_meanfloor_cap",
        "rect_trust_meanfloor_conf",
    }
    assert (
        candidates["rect_trust_meanfloor_cap"]["ascr_trust_region_scale_mode"]
        == "mean_floor"
    )
    assert (
        candidates["rect_trust_meanfloor_conf"]["ascr_confidence_schedule"]
        == "late_cosine"
    )


def test_diagnosis_protocol_is_validation_only():
    diagnosis, _ = _protocols()
    assert diagnosis["evaluation_scope"] == "validation_only"
    assert diagnosis["trace"]["timesteps"] == [199, 150, 100, 50, 10, 0]
    assert set(diagnosis["screen"]["candidates"]) == {
        "rect_step_004", "rect_step_010", "rect_step_020",
        "rect_step_001", "rect_decay_004",
        "rect_texture_only",
    }


def test_trace_summary_writes_gradient_and_conflict_outputs(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "timestep": 100, "guide_factor": 1.5,
                "effective_step_size": 0.4, "raw_grad_abs_mean": 0.01,
                "update_abs_mean": 0.6, "update_abs_max": 1.0,
                "preclip_fraction": 0.2, "grad_abs_mean_contrast": 0.4,
                "grad_abs_mean_dc": 0.2, "cos_contrast__dc": -0.8,
            },
            {
                "timestep": 100, "guide_factor": 1.5,
                "effective_step_size": 0.4, "raw_grad_abs_mean": 0.02,
                "update_abs_mean": 0.6, "update_abs_max": 1.2,
                "preclip_fraction": 0.3, "grad_abs_mean_contrast": 0.5,
                "grad_abs_mean_dc": 0.1, "cos_contrast__dc": -0.6,
            },
        ]
    )
    source = tmp_path / "trace.csv"
    frame.to_csv(source, index=False)
    summarize_trace(source, tmp_path / "summary")
    assert (tmp_path / "summary/component_gradient_summary.csv").is_file()
    conflicts = pd.read_csv(tmp_path / "summary/gradient_cosine_summary.csv")
    assert conflicts.iloc[0]["negative_fraction"] == 1.0


def test_trace_summary_includes_optional_trust_region_diagnostics(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "timestep": 100, "guide_factor": 1.5,
                "effective_step_size": 0.2, "raw_grad_abs_mean": 0.01,
                "update_abs_mean": 0.1, "update_abs_max": 0.2,
                "preclip_fraction": 0.0, "grad_abs_mean_dc": 0.2,
                "robust_grad_scale": 0.05, "scheduled_time_confidence": 0.5,
                "agreement_cosine": 0.2, "agreement_confidence": 0.4,
                "total_confidence": 0.2, "mean_cap_scale": 0.8,
                "pre_cap_update_abs_mean": 0.3,
                "pre_cap_update_abs_max": 0.6,
            }
        ]
    )
    source = tmp_path / "trace.csv"
    frame.to_csv(source, index=False)
    summarize_trace(source, tmp_path / "summary")

    summary = pd.read_csv(
        tmp_path / "summary/update_scale_summary.csv", header=[0, 1], index_col=0
    )
    assert ("total_confidence", "mean") in summary.columns


def test_training_command_uses_only_quality_gate_survivors(tmp_path):
    diagnosis, base = _protocols()
    gate = tmp_path / "audit"
    gate.mkdir()
    (gate / "quality_gate.json").write_text(
        json.dumps({"passed_candidates": ["rect_step_004"]})
    )
    command = training_command(diagnosis, base, tmp_path, "cuda", 2)
    joined = " ".join(command)
    assert "--steps 200" in joined
    assert "rect_step_004=" in joined
    assert "rect_step_001=" not in joined
    assert "global_local_no_grad=" in joined


def test_confirmation_selection_locks_candidate_and_references(tmp_path):
    root = Path(__file__).parents[1]
    diagnosis = yaml.safe_load(
        (
            root / "confs/ascr_rectification_trust_region_mean_floor_v1.yml"
        ).read_text()
    )
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "quality_gate.json").write_text(
        json.dumps(
            {
                "passed_candidates": [
                    "rect_step_020", "rect_trust_meanfloor_cap",
                    "rect_trust_meanfloor_conf",
                ]
            }
        )
    )

    candidate, references = confirmation_selection(diagnosis, tmp_path)

    assert candidate == "rect_trust_meanfloor_cap"
    assert references == ["rect_step_020", "global_local_no_grad"]
