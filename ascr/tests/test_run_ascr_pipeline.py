from pathlib import Path
import sys

import pytest

import run_ascr_pipeline
from dmgr_medical.ascr_pipeline import _load_carrier_projection_strengths


def test_load_config_expands_environment_paths(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DMGR_DATA_ROOT", "/tmp/dmgr-data")
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        """
generation:
  output_dir: ${DMGR_DATA_ROOT}/synthetic/ascr_main
  global_checkpoint: ${DMGR_DATA_ROOT}/samples/global.pt
""".strip()
        + "\n",
        encoding="utf-8",
    )

    config = run_ascr_pipeline.load_config(config_path)

    assert config["generation"]["output_dir"] == "/tmp/dmgr-data/synthetic/ascr_main"
    assert config["generation"]["global_checkpoint"] == "/tmp/dmgr-data/samples/global.pt"


def test_load_config_supports_small_relative_derived_configs(tmp_path: Path) -> None:
    (tmp_path / "base.yml").write_text(
        "generation:\n  count: 20\n  seed: 9101\n  nested:\n    keep: true\n",
        encoding="utf-8",
    )
    (tmp_path / "derived.yml").write_text(
        "extends: base.yml\ngeneration:\n  count: 66\n",
        encoding="utf-8",
    )

    generation = run_ascr_pipeline.load_config(tmp_path / "derived.yml")["generation"]

    assert generation == {
        "count": 66,
        "seed": 9101,
        "nested": {"keep": True},
    }


def test_load_config_rejects_inheritance_cycles(tmp_path: Path) -> None:
    (tmp_path / "a.yml").write_text("extends: b.yml\ngeneration: {}\n", encoding="utf-8")
    (tmp_path / "b.yml").write_text("extends: a.yml\ngeneration: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="inheritance cycle"):
        run_ascr_pipeline.load_config(tmp_path / "a.yml")


def test_generation_namespace_converts_controller_checkpoints_to_paths() -> None:
    namespace = run_ascr_pipeline._generation_namespace(
        {
            "global_checkpoint": "/tmp/global.pt",
            "ascr_strc_checkpoint": "/tmp/strc.pt",
            "ascr_tail_gradient_controller_checkpoint": "/tmp/tail.pt",
            "ascr_strc_guidance_scale": 0.0,
        }
    )

    assert namespace.ascr_strc_checkpoint == Path("/tmp/strc.pt")
    assert namespace.ascr_tail_gradient_controller_checkpoint == Path("/tmp/tail.pt")
    assert namespace.ascr_strc_guidance_scale == 0.0


def test_dry_run_reports_tail_gradient_controller_path(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "tail.yml"
    config_path.write_text(
        "generation:\n"
        "  output_dir: /tmp/output\n"
        "  ascr_tail_gradient_controller_checkpoint: /tmp/tail.pt\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys, "argv", ["run_ascr_pipeline.py", "--config", str(config_path), "--dry-run"]
    )

    run_ascr_pipeline.main()

    assert '"ascr_tail_gradient_controller_checkpoint": "/tmp/tail.pt"' in capsys.readouterr().out


def test_generation_namespace_flattens_canonical_carrier_projection() -> None:
    namespace = run_ascr_pipeline._generation_namespace(
        {
            "output_dir": "/tmp/output",
            "carrier_projection": {
                "enabled": True,
                "mode": "real_reference_conditional_distribution",
                "strengths": [0.05],
            },
        }
    )

    assert namespace.carrier_projection_enabled is True
    assert namespace.carrier_projection_mode == "real_reference_conditional_distribution"
    assert namespace.carrier_residual_strength == 0.05


def test_low_strength_pilot_configs_are_strictly_matched() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "confs"
    generation_005 = run_ascr_pipeline.load_config(
        config_dir / "ascr_strc_low_strength_pilot_s005.yml"
    )["generation"]
    generation_010 = run_ascr_pipeline.load_config(
        config_dir / "ascr_strc_low_strength_pilot_s010.yml"
    )["generation"]

    ignored = {"output_dir", "carrier_projection"}
    assert {
        key: (generation_005.get(key), generation_010.get(key))
        for key in generation_005.keys() | generation_010.keys()
        if key not in ignored and generation_005.get(key) != generation_010.get(key)
    } == {}
    assert generation_005["count"] == generation_010["count"] == 20
    assert generation_005["seed"] == generation_010["seed"] == 9101
    assert generation_005["carrier_projection"]["strengths"] == [0.05]
    assert generation_010["carrier_projection"]["strengths"] == [0.10]


def test_low_strength_full_configs_inherit_matched_locked_protocol() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "confs"
    generations = [
        run_ascr_pipeline.load_config(config_dir / name)["generation"]
        for name in (
            "ascr_strc_low_strength_full_s005.yml",
            "ascr_strc_low_strength_full_s010.yml",
        )
    ]
    ignored = {"output_dir", "carrier_projection"}
    assert {
        key: (generations[0].get(key), generations[1].get(key))
        for key in generations[0].keys() | generations[1].keys()
        if key not in ignored and generations[0].get(key) != generations[1].get(key)
    } == {}
    assert generations[0]["count"] == generations[1]["count"] == 66
    assert generations[0]["seed"] == generations[1]["seed"] == 9101


def test_run_pipeline_calls_generation_and_composite_evaluation(
    tmp_path: Path, monkeypatch
) -> None:
    calls: dict[str, object] = {}

    def fake_generation(namespace):
        calls["generation_namespace"] = namespace
        manifest = tmp_path / "synthetic" / "manifest.csv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("sample_id\nexample\n", encoding="utf-8")
        return {"manifest": str(manifest), "mode": "trajectory_x0_ascr_score_rect"}

    def fake_composite(**kwargs):
        calls["composite_kwargs"] = kwargs
        return {"mode": "trajectory_x0_ascr_score_rect", "sample_count": 1}

    monkeypatch.setattr(run_ascr_pipeline, "run_ascr_generation", fake_generation)
    monkeypatch.setattr(run_ascr_pipeline, "evaluate_composites", fake_composite)

    config = {
        "generation": {
            "global_checkpoint": "/tmp/global.pt",
            "local_checkpoint": "/tmp/local.pt",
            "background_dir": "/tmp/backgrounds",
            "local_dir": "/tmp/locals",
            "background_manifest": "/tmp/background_manifest.csv",
            "local_manifest": "/tmp/local_manifest.csv",
            "output_dir": "/tmp/output",
            "count": 16,
            "batch_size": 2,
            "seed": 7,
            "device": "cpu",
            "injection_mode": "ascr_score_rect",
            "lambda_schedule": "power",
            "lambda_min": 0.3,
            "lambda_max": 1.0,
            "lambda_power": 0.7,
            "lambda_switch_frac": 0.7,
            "ring_width": 2,
            "ring_alpha": 0.5,
            "anatomy_gate_gamma": 0.0,
            "anatomy_complexity_window": 9,
            "anatomy_complexity_tissue_mask": 1,
            "ascr_step_size": 0.25,
            "ascr_hf_weight": 0.5,
            "ascr_sparse_boost": 1.0,
            "ascr_dc_weight": 1.0,
            "tissue_threshold": 5,
            "min_tissue_fraction": 0.7,
            "max_location_attempts": 500,
            "alpha_dilate": 4,
            "alpha_blur_sigma": 2.0,
            "overwrite": True,
        },
        "evaluation": {
            "composite_quality": {
                "reference_manifest": "/tmp/reference_manifest.csv",
                "output_dir": "/tmp/report",
            }
        },
    }

    result = run_ascr_pipeline.run_pipeline(config)

    namespace = calls["generation_namespace"]
    assert namespace.output_dir == Path("/tmp/output")
    assert namespace.global_checkpoint == Path("/tmp/global.pt")
    assert namespace.local_manifest == Path("/tmp/local_manifest.csv")

    kwargs = calls["composite_kwargs"]
    assert kwargs["manifest"] == Path(tmp_path / "synthetic" / "manifest.csv")
    assert kwargs["output_dir"] == Path("/tmp/report")
    assert kwargs["reference_manifest"] == Path("/tmp/reference_manifest.csv")
    assert result["generation"]["manifest"] == str(tmp_path / "synthetic" / "manifest.csv")
    assert result["composite_quality"]["mode"] == "trajectory_x0_ascr_score_rect"


def test_transition_state_config_is_fixed_and_detector_free() -> None:
    config_path = Path(__file__).parents[1] / "confs" / "ascr_transition_state_v1.yml"
    generation = run_ascr_pipeline.load_config(config_path)["generation"]
    assert generation["ascr_residual_transition_mode"] == "margin_repaired_smootherstep_v1"
    assert generation["ascr_residual_transition_margin"] == 3.0
    assert generation["ascr_strc_export_features"] is False
    assert generation.get("ascr_strc_guidance_scale", 0.0) == 0.0


def test_transition_state_v2_config_is_fixed_and_uses_locked_strengths() -> None:
    config_path = Path(__file__).parents[1] / "confs" / "ascr_transition_state_v2.yml"
    generation = run_ascr_pipeline.load_config(config_path)["generation"]
    assert generation["ascr_residual_transition_mode"] == "trajectory_x0_smootherstep_v2"
    assert generation["ascr_residual_transition_margin"] == 3.0
    assert generation["ascr_strc_export_features"] is False
    assert generation["ascr_strc_guidance_scale"] == 0.0
    assert generation["ascr_tail_gradient_weight"] == 0.0
    assert generation["ascr_tail_gradient_projection_step"] == 0.0
    assert generation["carrier_projection"]["strength_manifest"].endswith(
        "ascr-real-reference-distribution-v3/manifest/manifest.csv"
    )


def test_transition_state_v3_config_is_fixed_and_controller_free() -> None:
    config_path = Path(__file__).parents[1] / "confs" / "ascr_transition_state_v3.yml"
    generation = run_ascr_pipeline.load_config(config_path)["generation"]
    assert generation["ascr_residual_transition_mode"] == "trajectory_residual_extension_v3"
    assert generation["ascr_residual_transition_margin"] == 3.0
    assert generation["ascr_strc_export_features"] is False
    assert generation["ascr_strc_guidance_scale"] == 0.0
    assert generation["ascr_tail_gradient_weight"] == 0.0
    assert generation["ascr_tail_gradient_projection_step"] == 0.0


def test_transition_state_v4_config_is_fixed_harmonic_extension() -> None:
    config_path = Path(__file__).parents[1] / "confs" / "ascr_transition_state_v4.yml"
    generation = run_ascr_pipeline.load_config(config_path)["generation"]
    assert generation["ascr_residual_transition_mode"] == "trajectory_harmonic_extension_v4"
    assert generation["ascr_residual_transition_margin"] == 3.0
    assert generation["ascr_strc_export_features"] is False
    assert generation["ascr_strc_guidance_scale"] == 0.0
    assert generation["ascr_tail_gradient_weight"] == 0.0
    assert generation["ascr_tail_gradient_projection_step"] == 0.0


def test_transition_state_v5_config_is_fixed_harmonic_quintic() -> None:
    config_path = Path(__file__).parents[1] / "confs" / "ascr_transition_state_v5.yml"
    generation = run_ascr_pipeline.load_config(config_path)["generation"]
    assert generation["ascr_residual_transition_mode"] == "trajectory_harmonic_quintic_v5"
    assert generation["ascr_residual_transition_margin"] == 3.0
    assert generation["ascr_strc_export_features"] is False
    assert generation["ascr_strc_guidance_scale"] == 0.0
    assert generation["ascr_tail_gradient_weight"] == 0.0


def test_carrier_strength_lookup_rejects_missing_and_duplicate_ids(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.csv"
    missing.write_text(
        "sample_id,ascr_carrier_residual_strength\na,0.1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing sample IDs"):
        _load_carrier_projection_strengths(missing, sample_ids=["a", "b"])

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(
        "sample_id,ascr_carrier_residual_strength\na,0.1\na,0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate sample IDs"):
        _load_carrier_projection_strengths(duplicate, sample_ids=["a"])
