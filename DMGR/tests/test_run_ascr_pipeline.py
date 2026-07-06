from pathlib import Path

import run_ascr_pipeline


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
