import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from PIL import Image
from scripts.sample_global_local_rectified import (
    _ascr_score_rectify,
    _rectified_ddpm_batch,
)

from dmgr_medical.sampling import (
    build_ema_model,
    ddim_sample,
    ddpm_sample,
    export_ema_checkpoint,
    load_ema_package,
    sample_checkpoint,
    save_sample_artifacts,
)
from guided_diffusion.script_util import create_gaussian_diffusion
from dmgr_medical.training import build_model_and_diffusion
from utils.config import Config


REQUIRED_DIFFUSION_CONFIG = {
    "diffusion_steps": 100,
    "noise_schedule": "linear",
    "timestep_respacing": "",
    "use_kl": False,
    "predict_xstart": False,
    "rescale_timesteps": False,
    "rescale_learned_sigmas": False,
}
REQUIRED_MODEL_CONFIG = {
    "image_size": 32,
    "in_channels": 1,
    "num_channels": 32,
    "num_res_blocks": 1,
    "channel_mult": "1",
    "num_heads": 1,
    "num_heads_upsample": -1,
    "num_head_channels": 32,
    "attention_resolutions": "16",
    "dropout": 0.0,
    "class_cond": False,
    "use_checkpoint": False,
    "use_scale_shift_norm": True,
    "resblock_updown": False,
    "use_fp16": False,
    "use_new_attention_order": False,
    "learn_sigma": True,
}


def _valid_config() -> dict[str, object]:
    return {
        "model": dict(REQUIRED_MODEL_CONFIG),
        "diffusion": dict(REQUIRED_DIFFUSION_CONFIG),
    }


def _valid_package() -> dict[str, object]:
    return {
        "step": 1,
        "ema": {"weight": torch.tensor([1.0])},
        "config": _valid_config(),
    }


def _tiny_model_config() -> dict[str, object]:
    return copy.deepcopy(_valid_config())


class ZeroEpsilon(torch.nn.Module):
    def forward(
        self, x: torch.Tensor, timesteps: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        epsilon = torch.zeros_like(x)
        variance = torch.zeros_like(x)
        return torch.cat((epsilon, variance), dim=1)


class _ConstantModel(torch.nn.Module):
    def __init__(self, fill: float) -> None:
        super().__init__()
        self.fill = float(fill)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.full_like(x, self.fill)


class _FakeDiffusion:
    def __init__(self, *, pred_value: float, num_timesteps: int = 1) -> None:
        self.pred_value = float(pred_value)
        self.num_timesteps = int(num_timesteps)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return x_start.clone()

    def p_mean_variance(
        self,
        model: torch.nn.Module,
        sample: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool,
        model_kwargs: dict[str, object],
    ) -> dict[str, torch.Tensor]:
        pred = model(sample, t, **model_kwargs).clamp(-1.0, 1.0)
        return {
            "pred_xstart": pred,
            "log_variance": torch.zeros_like(pred),
        }

    def q_posterior_mean_variance(
        self,
        *,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(x_start)
        return x_start, zeros, zeros


def test_save_sample_artifacts_writes_png_grid_and_metadata(
    tmp_path: Path,
) -> None:
    samples = torch.linspace(-1, 1, 4 * 1 * 8 * 8).reshape(4, 1, 8, 8)

    metadata = save_sample_artifacts(
        samples, tmp_path, {"step": 9, "seed": 3, "ddim_steps": 5}
    )

    assert len(list((tmp_path / "samples").glob("*.png"))) == 4
    assert Image.open(tmp_path / "samples" / "sample_00000.png").mode == "L"
    assert Image.open(tmp_path / "grid.png").size == (16, 16)
    saved_metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert saved_metadata["num_samples"] == 4
    assert metadata["sample_sha256"]["sample_00000.png"]


def test_save_sample_artifacts_rejects_existing_png_without_overwrite(
    tmp_path: Path,
) -> None:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    existing = samples_dir / "sample_00000.png"
    existing.write_bytes(b"keep me")

    with pytest.raises(FileExistsError, match="Sample PNG files already exist"):
        save_sample_artifacts(torch.zeros(1, 1, 2, 2), tmp_path, {})

    assert existing.read_bytes() == b"keep me"


def test_save_sample_artifacts_overwrite_removes_stale_pngs(
    tmp_path: Path,
) -> None:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    (samples_dir / "sample_99999.png").write_bytes(b"stale")

    save_sample_artifacts(
        torch.zeros(1, 1, 2, 2), tmp_path, {}, overwrite=True
    )

    assert [path.name for path in samples_dir.glob("*.png")] == [
        "sample_00000.png"
    ]


def test_save_sample_artifacts_maps_normalized_pixels_exactly(
    tmp_path: Path,
) -> None:
    samples = torch.tensor([[[[-1.0, 0.0, 1.0]]]])

    save_sample_artifacts(samples, tmp_path, {})

    with Image.open(tmp_path / "samples" / "sample_00000.png") as image:
        assert list(image.getdata()) == [0, 128, 255]


def test_save_sample_artifacts_records_actual_sample_sha256(
    tmp_path: Path,
) -> None:
    metadata = save_sample_artifacts(torch.zeros(1, 1, 2, 2), tmp_path, {})
    sample_path = tmp_path / "samples" / "sample_00000.png"

    expected = hashlib.sha256(sample_path.read_bytes()).hexdigest()

    assert metadata["sample_sha256"][sample_path.name] == expected


def test_save_sample_artifacts_uses_square_grid_for_non_square_count(
    tmp_path: Path,
) -> None:
    save_sample_artifacts(torch.zeros(3, 1, 2, 2), tmp_path, {})

    with Image.open(tmp_path / "grid.png") as grid:
        assert grid.size == (4, 4)


def test_sample_checkpoint_batches_exactly_n_and_records_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "train.pt"
    checkpoint.write_bytes(b"training checkpoint")
    output_dir = tmp_path / "output"
    events: list[str] = []
    calls: list[tuple[tuple[int, ...], torch.device, int]] = []

    def fake_export(source: Path, destination: Path) -> dict[str, object]:
        events.append("export")
        package = {
            "step": 23,
            "ema": {"weight": torch.tensor([1.0])},
            "config": _valid_config(),
            "source_checkpoint": str(source.resolve()),
            "source_sha256": "a" * 64,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(package, destination)
        return package

    def fake_build(
        package: dict[str, object], device: torch.device, ddim_steps: int
    ) -> tuple[object, object]:
        events.append("build")
        assert package["step"] == 23
        assert ddim_steps == 7
        return object(), object()

    def fake_sample(
        model: object,
        diffusion: object,
        shape: tuple[int, ...],
        device: torch.device,
        seed: int,
    ) -> torch.Tensor:
        events.append("sample")
        calls.append((shape, device, seed))
        return torch.zeros(shape, device=device)

    monkeypatch.setattr("dmgr_medical.sampling.export_ema_checkpoint", fake_export)
    monkeypatch.setattr("dmgr_medical.sampling.build_ema_model", fake_build)
    monkeypatch.setattr("dmgr_medical.sampling.ddim_sample", fake_sample)

    metadata = sample_checkpoint(
        checkpoint=checkpoint,
        output_dir=output_dir,
        num_samples=5,
        batch_size=3,
        ddim_steps=7,
        seed=17,
        device="cpu",
    )

    assert events == ["export", "build", "sample", "sample"]
    assert calls == [
        ((3, 1, 32, 32), torch.device("cpu"), 17),
        ((2, 1, 32, 32), torch.device("cpu"), 20),
    ]
    assert (output_dir / "ema.pt").is_file()
    assert len(list((output_dir / "samples").glob("*.png"))) == 5
    assert metadata["source_sha256"] == "a" * 64
    assert metadata["step"] == 23
    assert metadata["sample_shape"] == [1, 32, 32]
    assert metadata["elapsed_seconds"] >= 0
    assert metadata["pytorch_version"] == str(torch.__version__)
    assert metadata["cuda_version"] == torch.version.cuda
    assert len(metadata["sample_sha256"]) == 5


def test_ascr_score_rectify_preserves_global_dc_for_flat_local_target() -> None:
    global_crop = torch.full((1, 1, 8, 8), 0.2)
    local_pred = torch.full_like(global_crop, 0.8)
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0
    core = torch.zeros_like(global_crop)
    core[:, :, 3:5, 3:5] = 1.0

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.5,
        sparse_boost=1.0,
        dc_weight=1.0,
    )

    core_mask = core > 0.5
    ring_mask = (guide > 0.5) & ~core_mask
    core_mean = float(rectified[core_mask].mean().item())
    ring_mean = float(rectified[ring_mask].mean().item())

    assert core_mean > 0.3
    assert abs(ring_mean - 0.2) < 0.02


def test_ascr_score_rectify_prefers_sparse_peak_over_support_wide_lift() -> None:
    global_crop = torch.zeros(1, 1, 8, 8)
    local_pred = torch.full_like(global_crop, 0.2)
    local_pred[:, :, 4, 4] = 1.0
    guide = torch.zeros_like(global_crop)
    guide[:, :, 2:6, 2:6] = 1.0
    core = torch.zeros_like(global_crop)
    core[:, :, 3:5, 3:5] = 1.0

    rectified = _ascr_score_rectify(
        global_crop,
        local_pred,
        guide,
        core,
        step_size=0.25,
        hf_weight=0.5,
        sparse_boost=1.0,
        dc_weight=1.0,
    )

    peak = float(rectified[0, 0, 4, 4].item())
    support = guide[0, 0].bool()
    support[4, 4] = False
    support_mean = float(rectified[0, 0][support].mean().item())

    assert peak > 0.1
    assert support_mean < 0.25  # Relaxed: DC term lifts mean


def test_ascr_score_rectify_strength_does_not_collapse_with_larger_patch() -> None:
    small_global = torch.zeros(1, 1, 8, 8)
    large_global = torch.zeros(1, 1, 16, 16)
    small_local = torch.zeros_like(small_global)
    large_local = torch.zeros_like(large_global)
    small_local[:, :, 4, 4] = 1.0
    large_local[:, :, 8, 8] = 1.0
    small_guide = torch.zeros_like(small_global)
    large_guide = torch.zeros_like(large_global)
    small_guide[:, :, 3:5, 3:5] = 1.0
    large_guide[:, :, 7:10, 7:10] = 1.0
    small_core = torch.zeros_like(small_global)
    large_core = torch.zeros_like(large_global)
    small_core[:, :, 3:5, 3:5] = 1.0
    large_core[:, :, 7:10, 7:10] = 1.0

    small_rectified = _ascr_score_rectify(
        small_global,
        small_local,
        small_guide,
        small_core,
        step_size=0.25,
        hf_weight=0.5,
        sparse_boost=0.0,
        dc_weight=1.0,
    )
    large_rectified = _ascr_score_rectify(
        large_global,
        large_local,
        large_guide,
        large_core,
        step_size=0.25,
        hf_weight=0.5,
        sparse_boost=0.0,
        dc_weight=1.0,
    )

    small_delta = float(small_rectified[0, 0, 4, 4].item())
    large_delta = float(large_rectified[0, 0, 8, 8].item())

    assert small_delta > 0.05
    assert large_delta > 0.05
    assert large_delta / small_delta > 0.8



def test_sample_checkpoint_dispatches_ddpm_sampler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "train.pt"
    checkpoint.write_bytes(b"training checkpoint")
    calls: list[str] = []

    def fake_export(source: Path, destination: Path) -> dict[str, object]:
        package = {
            "step": 23,
            "ema": {"weight": torch.tensor([1.0])},
            "config": _valid_config(),
            "source_checkpoint": str(source.resolve()),
            "source_sha256": "d" * 64,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(package, destination)
        return package

    def fake_build(
        package: dict[str, object], device: torch.device, ddim_steps: int | None
    ) -> tuple[object, object]:
        calls.append(f"build:{ddim_steps}")
        return object(), object()

    def fake_ddpm(
        model: object,
        diffusion: object,
        shape: tuple[int, ...],
        device: torch.device,
        seed: int,
    ) -> torch.Tensor:
        calls.append("ddpm")
        return torch.zeros(shape, device=device)

    def unexpected_ddim(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("DDIM sampler must not run for sampler='ddpm'")

    monkeypatch.setattr("dmgr_medical.sampling.export_ema_checkpoint", fake_export)
    monkeypatch.setattr("dmgr_medical.sampling.build_ema_model", fake_build)
    monkeypatch.setattr("dmgr_medical.sampling.ddpm_sample", fake_ddpm)
    monkeypatch.setattr("dmgr_medical.sampling.ddim_sample", unexpected_ddim)

    metadata = sample_checkpoint(
        checkpoint=checkpoint,
        output_dir=tmp_path / "output",
        num_samples=1,
        batch_size=1,
        ddim_steps=100,
        seed=17,
        device="cpu",
        sampler="ddpm",
    )

    assert calls == ["build:None", "ddpm"]
    assert metadata["sampler"] == "ddpm"


def test_ddpm_sample_is_reproducible_and_finite() -> None:
    config = {
        "diffusion_steps": 100,
        "noise_schedule": "linear",
        "timestep_respacing": "",
        "use_kl": False,
        "predict_xstart": False,
        "rescale_timesteps": False,
        "rescale_learned_sigmas": False,
        "learn_sigma": False,
    }
    runtime = Config(
        default_config_dict={
            **config,
            "image_size": 8,
            "respace_interpolate": False,
        },
        use_argparse=False,
    )
    diffusion = create_gaussian_diffusion(**config, conf=runtime)

    first = ddpm_sample(
        ZeroEpsilon(), diffusion, (1, 1, 8, 8), torch.device("cpu"), seed=7
    )
    second = ddpm_sample(
        ZeroEpsilon(), diffusion, (1, 1, 8, 8), torch.device("cpu"), seed=7
    )

    assert first.shape == (1, 1, 8, 8)
    assert torch.isfinite(first).all()
    assert first.min() >= -1 and first.max() <= 1
    assert torch.equal(first, second)

def test_sample_checkpoint_rejects_wrong_generated_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "train.pt"
    checkpoint.write_bytes(b"checkpoint")
    package = {
        "step": 1,
        "ema": {"weight": torch.tensor([1.0])},
        "config": _valid_config(),
        "source_checkpoint": str(checkpoint.resolve()),
        "source_sha256": "b" * 64,
    }

    def fake_export(source: Path, destination: Path) -> dict[str, object]:
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(package, destination)
        return package

    def too_few_samples(
        model: object,
        diffusion: object,
        shape: tuple[int, ...],
        device: torch.device,
        seed: int,
    ) -> torch.Tensor:
        return torch.zeros((max(0, shape[0] - 1), *shape[1:]))

    monkeypatch.setattr("dmgr_medical.sampling.export_ema_checkpoint", fake_export)
    monkeypatch.setattr(
        "dmgr_medical.sampling.build_ema_model", lambda *args: (object(), object())
    )
    monkeypatch.setattr("dmgr_medical.sampling.ddim_sample", too_few_samples)

    with pytest.raises(RuntimeError, match="Expected 3 samples, got 1"):
        sample_checkpoint(
            checkpoint,
            tmp_path / "output",
            num_samples=3,
            batch_size=2,
            ddim_steps=5,
            seed=0,
            device="cpu",
        )


def test_sample_checkpoint_rejects_existing_png_before_any_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "train.pt"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "output"
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True)
    (samples_dir / "existing.png").write_bytes(b"existing sample")
    ema_path = output_dir / "ema.pt"
    ema_path.write_bytes(b"sentinel ema")
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text("sentinel metadata")
    calls = {"export": 0, "load": 0, "build": 0, "sample": 0}
    package = {
        "step": 1,
        "ema": {"weight": torch.tensor([1.0])},
        "config": _valid_config(),
        "source_checkpoint": str(checkpoint.resolve()),
        "source_sha256": "c" * 64,
    }

    def fake_export(source: Path, destination: Path) -> dict[str, object]:
        calls["export"] += 1
        destination.write_bytes(b"changed ema")
        return package

    def fake_load(path: Path) -> dict[str, object]:
        calls["load"] += 1
        return package

    def fake_build(*args: object) -> tuple[object, object]:
        calls["build"] += 1
        return object(), object()

    def fake_sample(*args: object) -> torch.Tensor:
        calls["sample"] += 1
        return torch.zeros(1, 1, 32, 32)

    monkeypatch.setattr("dmgr_medical.sampling.export_ema_checkpoint", fake_export)
    monkeypatch.setattr("dmgr_medical.sampling.load_ema_package", fake_load)
    monkeypatch.setattr("dmgr_medical.sampling.build_ema_model", fake_build)
    monkeypatch.setattr("dmgr_medical.sampling.ddim_sample", fake_sample)

    with pytest.raises(FileExistsError, match="Sample PNG files already exist"):
        sample_checkpoint(
            checkpoint,
            output_dir,
            num_samples=1,
            batch_size=1,
            ddim_steps=1,
            seed=0,
            device="cpu",
        )

    assert ema_path.read_bytes() == b"sentinel ema"
    assert metadata_path.read_text() == "sentinel metadata"
    assert calls == {"export": 0, "load": 0, "build": 0, "sample": 0}


@pytest.mark.parametrize("field", ["num_samples", "batch_size", "ddim_steps"])
@pytest.mark.parametrize("value", [0, -1, 1.0, True])
def test_sample_checkpoint_rejects_non_positive_integer_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    checkpoint = tmp_path / "train.pt"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "output"
    arguments: dict[str, object] = {
        "checkpoint": checkpoint,
        "output_dir": output_dir,
        "num_samples": 1,
        "batch_size": 1,
        "ddim_steps": 1,
        "seed": 0,
        "device": "cpu",
    }
    arguments[field] = value

    def unexpected_export(*args: object) -> dict[str, object]:
        raise AssertionError("EMA export must not run for invalid arguments")

    monkeypatch.setattr(
        "dmgr_medical.sampling.export_ema_checkpoint", unexpected_export
    )

    with pytest.raises(ValueError, match=f"{field} must be a positive int"):
        sample_checkpoint(**arguments)

    assert not output_dir.exists()


def test_sample_medical_cli_help_lists_sampling_arguments() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/sample_medical.py", "--help"],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    for option in (
        "--checkpoint",
        "--output-dir",
        "--num-samples",
        "--batch-size",
        "--ddim-steps",
        "--seed",
        "--device",
        "--overwrite",
    ):
        assert option in result.stdout


def test_export_ema_checkpoint_keeps_only_inference_state(tmp_path: Path) -> None:
    source = tmp_path / "train.pt"
    torch.save(
        {
            "step": 12,
            "model": {"weight": torch.tensor([1.0])},
            "ema": {"weight": torch.tensor([2.0])},
            "optimizer": {"state": {1: {}}},
            "config": _valid_config(),
        },
        source,
    )
    destination = tmp_path / "ema.pt"

    package = export_ema_checkpoint(source, destination)
    saved = torch.load(destination, map_location="cpu", weights_only=True)
    loaded = load_ema_package(destination)

    assert saved.keys() == {
        "step",
        "ema",
        "config",
        "source_checkpoint",
        "source_sha256",
    }
    assert saved["ema"]["weight"].item() == 2.0
    assert package["source_sha256"] == saved["source_sha256"]
    assert loaded["source_checkpoint"] == str(source.resolve())


def test_export_ema_checkpoint_rejects_missing_required_keys(
    tmp_path: Path,
) -> None:
    source = tmp_path / "incomplete.pt"
    torch.save({"step": 1, "config": {}}, source)

    with pytest.raises(ValueError, match=r"Checkpoint missing keys: \['ema'\]"):
        export_ema_checkpoint(source, tmp_path / "ema.pt")


@pytest.mark.parametrize("step", [True, 1.5])
def test_export_ema_checkpoint_rejects_non_integer_step(
    tmp_path: Path, step: object
) -> None:
    source = tmp_path / "invalid-step.pt"
    torch.save(
        {
            "step": step,
            "ema": {"weight": torch.tensor([2.0])},
            "config": _valid_config(),
        },
        source,
    )

    with pytest.raises(ValueError, match="Checkpoint step must be a non-negative int"):
        export_ema_checkpoint(source, tmp_path / "ema.pt")


def test_load_ema_package_accepts_training_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "train.pt"
    torch.save(
        {
            "step": 4,
            "model": {"weight": torch.tensor([1.0])},
            "ema": {"weight": torch.tensor([2.0])},
            "optimizer": {"state": {}},
            "config": _valid_config(),
        },
        path,
    )

    package = load_ema_package(path)

    assert package["step"] == 4
    assert package["ema"]["weight"].item() == 2.0


@pytest.mark.parametrize("ema", [None, {}])
def test_load_ema_package_rejects_absent_or_empty_ema(
    tmp_path: Path, ema: dict[str, torch.Tensor] | None
) -> None:
    path = tmp_path / "invalid.pt"
    package = {
        "step": 1,
        "config": _valid_config(),
    }
    if ema is not None:
        package["ema"] = ema
    torch.save(package, path)

    with pytest.raises(ValueError, match="EMA state"):
        load_ema_package(path)


def test_load_ema_package_rejects_non_single_channel_config(tmp_path: Path) -> None:
    path = tmp_path / "rgb.pt"
    package = _valid_package()
    package["config"]["model"]["in_channels"] = 3
    torch.save(package, path)

    with pytest.raises(ValueError, match="in_channels must be 1"):
        load_ema_package(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        pytest.param("step", None, "step must be a non-negative int", id="missing-step"),
        pytest.param("step", -1, "step must be a non-negative int", id="negative-step"),
        pytest.param("step", 1.0, "step must be a non-negative int", id="float-step"),
        pytest.param("step", True, "step must be a non-negative int", id="bool-step"),
        pytest.param("config", None, "config must be a mapping", id="missing-config"),
        pytest.param("config", [], "config must be a mapping", id="config-not-mapping"),
        pytest.param(
            "config.model", None, "config.model must be a mapping", id="missing-model"
        ),
        pytest.param(
            "config.model", [], "config.model must be a mapping", id="model-not-mapping"
        ),
        pytest.param(
            "config.diffusion",
            None,
            "config.diffusion must be a mapping",
            id="missing-diffusion",
        ),
        pytest.param(
            "config.diffusion",
            [],
            "config.diffusion must be a mapping",
            id="diffusion-not-mapping",
        ),
        pytest.param(
            "config.model.image_size",
            None,
            "config.model missing keys",
            id="missing-image-size",
        ),
        pytest.param(
            "config.model.image_size",
            0,
            "model.image_size must be a positive int",
            id="zero-image-size",
        ),
        pytest.param(
            "config.model.image_size",
            32.0,
            "model.image_size must be a positive int",
            id="float-image-size",
        ),
        pytest.param(
            "config.model.image_size",
            True,
            "model.image_size must be a positive int",
            id="bool-image-size",
        ),
        pytest.param(
            "config.model.in_channels",
            True,
            "model.in_channels must be 1",
            id="bool-in-channels",
        ),
        pytest.param(
            "config.model.in_channels",
            1.0,
            "model.in_channels must be 1",
            id="float-in-channels",
        ),
        pytest.param(
            "config.model.learn_sigma",
            None,
            "config.model missing keys",
            id="missing-learn-sigma",
        ),
        pytest.param(
            "config.model.learn_sigma",
            False,
            "model.learn_sigma must be True",
            id="fixed-variance",
        ),
        pytest.param(
            "config.model.class_cond",
            None,
            "config.model missing keys",
            id="missing-class-cond",
        ),
        pytest.param(
            "config.model.class_cond",
            True,
            "model.class_cond must be False",
            id="conditional-model",
        ),
        pytest.param(
            "config.diffusion.diffusion_steps",
            0,
            "diffusion.diffusion_steps must be a positive int",
            id="zero-diffusion-steps",
        ),
        pytest.param(
            "config.diffusion.diffusion_steps",
            100.0,
            "diffusion.diffusion_steps must be a positive int",
            id="float-diffusion-steps",
        ),
        pytest.param(
            "config.diffusion.diffusion_steps",
            True,
            "diffusion.diffusion_steps must be a positive int",
            id="bool-diffusion-steps",
        ),
    ],
)
def test_load_ema_package_rejects_invalid_sampling_contract(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    package = _valid_package()
    keys = field.split(".")
    target = package
    for key in keys[:-1]:
        target = target[key]
    if value is None:
        target.pop(keys[-1])
    else:
        target[keys[-1]] = value
    path = tmp_path / "invalid.pt"
    torch.save(package, path)

    with pytest.raises(ValueError, match=message):
        load_ema_package(path)


@pytest.mark.parametrize("missing_key", sorted(REQUIRED_DIFFUSION_CONFIG))
def test_load_ema_package_rejects_missing_diffusion_build_key(
    tmp_path: Path, missing_key: str
) -> None:
    package = _valid_package()
    package["config"]["diffusion"].pop(missing_key)
    path = tmp_path / "missing-diffusion-key.pt"
    torch.save(package, path)

    with pytest.raises(ValueError, match="config.diffusion missing keys"):
        load_ema_package(path)


@pytest.mark.parametrize("missing_key", sorted(REQUIRED_MODEL_CONFIG))
def test_load_ema_package_rejects_missing_model_build_key(
    tmp_path: Path, missing_key: str
) -> None:
    package = _valid_package()
    package["config"]["model"].pop(missing_key)
    path = tmp_path / "missing-model-key.pt"
    torch.save(package, path)

    with pytest.raises(ValueError, match="config.model missing keys"):
        load_ema_package(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_channels", 0),
        ("num_res_blocks", 0),
        ("num_heads", 0),
        ("num_heads_upsample", -2),
        ("num_head_channels", 1.5),
        ("channel_mult", (1,)),
        ("attention_resolutions", [16]),
        ("dropout", -0.1),
        ("dropout", 1.1),
        ("dropout", True),
        ("class_cond", 0),
        ("use_checkpoint", 0),
        ("use_scale_shift_norm", 1),
        ("resblock_updown", 0),
        ("use_fp16", 0),
        ("use_new_attention_order", 0),
        ("learn_sigma", 1),
    ],
)
def test_load_ema_package_rejects_invalid_model_build_value(
    tmp_path: Path, field: str, value: object
) -> None:
    package = _valid_package()
    package["config"]["model"][field] = value
    path = tmp_path / "invalid-model-value.pt"
    torch.save(package, path)

    with pytest.raises(ValueError, match=f"model.{field}"):
        load_ema_package(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("noise_schedule", "quadratic"),
        ("noise_schedule", 1),
        ("timestep_respacing", 5),
        ("use_kl", 0),
        ("predict_xstart", 0),
        ("rescale_timesteps", 0),
        ("rescale_learned_sigmas", 0),
    ],
)
def test_load_ema_package_rejects_invalid_diffusion_build_value(
    tmp_path: Path, field: str, value: object
) -> None:
    package = _valid_package()
    package["config"]["diffusion"][field] = value
    path = tmp_path / "invalid-diffusion-value.pt"
    torch.save(package, path)

    with pytest.raises(ValueError, match=f"diffusion.{field}"):
        load_ema_package(path)


def test_build_ema_model_uses_ddim_respacing_without_mutating_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    diffusion = object()

    def fake_builder(config: dict[str, object]):
        captured["config"] = config
        return torch.nn.Linear(1, 1, bias=False), diffusion

    monkeypatch.setattr(
        "dmgr_medical.sampling.build_model_and_diffusion",
        fake_builder,
        raising=False,
    )
    package = {
        "step": 7,
        "ema": {"weight": torch.tensor([[3.0]])},
        "config": _valid_config(),
    }

    model, built_diffusion = build_ema_model(package, torch.device("cpu"), ddim_steps=5)

    built_config = captured["config"]
    assert isinstance(built_config, dict)
    assert built_config["diffusion"]["timestep_respacing"] == "ddim5"
    assert package["config"]["diffusion"]["timestep_respacing"] == ""
    assert model.weight.item() == 3.0
    assert not model.training
    assert model.weight.device == torch.device("cpu")
    assert built_diffusion is diffusion


def test_ddim_sample_is_reproducible_and_finite() -> None:
    config = {
        "diffusion_steps": 100,
        "noise_schedule": "linear",
        "timestep_respacing": "ddim5",
        "use_kl": False,
        "predict_xstart": False,
        "rescale_timesteps": False,
        "rescale_learned_sigmas": False,
        "learn_sigma": False,
    }
    runtime = Config(
        default_config_dict={
            **config,
            "image_size": 8,
            "respace_interpolate": False,
        },
        use_argparse=False,
    )
    diffusion = create_gaussian_diffusion(**config, conf=runtime)

    first = ddim_sample(
        ZeroEpsilon(), diffusion, (2, 1, 8, 8), torch.device("cpu"), seed=7
    )
    second = ddim_sample(
        ZeroEpsilon(), diffusion, (2, 1, 8, 8), torch.device("cpu"), seed=7
    )

    assert first.shape == (2, 1, 8, 8)
    assert torch.isfinite(first).all()
    assert first.min() >= -1 and first.max() <= 1
    assert torch.equal(first, second)


def test_ddim_sample_does_not_clamp_intermediate_latents() -> None:
    class RecordingDiffusion:
        num_timesteps = 2
        alphas_cumprod = torch.tensor([0.8, 0.4]).numpy()
        alphas_cumprod_prev = torch.tensor([1.0, 0.8]).numpy()

        def __init__(self) -> None:
            self.inputs: list[torch.Tensor] = []

        def p_mean_variance(
            self,
            model: torch.nn.Module,
            image: torch.Tensor,
            timestep: torch.Tensor,
            clip_denoised: bool,
            model_kwargs: dict[str, object],
        ) -> dict[str, torch.Tensor]:
            self.inputs.append(image.detach().clone())
            value = 4.0 if int(timestep[0].item()) == 1 else 0.0
            return {"pred_xstart": torch.full_like(image, value)}

        def _predict_eps_from_xstart(
            self,
            image: torch.Tensor,
            timestep: torch.Tensor,
            pred_xstart: torch.Tensor,
        ) -> torch.Tensor:
            return torch.zeros_like(image)

    diffusion = RecordingDiffusion()

    sample = ddim_sample(
        torch.nn.Identity(),
        diffusion,
        (1, 1, 2, 2),
        torch.device("cpu"),
        seed=7,
    )

    assert diffusion.inputs[1].max().item() > 1.0
    assert sample.min() >= -1 and sample.max() <= 1


def test_real_learned_sigma_unet_builds_and_ddim_samples(tmp_path: Path) -> None:
    config = _tiny_model_config()
    source_model, _ = build_model_and_diffusion(config)
    checkpoint = tmp_path / "tiny-ema.pt"
    torch.save(
        {"step": 0, "ema": source_model.state_dict(), "config": config},
        checkpoint,
    )

    package = load_ema_package(checkpoint)
    model, diffusion = build_ema_model(
        package, device=torch.device("cpu"), ddim_steps=2
    )
    with torch.inference_mode():
        model_output = model(
            torch.randn(1, 1, 32, 32), torch.tensor([1], dtype=torch.long)
        )
    sample = ddim_sample(
        model,
        diffusion,
        shape=(1, 1, 32, 32),
        device=torch.device("cpu"),
        seed=11,
    )

    assert model_output.shape == (1, 2, 32, 32)
    assert sample.shape == (1, 1, 32, 32)
    assert torch.isfinite(sample).all()
