from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from dmgr_medical.training import load_training_config, train


def test_load_training_config_expands_environment_paths(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("DMGR_DATA_ROOT", str(tmp_path / "artifacts"))
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        "\n".join(
            [
                "output_dir: ${DMGR_DATA_ROOT}/training/global-256",
                "data:",
                "  patch_manifest: ${DMGR_DATA_ROOT}/patches-v1/patch_manifest.csv",
                "  extra_paths:",
                "    - ${DMGR_DATA_ROOT}/reports",
            ]
        ),
        encoding="utf-8",
    )

    config = load_training_config(config_path)

    assert config["output_dir"] == str(tmp_path / "artifacts/training/global-256")
    assert config["data"]["patch_manifest"] == str(
        tmp_path / "artifacts/patches-v1/patch_manifest.csv"
    )
    assert config["data"]["extra_paths"] == [str(tmp_path / "artifacts/reports")]


def test_load_training_config_rejects_unset_environment_path(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        "output_dir: ${DMGR_MISSING_ROOT}/training/global-256\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="DMGR_MISSING_ROOT"):
        load_training_config(config_path)


def test_train_one_cpu_step_and_save_checkpoint(tmp_path: Path) -> None:
    records = []
    for split in ("train", "val"):
        for index in range(2):
            path = tmp_path / f"{split}_{index}.png"
            array = np.full((32, 32), 80 + index * 40, dtype=np.uint8)
            Image.fromarray(array, mode="L").save(path)
            records.append(
                {
                    "patch_id": path.stem,
                    "kind": "global",
                    "split": split,
                    "image_path": str(path),
                    "mask_path": "",
                }
            )
    manifest = tmp_path / "patch_manifest.csv"
    pd.DataFrame(records).to_csv(manifest, index=False)
    output_dir = tmp_path / "run"
    config = {
        "name": "smoke",
        "seed": 1,
        "device": "cpu",
        "output_dir": str(output_dir),
        "data": {
            "patch_manifest": str(manifest),
            "kind": "global",
            "train_split": "train",
            "val_split": "val",
            "random_horizontal_flip": False,
        },
        "model": {
            "image_size": 32,
            "in_channels": 1,
            "num_channels": 32,
            "num_res_blocks": 1,
            "channel_mult": "1,1",
            "num_heads": 1,
            "num_heads_upsample": -1,
            "num_head_channels": 32,
            "attention_resolutions": "16",
            "dropout": 0.0,
            "class_cond": False,
            "use_checkpoint": False,
            "use_scale_shift_norm": True,
            "resblock_updown": True,
            "use_fp16": False,
            "use_new_attention_order": False,
            "learn_sigma": True,
        },
        "diffusion": {
            "diffusion_steps": 100,
            "noise_schedule": "linear",
            "timestep_respacing": "",
            "use_kl": False,
            "predict_xstart": False,
            "rescale_timesteps": False,
            "rescale_learned_sigmas": False,
        },
        "training": {
            "batch_size": 2,
            "num_workers": 0,
            "precision": "fp32",
            "learning_rate": 1e-4,
            "max_steps": 1,
            "gradient_accumulation_steps": 1,
            "gradient_clip": 1.0,
            "ema_decay": 0.9,
            "log_interval": 1,
            "val_interval": 1,
            "max_val_batches": 1,
            "save_interval": 1,
        },
    }

    checkpoint = train(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    assert checkpoint.is_file()
    assert state["step"] == 1
    assert state["model"]["input_blocks.0.0.weight"].shape[1] == 1
    assert (output_dir / "checkpoints/latest.pt").is_symlink()
