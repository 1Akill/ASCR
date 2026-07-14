from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dmgr_medical.downstream.paired import PairedPatchDataset, PairedTrainingRecord
from dmgr_medical.downstream.records import Record
from dmgr_medical.paired_ascr import (
    capture_features,
    construct_ring_counterfactual,
    dilated_ring,
    freeze_batchnorm_stats,
    pair_attraction_loss,
    validate_pair_invariants,
)
from dmgr_medical.patch_models import SmallPatchCNN
from scripts.run_paired_ascr_experiment import commands, verify_existing_pairs
from scripts.run_paired_ascr_bnlocked_diagnostic import build_command as build_bnlocked_command


def save_image(path: Path, array: np.ndarray) -> None:
    Image.fromarray(array.astype(np.uint8)).save(path)


def test_dilated_ring_excludes_lesion() -> None:
    lesion = torch.zeros(1, 1, 20, 20)
    lesion[:, :, 9:11, 9:11] = 1
    ring = dilated_ring(lesion, 3)
    assert ring.sum() > 0
    assert not bool(((ring > 0) & (lesion > 0)).any())
    assert ring[0, 0, 6, 6] == 1
    assert ring[0, 0, 5, 5] == 0


def test_counterfactual_changes_only_ring_within_epsilon() -> None:
    torch.manual_seed(7)
    base = torch.rand(1, 1, 80, 80)
    lesion = torch.zeros_like(base)
    lesion[:, :, 37:43, 38:42] = 1
    ring = dilated_ring(lesion, 8)
    low, history = construct_ring_counterfactual(
        base, lesion, ring, SmallPatchCNN(), epsilon=4 / 255, steps=2,
    )
    validate_pair_invariants(base, low, lesion, ring, epsilon=4 / 255)
    assert len(history) == 2
    assert float((low - base).abs().max()) <= 4 / 255 + 1e-6


def test_pair_loss_backpropagates() -> None:
    base_features = torch.randn(2, 8, 10, 10, requires_grad=True)
    low_features = torch.randn(2, 8, 10, 10, requires_grad=True)
    lesion = torch.zeros(2, 1, 80, 80)
    lesion[:, :, 35:43, 35:43] = 1
    ring = dilated_ring(lesion, 8)
    loss, margin = pair_attraction_loss(
        base_features, low_features, lesion, ring,
        torch.tensor([True, False]), delta=0.05,
    )
    loss.backward()
    assert margin.shape == (1,)
    assert base_features.grad is not None
    assert low_features.grad is not None


def _bn_state(model: SmallPatchCNN) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [
        (module.running_mean.clone(), module.running_var.clone())
        for module in model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]


def test_bn_locked_low_forward_preserves_stats_and_gradient() -> None:
    torch.manual_seed(17)
    model = SmallPatchCNN().train()
    low = torch.randn(4, 1, 80, 80)
    before = _bn_state(model)
    with freeze_batchnorm_stats(model):
        output = model(low)
        assert all(
            not module.training
            for module in model.modules()
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        )
    output.sum().backward()
    after = _bn_state(model)
    assert all(torch.equal(a_mean, b_mean) and torch.equal(a_var, b_var)
               for (a_mean, a_var), (b_mean, b_var) in zip(before, after))
    assert model.features[0].weight.grad is not None
    assert bool(model.features[0].weight.grad.abs().sum() > 0)
    assert all(
        module.training
        for module in model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    )


def test_bn_locked_pair_loss_reaches_model_parameters() -> None:
    torch.manual_seed(23)
    model = SmallPatchCNN().train()
    base, low = torch.randn(2, 1, 80, 80), torch.randn(2, 1, 80, 80)
    lesion = torch.zeros(2, 1, 80, 80)
    lesion[:, :, 35:43, 35:43] = 1
    ring = dilated_ring(lesion, 8)
    with capture_features(model) as captured:
        model(base)
        base_features = captured[-1]
        captured.clear()
        with freeze_batchnorm_stats(model):
            model(low)
        low_features = captured[-1]
        loss, _ = pair_attraction_loss(
            base_features, low_features, lesion, ring,
            torch.tensor([True, True]), delta=3.0,
        )
    loss.backward()
    assert model.features[0].weight.grad is not None
    assert bool(model.features[0].weight.grad.abs().sum() > 0)


def test_base_forward_updates_bn_stats() -> None:
    model = SmallPatchCNN().train()
    before = _bn_state(model)
    model(torch.randn(4, 1, 80, 80) + 2.0)
    after = _bn_state(model)
    assert any(not torch.equal(a_mean, b_mean) or not torch.equal(a_var, b_var)
               for (a_mean, a_var), (b_mean, b_var) in zip(before, after))


def test_bn_lock_restores_mixed_training_states_after_error() -> None:
    model = SmallPatchCNN().train()
    batch_norms = [
        module for module in model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]
    batch_norms[0].eval()
    expected = [module.training for module in batch_norms]
    try:
        with freeze_batchnorm_stats(model):
            raise RuntimeError("expected")
    except RuntimeError:
        pass
    assert [module.training for module in batch_norms] == expected


def test_dataset_keeps_pair_and_masks_synchronized(tmp_path: Path) -> None:
    base = np.full((80, 80), 100, dtype=np.uint8)
    lesion = np.zeros((80, 80), dtype=np.uint8)
    lesion[35:43, 35:43] = 255
    ring_tensor = dilated_ring(torch.from_numpy((lesion > 0).astype(np.float32))[None, None], 8)
    ring = ring_tensor.squeeze().numpy().astype(np.uint8) * 255
    low = base.copy()
    low[ring > 0] = 104
    paths = {name: tmp_path / f"{name}.png" for name in ("base", "low", "lesion", "ring")}
    for name, array in (("base", base), ("low", low), ("lesion", lesion), ("ring", ring)):
        save_image(paths[name], array)
    record = PairedTrainingRecord(
        base=Record(str(paths["base"]), 1, "synthetic_paired_ascr", 0, 0, 80, "pair0"),
        low_path=str(paths["low"]), lesion_mask_path=str(paths["lesion"]),
        ring_mask_path=str(paths["ring"]),
    )
    dataset = PairedPatchDataset(
        [record], image_size=80, train=True, seed=13, random_translate_px=4,
        random_intensity_shift=0, random_contrast=0, random_noise_std=0,
    )
    item = dataset[0]
    changed = (item["low_image"] - item["image"]).abs() > 1e-6
    assert not bool((changed & (item["ring_mask"] == 0)).any())
    assert not bool(((item["lesion_mask"] > 0) & (item["ring_mask"] > 0)).any())


def test_runner_smoke_command_is_cpu_and_test_free(tmp_path: Path) -> None:
    args = Namespace(
        stage="smoke", global_manifest=Path("global.csv"), local_manifest=Path("local.csv"),
        ascr_manifest=Path("ascr.csv"), probe_checkpoint=Path("probe.pt"),
        output_root=tmp_path, epsilon_over_255=4, pair_delta=0.05, pair_lambda=0.05,
        model_seed=9201, synthetic_limit=66, steps=800, device="cuda", num_workers=2,
    )
    generate, train, _, _ = commands(args)
    assert generate[generate.index("--device") + 1] == "cpu"
    assert train[train.index("--device") + 1] == "cpu"
    assert train[train.index("--steps") + 1] == "2"
    assert "--test-manifest" not in generate + train
    assert "--positive-manifest" not in generate + train


def test_runner_rejects_existing_pairs_with_wrong_provenance(tmp_path: Path) -> None:
    source, probe = tmp_path / "source.csv", tmp_path / "probe.pt"
    source.write_text("source")
    probe.write_text("probe")
    pair_dir = tmp_path / "pairs"
    pair_dir.mkdir()
    (pair_dir / "config.json").write_text(
        '{"source_manifest_sha256":"wrong","probe_checkpoint_sha256":"wrong","pair_count":8}'
    )
    args = Namespace(ascr_manifest=source, probe_checkpoint=probe)
    try:
        verify_existing_pairs(pair_dir, args, 8)
    except ValueError as error:
        assert "artifact mismatch" in str(error)
    else:
        raise AssertionError("wrong provenance was accepted")


def test_bnlocked_runner_is_validation_only(tmp_path: Path) -> None:
    args = Namespace(
        stage="five-seed", global_manifest=Path("global.csv"),
        local_manifest=Path("local.csv"), pair_manifest=Path("pairs.csv"),
        output_root=tmp_path, steps=800, device="cuda", num_workers=2,
    )
    command = build_bnlocked_command(args, 9201)
    assert command[command.index("--low-branch-bn-mode") + 1] == "bn_locked"
    assert "paired_lambda0_bnlocked" in command
    assert "paired_ascr_bnlocked" in command
    assert "--test-manifest" not in command
    assert "--positive-manifest" not in command
    assert "inbreast" not in " ".join(command).lower()
