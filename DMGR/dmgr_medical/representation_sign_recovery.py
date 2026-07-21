"""Train-only controlled diagnostic for representation-mediated sample effects."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from dmgr_medical.downstream.datasets import PatchClassificationDataset
from dmgr_medical.downstream.records import Record, manifest_sha256
from dmgr_medical.downstream.trainer import class_weights, seed_everything
from dmgr_medical.ntis import cosine_influence, upper_cvar
from dmgr_medical.patch_models import build_patch_model


ESTIMATORS = ("classifier_head_ntis_v1", "last_conv_unroll_1",
              "last_conv_unroll_5", "tracin_cp_last_conv")
REPRESENTATION_ESTIMATORS = ("last_conv_unroll_1", "last_conv_unroll_5")


@dataclass(frozen=True)
class FrozenBatchSpec:
    positive_indices: tuple[int, ...]
    negative_indices: tuple[int, ...]
    control_positive_index: int

    @property
    def positive_count(self) -> int:
        return len(self.positive_indices) + 1

    @property
    def negative_count(self) -> int:
        return len(self.negative_indices)


def load_protocol(path: Path) -> dict[str, object]:
    protocol = yaml.safe_load(path.read_text())
    if protocol.get("status") != "implementation_ready":
        raise ValueError("representation-sign protocol is not implementation_ready")
    scope = protocol["scope"]
    forbidden = ("cbis_validation_used", "frozen_cbis_test_used", "inbreast_used")
    if any(bool(scope.get(key)) for key in forbidden):
        raise ValueError("diagnostic is restricted to CBIS train data")
    if scope.get("outcome_data") != "train_only" or scope.get("architecture") != "small_cnn":
        raise ValueError("diagnostic requires train-only Small CNN protocol")
    if int(protocol["cross_fitting"]["folds"]) != 2:
        raise ValueError("v1 requires exactly two patient-disjoint folds")
    intervention = protocol["intervention"]
    if int(intervention["batch_positive"]) != 32 or int(intervention["batch_negative"]) != 32:
        raise ValueError("v1 locks every intervention batch to 32 positives and 32 negatives")
    if int(intervention["candidate_dose_per_update"]) != 1:
        raise ValueError("v1 locks the candidate dose to one slot per update")
    return protocol


def make_frozen_batch_specs(
    positive_count: int, negative_count: int, *, updates: int, seed: int,
    positives_per_batch: int = 32, negatives_per_batch: int = 32,
) -> list[FrozenBatchSpec]:
    if positive_count < 2 or negative_count < 1:
        raise ValueError("insufficient real records for frozen intervention batches")
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(updates):
        control = int(rng.integers(positive_count))
        available = np.delete(np.arange(positive_count), control)
        positives = tuple(int(x) for x in rng.choice(
            available, size=positives_per_batch - 1, replace=len(available) < positives_per_batch - 1
        ))
        negatives = tuple(int(x) for x in rng.choice(
            negative_count, size=negatives_per_batch, replace=negative_count < negatives_per_batch
        ))
        result.append(FrozenBatchSpec(positives, negatives, control))
    return result


def last_conv_parameters(model: nn.Module) -> list[nn.Parameter]:
    if not hasattr(model, "features") or len(model.features) < 14:
        raise ValueError("v1 requires SmallPatchCNN.features")
    parameters = list(model.features[12].parameters()) + list(model.features[13].parameters())
    if not parameters:
        raise ValueError("last convolution block has no parameters")
    return parameters


def classifier_parameters(model: nn.Module) -> list[nn.Parameter]:
    if not hasattr(model, "classifier"):
        raise ValueError("v1 requires SmallPatchCNN.classifier")
    return list(model.classifier.parameters())


def parameter_vector(parameters: Iterable[nn.Parameter]) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1) for parameter in parameters])


def gradient_vector(loss: torch.Tensor, parameters: Iterable[nn.Parameter]) -> torch.Tensor:
    gradients = torch.autograd.grad(loss, list(parameters), retain_graph=False, allow_unused=False)
    return torch.cat([gradient.reshape(-1) for gradient in gradients])


def clone_training_state(
    model: nn.Module, optimizer: torch.optim.Optimizer, *, lr: float, weight_decay: float,
) -> tuple[nn.Module, torch.optim.Optimizer]:
    cloned_model = copy.deepcopy(model)
    cloned_optimizer = torch.optim.AdamW(cloned_model.parameters(), lr=lr, weight_decay=weight_decay)
    cloned_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return cloned_model, cloned_optimizer


def training_state_sha256(model: nn.Module, optimizer: torch.optim.Optimizer) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    buffer = json.dumps(_state_to_serializable(optimizer.state_dict()), sort_keys=True).encode()
    digest.update(buffer)
    return digest.hexdigest()


def _state_to_serializable(value):
    if torch.is_tensor(value):
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "sha256": hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {str(key): _state_to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_state_to_serializable(item) for item in value]
    return value


def _dataset(records: list[Record], *, train: bool, seed: int) -> PatchClassificationDataset:
    return PatchClassificationDataset(
        records, image_size=80, train=train, seed=seed,
        random_horizontal_flip=train, random_translate_px=4 if train else 0,
        random_intensity_shift=0.04 if train else 0.0,
        random_contrast=0.08 if train else 0.0, random_noise_std=0.015 if train else 0.0,
        random_gamma_min=1.0, random_gamma_max=1.0,
        photometric_probability=1.0 if train else 0.0, negative_photometric_scale=1.0,
    )


def train_base_probe(
    records: list[Record], *, steps: int, batch_size: int, lr: float, weight_decay: float,
    model_seed: int, sampler_seed: int, augmentation_seed: int, checkpoints: set[int],
    num_workers: int, device: torch.device,
) -> tuple[nn.Module, torch.optim.Optimizer, dict[int, dict[str, torch.Tensor]]]:
    seed_everything(model_seed)
    dataset = _dataset(records, train=True, seed=augmentation_seed)
    sampler = WeightedRandomSampler(
        class_weights(records), num_samples=steps * batch_size, replacement=True,
        generator=torch.Generator().manual_seed(sampler_seed),
    )
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    model = build_patch_model("small_cnn").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    saved: dict[int, dict[str, torch.Tensor]] = {}
    model.train()
    for step, batch in enumerate(loader, 1):
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        nn.functional.binary_cross_entropy_with_logits(model(image), label).backward()
        optimizer.step()
        if step in checkpoints:
            saved[step] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if step == steps:
            break
    if checkpoints - set(saved):
        raise RuntimeError(f"missing base checkpoints: {sorted(checkpoints - set(saved))}")
    return model, optimizer, saved


def materialize_frozen_batches(
    positives: list[Record], negatives: list[Record], specs: list[FrozenBatchSpec], *, seed: int,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor]]:
    common, controls = [], []
    for step, spec in enumerate(specs):
        pos_records = [positives[index] for index in spec.positive_indices]
        neg_records = [negatives[index] for index in spec.negative_indices]
        pos = torch.stack([_dataset([record], train=True, seed=seed + step * 100003 + i)[0]["image"]
                           for i, record in enumerate(pos_records)])
        neg = torch.stack([_dataset([record], train=True, seed=seed + step * 100003 + 50000 + i)[0]["image"]
                           for i, record in enumerate(neg_records)])
        control = _dataset([positives[spec.control_positive_index]], train=True,
                           seed=seed + step * 100003 + 99991)[0]["image"]
        common.append((pos, neg))
        controls.append(control)
    return common, controls


def intervention_image(record: Record, *, step: int, seed: int) -> torch.Tensor:
    return _dataset([record], train=True, seed=seed + step * 100003 + 99991)[0]["image"]


def run_intervention(
    model: nn.Module, optimizer: torch.optim.Optimizer,
    common: list[tuple[torch.Tensor, torch.Tensor]], inserted: list[torch.Tensor], *,
    device: torch.device, capture_steps: set[int] = frozenset({1, 5, 20}),
) -> tuple[nn.Module, torch.optim.Optimizer, dict[int, torch.Tensor]]:
    if len(common) != len(inserted):
        raise ValueError("inserted sequence must match frozen minibatch sequence")
    snapshots: dict[int, torch.Tensor] = {}
    model.train()
    for step, ((positive, negative), replacement) in enumerate(zip(common, inserted), 1):
        image = torch.cat([replacement.unsqueeze(0), positive, negative]).to(device)
        label = torch.cat([torch.ones(positive.shape[0] + 1), torch.zeros(negative.shape[0])]).to(device)
        optimizer.zero_grad(set_to_none=True)
        nn.functional.binary_cross_entropy_with_logits(model(image), label).backward()
        optimizer.step()
        if step in capture_steps:
            snapshots[step] = parameter_vector(last_conv_parameters(model)).cpu()
    return model, optimizer, snapshots


def _forward_records(model: nn.Module, records: list[Record], device: torch.device,
                     *, grad: bool) -> torch.Tensor:
    loader = DataLoader(_dataset(records, train=False, seed=0), batch_size=256, shuffle=False)
    values = []
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for batch in loader:
            values.append(model(batch["image"].to(device)))
    return torch.cat(values)


def _accumulate_record_gradient(
    model: nn.Module, records: list[Record], parameters: list[nn.Parameter],
    device: torch.device, objective,
) -> torch.Tensor:
    """Accumulate an exact mean gradient without retaining a fold-sized graph."""
    loader = DataLoader(_dataset(records, train=False, seed=0), batch_size=64, shuffle=False)
    total = torch.zeros(sum(parameter.numel() for parameter in parameters), device=device)
    count = 0
    for batch in loader:
        logits = model(batch["image"].to(device))
        values = objective(logits)
        gradient = torch.autograd.grad(values.sum(), parameters, retain_graph=False)
        total += torch.cat([item.reshape(-1) for item in gradient]).detach()
        count += int(values.numel())
    if count == 0:
        raise ValueError("cannot accumulate an objective over zero records")
    return total / count


def objective_gradients(
    model: nn.Module, hold_pos: list[Record], hold_neg: list[Record],
    parameters: list[nn.Parameter], device: torch.device, *, tail_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact lesion and upper-tail score gradients with bounded GPU memory."""
    model.eval()
    negative_scores = torch.sigmoid(_forward_records(
        model, hold_neg, device, grad=False
    )).cpu()
    threshold = torch.quantile(negative_scores, 1.0 - tail_fraction).to(device)
    tail_count = max(1, int(math.ceil(len(hold_neg) * tail_fraction)))
    tail_indices = torch.topk(negative_scores, tail_count, largest=True).indices.tolist()
    tail_records = [hold_neg[index] for index in tail_indices]
    lesion_gradient = _accumulate_record_gradient(
        model, hold_pos, parameters, device,
        lambda logits: nn.functional.softplus(threshold - torch.sigmoid(logits)),
    )
    tail_gradient = _accumulate_record_gradient(
        model, tail_records, parameters, device, lambda logits: torch.sigmoid(logits),
    )
    return lesion_gradient, tail_gradient


def objective_tensors(
    model: nn.Module, hold_pos: list[Record], hold_neg: list[Record], device: torch.device,
    *, tail_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    negative_logits = _forward_records(model, hold_neg, device, grad=True)
    threshold = torch.quantile(torch.sigmoid(negative_logits.detach()), 1.0 - tail_fraction)
    positive_logits = _forward_records(model, hold_pos, device, grad=True)
    lesion_loss = nn.functional.softplus(threshold - torch.sigmoid(positive_logits)).mean()
    normal_tail_score = upper_cvar(torch.sigmoid(negative_logits), tail_fraction)
    return lesion_loss, normal_tail_score


def objective_values(model: nn.Module, hold_pos: list[Record], hold_neg: list[Record],
                     device: torch.device, *, tail_fraction: float) -> tuple[float, float]:
    model.eval()
    positive_scores = torch.sigmoid(_forward_records(model, hold_pos, device, grad=False))
    negative_scores = torch.sigmoid(_forward_records(model, hold_neg, device, grad=False))
    threshold = torch.quantile(negative_scores, 1.0 - tail_fraction)
    lesion = nn.functional.softplus(threshold - positive_scores).mean()
    tail = upper_cvar(negative_scores, tail_fraction)
    return float(lesion.cpu()), float(tail.cpu())


def response_estimate(
    lesion_gradient: torch.Tensor, tail_gradient: torch.Tensor,
    candidate_vector: torch.Tensor, control_vector: torch.Tensor,
) -> tuple[float, float]:
    displacement = candidate_vector - control_vector
    return (-float(torch.dot(lesion_gradient.cpu(), displacement)),
            float(torch.dot(tail_gradient.cpu(), displacement)))


def spearman(left: Iterable[float], right: Iterable[float]) -> float:
    left_values, right_values = list(left), list(right)
    if len(left_values) < 2 or len(right_values) < 2:
        return 0.0
    left_rank = pd.Series(left_values, dtype=float).rank(method="average")
    right_rank = pd.Series(right_values, dtype=float).rank(method="average")
    value = left_rank.corr(right_rank)
    return float(value) if not pd.isna(value) else 0.0


def evaluate_gate(rows: pd.DataFrame, protocol: dict[str, object]) -> dict[str, object]:
    gate_cfg = protocol["gate"]
    fold_count = int(protocol["cross_fitting"]["folds"])
    safe = rows[(rows["actual_lesion_benefit"] > 0) & (rows["actual_tail_change"] <= 0)]
    stable = safe.groupby("sample_id")["fold"].nunique()
    stable_ids = sorted(stable[stable == fold_count].index.astype(str))
    correlations = {}
    for estimator in ESTIMATORS:
        fold_lesion, fold_tail = [], []
        for _, fold_rows in rows.groupby("fold", sort=True):
            fold_lesion.append(spearman(
                fold_rows[f"{estimator}_lesion"], fold_rows["actual_lesion_benefit"]
            ))
            fold_tail.append(spearman(
                fold_rows[f"{estimator}_tail_change"], fold_rows["actual_tail_change"]
            ))
        lesion, tail = float(np.mean(fold_lesion)), float(np.mean(fold_tail))
        correlations[estimator] = {
            "lesion_spearman": lesion, "tail_spearman": tail,
            "mean_spearman": (lesion + tail) / 2.0,
            "fold_lesion_spearman": fold_lesion,
            "fold_tail_spearman": fold_tail,
        }
    best = max(REPRESENTATION_ESTIMATORS,
               key=lambda name: correlations[name]["mean_spearman"])
    rng = np.random.default_rng(int(gate_cfg["permutation_seed"]))
    permuted_means = []
    for _ in range(int(gate_cfg["permutation_repeats"])):
        shuffled = rows.copy()
        for _, indices in shuffled.groupby("fold").groups.items():
            permutation = rng.permutation(list(indices))
            shuffled.loc[list(indices), f"{best}_lesion"] = rows.loc[permutation, f"{best}_lesion"].to_numpy()
            shuffled.loc[list(indices), f"{best}_tail_change"] = rows.loc[permutation, f"{best}_tail_change"].to_numpy()
        fold_means = []
        for _, fold_rows in shuffled.groupby("fold", sort=True):
            fold_means.append((
                spearman(fold_rows[f"{best}_lesion"], fold_rows["actual_lesion_benefit"])
                + spearman(fold_rows[f"{best}_tail_change"], fold_rows["actual_tail_change"])
            ) / 2.0)
        permuted_means.append(float(np.mean(fold_means)))
    permuted_mean = float(np.mean(permuted_means))
    displacement_nonzero = bool((rows["last_conv_displacement_l2"] > 0).all())
    failures = []
    if len(stable_ids) < int(gate_cfg["minimum_stable_pareto_safe"]):
        failures.append("stable_pareto_safe_candidates_below_minimum")
    best_corr = correlations[best]
    minimum = float(gate_cfg["minimum_coordinate_spearman"])
    if best_corr["lesion_spearman"] < minimum or best_corr["tail_spearman"] < minimum:
        failures.append("representation_estimator_coordinate_spearman_below_minimum")
    gain = best_corr["mean_spearman"] - correlations["classifier_head_ntis_v1"]["mean_spearman"]
    if gain < float(gate_cfg["minimum_mean_gain_over_classifier_head"]):
        failures.append("representation_estimator_gain_over_classifier_head_below_minimum")
    if abs(permuted_mean) > float(gate_cfg["maximum_permuted_mean_correlation"]):
        failures.append("permuted_response_correlation_above_maximum")
    if bool(gate_cfg["require_nonzero_last_conv_displacement"]) and not displacement_nonzero:
        failures.append("zero_last_conv_candidate_control_displacement")
    return {
        "diagnostic_gate_passed": not failures, "failures": failures,
        "candidate_count": int(rows["sample_id"].nunique()),
        "fold_count": fold_count, "stable_pareto_safe_count": len(stable_ids),
        "stable_pareto_safe_ids": stable_ids, "correlations": correlations,
        "best_representation_estimator": best,
        "best_mean_gain_over_classifier_head": gain,
        "permuted_mean_correlation": permuted_mean,
        "permutation_repeats": int(gate_cfg["permutation_repeats"]),
        "last_conv_displacement_nonzero_for_all_pairs": displacement_nonzero,
        "cbis_validation_used": False, "frozen_cbis_test_used": False, "inbreast_used": False,
    }


def write_report(output_dir: Path, rows: pd.DataFrame, gate: dict[str, object],
                 provenance: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output_dir / "candidate_response_scores.csv", index=False)
    (output_dir / "gate_summary.json").write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    correlations = gate["correlations"]
    lines = [
        "# Representation-mediated sign recovery v1", "",
        "Only patient-cross-fitted CBIS train data were used. CBIS validation, frozen test, and INbreast were not used.", "",
        f"Outcome: {'PASS' if gate['diagnostic_gate_passed'] else 'STOP'}.",
        f"Stable Pareto-safe candidates: {gate['stable_pareto_safe_count']}/{gate['candidate_count']}.",
        f"Best representation estimator: {gate['best_representation_estimator']}.",
        f"Mean correlation gain over classifier-head NTIS: {gate['best_mean_gain_over_classifier_head']:+.4f}.",
        f"Permuted mean correlation: {gate['permuted_mean_correlation']:+.4f}.", "",
        "## Correlations", "",
    ]
    for name in ESTIMATORS:
        item = correlations[name]
        lines.append(f"- {name}: lesion={item['lesion_spearman']:+.4f}, tail={item['tail_spearman']:+.4f}, mean={item['mean_spearman']:+.4f}")
    lines += ["", "## Failures", "", "- " + ("\n- ".join(gate["failures"]) if gate["failures"] else "none"), ""]
    (output_dir / "diagnostic_summary.md").write_text("\n".join(lines))
