"""Train-only cross-fitted Normal-Tail Influence Selection (NTIS)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from itertools import combinations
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
from dmgr_medical.patch_models import build_patch_model


@dataclass(frozen=True)
class PatientRecord:
    record: Record
    patient_id: str


def stable_fold(patient_id: str, *, folds: int, seed: int) -> int:
    if folds < 2:
        raise ValueError("folds must be at least 2")
    digest = hashlib.sha256(f"{seed}:{patient_id}".encode()).hexdigest()
    return int(digest[:16], 16) % folds


def load_real_train_records(
    global_manifest: Path, local_manifest: Path, *, image_size: int, crop_seed: int
) -> tuple[list[PatientRecord], list[PatientRecord]]:
    """Load only real CBIS train records and retain patient IDs for cross-fitting."""
    local = pd.read_csv(local_manifest)
    local = local[local["kind"].eq("local") & local["split"].eq("train")].copy()
    global_frame = pd.read_csv(global_manifest)
    global_frame = global_frame[
        global_frame["kind"].eq("global") & global_frame["split"].eq("train")
    ].copy()
    if local.empty or global_frame.empty:
        raise ValueError("both manifests must contain non-empty real train records")
    for name, frame in (("local", local), ("global", global_frame)):
        if "patient_id" not in frame or frame["patient_id"].isna().any():
            raise ValueError(f"{name} train records require complete patient_id")

    positives: list[PatientRecord] = []
    for _, row in local.iterrows():
        path = Path(str(row["image_path"]))
        if not path.is_absolute():
            path = local_manifest.parent / path
        positives.append(PatientRecord(Record(
            image_path=str(path), label=1, source="ntis_real_train_positive",
            crop_top=0, crop_left=0, crop_size=int(row.get("height", image_size)),
            sample_id=str(row["patch_id"]),
        ), str(row["patient_id"])))

    negatives: list[PatientRecord] = []
    for _, row in global_frame.iterrows():
        height, width = int(row.get("height", 256)), int(row.get("width", 256))
        if height < image_size or width < image_size:
            raise ValueError(f"global patch is smaller than crop: {row['image_path']}")
        key = str(row["patch_id"])
        digest = hashlib.sha256(f"{crop_seed}:{key}".encode()).hexdigest()
        value = int(digest[:16], 16)
        top = value % (height - image_size + 1)
        left = (value // 9973) % (width - image_size + 1)
        path = Path(str(row["image_path"]))
        if not path.is_absolute():
            path = global_manifest.parent / path
        negatives.append(PatientRecord(Record(
            image_path=str(path), label=0, source="ntis_real_train_normal",
            crop_top=top, crop_left=left, crop_size=image_size, sample_id=key,
        ), str(row["patient_id"])))
    return positives, negatives


def split_patient_folds(
    positives: list[PatientRecord], negatives: list[PatientRecord], *, folds: int, seed: int
) -> list[tuple[list[Record], list[Record], list[Record], list[Record]]]:
    result = []
    all_records = positives + negatives
    patient_to_fold = {item.patient_id: stable_fold(item.patient_id, folds=folds, seed=seed)
                       for item in all_records}
    for fold in range(folds):
        train_pos = [x.record for x in positives if patient_to_fold[x.patient_id] != fold]
        train_neg = [x.record for x in negatives if patient_to_fold[x.patient_id] != fold]
        hold_pos = [x.record for x in positives if patient_to_fold[x.patient_id] == fold]
        hold_neg = [x.record for x in negatives if patient_to_fold[x.patient_id] == fold]
        if not all((train_pos, train_neg, hold_pos, hold_neg)):
            raise ValueError(f"fold {fold} has an empty class partition")
        train_patients = {x.patient_id for x in all_records if patient_to_fold[x.patient_id] != fold}
        hold_patients = {x.patient_id for x in all_records if patient_to_fold[x.patient_id] == fold}
        if train_patients & hold_patients:
            raise AssertionError("patient overlap in cross-fitting split")
        result.append((train_pos, train_neg, hold_pos, hold_neg))
    return result


def upper_cvar(losses: torch.Tensor, fraction: float) -> torch.Tensor:
    if losses.ndim != 1 or losses.numel() == 0:
        raise ValueError("losses must be a non-empty vector")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    count = max(1, int(math.ceil(losses.numel() * fraction)))
    return torch.topk(losses, count, largest=True).values.mean()


def gradient_vector(loss: torch.Tensor, parameters: Iterable[nn.Parameter]) -> torch.Tensor:
    params = list(parameters)
    grads = torch.autograd.grad(loss, params, retain_graph=False, create_graph=False)
    return torch.cat([grad.reshape(-1) for grad in grads])


def cosine_influence(target_gradient: torch.Tensor, sample_gradient: torch.Tensor) -> float:
    denom = target_gradient.norm() * sample_gradient.norm()
    if float(denom) == 0.0:
        return 0.0
    return float(torch.dot(target_gradient, sample_gradient).div(denom).detach().cpu())


def _dataset(records: list[Record], *, image_size: int, train: bool, seed: int):
    return PatchClassificationDataset(
        records, image_size=image_size, train=train, seed=seed,
        random_horizontal_flip=train, random_translate_px=4 if train else 0,
        random_intensity_shift=0.04 if train else 0.0,
        random_contrast=0.08 if train else 0.0,
        random_noise_std=0.015 if train else 0.0,
        random_gamma_min=1.0, random_gamma_max=1.0,
        photometric_probability=1.0 if train else 0.0,
        negative_photometric_scale=1.0,
    )


def train_probe(
    train_records: list[Record], *, steps: int, batch_size: int, lr: float,
    weight_decay: float, model_seed: int, sampler_seed: int, augmentation_seed: int,
    image_size: int, num_workers: int, device: torch.device,
) -> nn.Module:
    seed_everything(model_seed)
    dataset = _dataset(train_records, image_size=image_size, train=True, seed=augmentation_seed)
    sampler = WeightedRandomSampler(
        class_weights(train_records), num_samples=steps * batch_size, replacement=True,
        generator=torch.Generator().manual_seed(sampler_seed),
    )
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    model = build_patch_model("small_cnn").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    iterator = iter(loader)
    for _ in range(steps):
        batch = next(iterator)
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        criterion(model(image), label).backward()
        optimizer.step()
    return model


def _classifier_parameters(model: nn.Module) -> list[nn.Parameter]:
    if not hasattr(model, "classifier"):
        raise ValueError("NTIS v1 requires SmallPatchCNN.classifier")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    params = list(model.classifier.parameters())
    for parameter in params:
        parameter.requires_grad_(True)
    return params


def _objective_gradient(
    model: nn.Module, records: list[Record], params: list[nn.Parameter], *, image_size: int,
    batch_size: int, num_workers: int, device: torch.device, tail_fraction: float | None = None,
) -> torch.Tensor:
    loader = DataLoader(_dataset(records, image_size=image_size, train=False, seed=0),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers)
    logits, labels = [], []
    for batch in loader:
        logits.append(model(batch["image"].to(device)))
        labels.append(batch["label"].to(device))
    logit = torch.cat(logits)
    label = torch.cat(labels)
    losses = nn.functional.binary_cross_entropy_with_logits(logit, label, reduction="none")
    objective = upper_cvar(losses, tail_fraction) if tail_fraction is not None else losses.mean()
    return gradient_vector(objective, params).detach()


def _normal_logit_threshold(
    model: nn.Module, records: list[Record], *, image_size: int, batch_size: int,
    num_workers: int, device: torch.device, tail_fraction: float,
) -> torch.Tensor:
    loader = DataLoader(_dataset(records, image_size=image_size, train=False, seed=0),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers)
    logits = []
    with torch.no_grad():
        for batch in loader:
            logits.append(model(batch["image"].to(device)))
    values = torch.cat(logits)
    return torch.quantile(values, 1.0 - tail_fraction).detach()


def _lesion_margin_gradient(
    model: nn.Module, records: list[Record], params: list[nn.Parameter], threshold: torch.Tensor, *,
    image_size: int, batch_size: int, num_workers: int, device: torch.device,
) -> torch.Tensor:
    loader = DataLoader(_dataset(records, image_size=image_size, train=False, seed=0),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers)
    logits = [model(batch["image"].to(device)) for batch in loader]
    objective = nn.functional.softplus(threshold - torch.cat(logits)).mean()
    return gradient_vector(objective, params).detach()


def score_fold(
    model: nn.Module, hold_pos: list[Record], hold_neg: list[Record], candidates: list[Record], *,
    image_size: int, eval_batch_size: int, num_workers: int, device: torch.device,
    tail_fraction: float,
) -> list[dict[str, float | str]]:
    model.eval()
    params = _classifier_parameters(model)
    threshold = _normal_logit_threshold(
        model, hold_neg, image_size=image_size, batch_size=eval_batch_size,
        num_workers=num_workers, device=device, tail_fraction=tail_fraction,
    )
    lesion_grad = _lesion_margin_gradient(
        model, hold_pos, params, threshold, image_size=image_size,
        batch_size=eval_batch_size, num_workers=num_workers, device=device,
    )
    tail_grad = _objective_gradient(model, hold_neg, params, image_size=image_size,
        batch_size=eval_batch_size, num_workers=num_workers, device=device,
        tail_fraction=tail_fraction)
    clean_grad = _objective_gradient(model, hold_pos + hold_neg, params, image_size=image_size,
        batch_size=eval_batch_size, num_workers=num_workers, device=device)
    dataset = _dataset(candidates, image_size=image_size, train=False, seed=0)
    result = []
    for index, candidate in enumerate(candidates):
        image = dataset[index]["image"].unsqueeze(0).to(device)
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(image), torch.ones(1, device=device)
        )
        sample_grad = gradient_vector(loss, params).detach()
        result.append({
            "sample_id": candidate.sample_id,
            "lesion_influence": cosine_influence(lesion_grad, sample_grad),
            "normal_tail_influence": cosine_influence(tail_grad, sample_grad),
            "clean_bce_influence": cosine_influence(clean_grad, sample_grad),
        })
    return result


def pairwise_jaccards(sets: list[set[str]]) -> list[float]:
    values = []
    for left, right in combinations(sets, 2):
        union = left | right
        values.append(len(left & right) / len(union) if union else 0.0)
    return values


def aggregate_scores(
    candidate_frame: pd.DataFrame, fold_scores: list[list[dict[str, object]]], *,
    favorable_folds: int, minimum_selected: int, minimum_jaccard: float, seed: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, object]]:
    scored = candidate_frame.copy()
    fold_safe_sets: list[set[str]] = []
    for fold, rows in enumerate(fold_scores):
        frame = pd.DataFrame(rows).set_index("sample_id")
        frame = frame.reindex(scored["sample_id"].astype(str))
        if frame.isna().any().any():
            raise ValueError(f"fold {fold} scores do not match candidate manifest")
        for name in ("lesion_influence", "normal_tail_influence", "clean_bce_influence"):
            scored[f"fold_{fold}_{name}"] = frame[name].to_numpy()
        safe = frame[(frame["lesion_influence"] > 0) & (frame["normal_tail_influence"] > 0)]
        fold_safe_sets.append(set(safe.index.astype(str)))

    for name in ("lesion_influence", "normal_tail_influence", "clean_bce_influence"):
        columns = [f"fold_{fold}_{name}" for fold in range(len(fold_scores))]
        scored[name] = scored[columns].mean(axis=1)
        scored[f"{name}_favorable_folds"] = (scored[columns] > 0).sum(axis=1)
    scored["pareto_favorable_folds"] = sum(
        (scored[f"fold_{fold}_lesion_influence"] > 0)
        & (scored[f"fold_{fold}_normal_tail_influence"] > 0)
        for fold in range(len(fold_scores))
    )
    scored["ntis_selected"] = (
        (scored["pareto_favorable_folds"] >= favorable_folds)
        & (scored["lesion_influence"] > 0)
        & (scored["normal_tail_influence"] > 0)
    )
    scored["selection_reason"] = np.where(scored["ntis_selected"], "pareto_safe", "unstable_or_adverse")
    selected = scored[scored["ntis_selected"]].copy()
    count = len(selected)
    rng = np.random.default_rng(seed)
    random_ids = set(rng.choice(scored["sample_id"].astype(str), size=count, replace=False)) if count else set()
    random_control = scored[scored["sample_id"].astype(str).isin(random_ids)].copy()
    clean_control = scored.nlargest(count, "clean_bce_influence").copy() if count else scored.iloc[:0].copy()

    shuffled = scored.copy()
    shuffled_tail_columns = []
    shuffled_pareto = pd.Series(0, index=shuffled.index, dtype=int)
    for fold in range(len(fold_scores)):
        source = scored[f"fold_{fold}_normal_tail_influence"].to_numpy()
        column = f"fold_{fold}_shuffled_normal_tail_influence"
        shuffled[column] = source[rng.permutation(len(scored))]
        shuffled_tail_columns.append(column)
        shuffled_pareto += (
            (shuffled[f"fold_{fold}_lesion_influence"] > 0) & (shuffled[column] > 0)
        ).astype(int)
    shuffled["shuffled_normal_tail_influence"] = shuffled[shuffled_tail_columns].mean(axis=1)
    shuffled["shuffled_pareto_favorable_folds"] = shuffled_pareto
    shuffled["shuffle_selected"] = (
        (shuffled["shuffled_pareto_favorable_folds"] >= favorable_folds)
        & (shuffled["lesion_influence"] > 0)
        & (shuffled["shuffled_normal_tail_influence"] > 0)
    )
    shuffle_control = shuffled[shuffled["shuffle_selected"]].copy()
    jaccards = pairwise_jaccards(fold_safe_sets)
    mean_jaccard = float(np.mean(jaccards)) if jaccards else 0.0
    gate = {
        "candidate_count": int(len(scored)),
        "selected_count": int(count),
        "random_count": int(len(random_control)),
        "clean_bce_count": int(len(clean_control)),
        "shuffle_count": int(len(shuffle_control)),
        "fold_safe_counts": [len(x) for x in fold_safe_sets],
        "pairwise_fold_jaccards": jaccards,
        "mean_pairwise_fold_jaccard": mean_jaccard,
        "minimum_selected": int(minimum_selected),
        "minimum_mean_pairwise_fold_jaccard": float(minimum_jaccard),
    }
    failures = []
    if count < minimum_selected:
        failures.append("pareto_safe_count_below_minimum")
    if mean_jaccard < minimum_jaccard:
        failures.append("fold_selection_jaccard_below_minimum")
    if len(shuffle_control) == 0:
        failures.append("shuffled_normal_tail_control_is_empty")
    gate["selection_gate_passed"] = not failures
    gate["failures"] = failures
    controls = {
        "ascr_all": scored.copy(), "ntis_pareto_safe": selected,
        "random_count_matched": random_control, "clean_bce_count_matched": clean_control,
        "shuffled_normal_tail": shuffle_control,
    }
    return scored, controls, gate


def load_protocol(path: Path) -> dict[str, object]:
    protocol = yaml.safe_load(path.read_text())
    if protocol["scope"]["frozen_cbis_test_used"] or protocol["scope"]["inbreast_used"]:
        raise ValueError("NTIS selection protocol must not use test or INbreast")
    return protocol


def write_outputs(
    output_dir: Path, scored: pd.DataFrame, controls: dict[str, pd.DataFrame], gate: dict[str, object],
    *, protocol_path: Path, candidate_manifest: Path, probe_hashes: list[str], config: dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": manifest_sha256(protocol_path),
        "candidate_manifest": str(candidate_manifest.resolve()),
        "candidate_manifest_sha256": manifest_sha256(candidate_manifest),
        "probe_state_sha256": probe_hashes,
        "frozen_cbis_test_used": False,
        "inbreast_used": False,
        **config,
    }
    scored["source_manifest_sha256"] = provenance["candidate_manifest_sha256"]
    scored.to_csv(output_dir / "ntis_scores.csv", index=False)
    manifest_columns = list(pd.read_csv(candidate_manifest, nrows=0).columns)
    for name, frame in controls.items():
        frame.loc[:, manifest_columns].to_csv(output_dir / f"{name}_manifest.csv", index=False)
    (output_dir / "selection_gate.json").write_text(json.dumps(gate, indent=2, sort_keys=True))
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True))


def state_dict_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
