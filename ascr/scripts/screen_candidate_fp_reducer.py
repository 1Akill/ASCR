#!/usr/bin/env python
"""Screen leakage-aware candidate-level false-positive reducers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import torch
import joblib
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skimage.filters import frangi

from dmgr_medical.evaluation.fp_stratification import appearance_descriptors
from dmgr_medical.evaluation.froc import (
    _load_model,
    _mask_hit,
    _predict_candidates,
    _read_gray,
    _threshold_for_fp,
)


FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)
BASE_FEATURES = (
    "first_logit",
    "mean_intensity",
    "std_intensity",
    "max_intensity",
    "p95_intensity",
    "p99_intensity",
    "laplacian_var",
    "high_frequency_energy",
    "bright_component_count",
    "largest_bright_component_area",
    "frangi_mean",
    "frangi_p95",
    "frangi_max",
)


def patient_in_training_partition(value: object) -> bool:
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10 < 6


def line_descriptors(crop: np.ndarray) -> dict[str, float]:
    unit = crop.astype(np.float32) / 255.0
    response = frangi(unit, sigmas=(1, 2, 3), black_ridges=False)
    return {
        "frangi_mean": float(np.mean(response)),
        "frangi_p95": float(np.quantile(response, 0.95)),
        "frangi_max": float(np.max(response)),
    }


def candidate_rows(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    *,
    dataset: str,
    normal: bool,
    device: torch.device,
    component_cache: dict,
    feature_cache: dict[tuple[str, int, int, int, int], dict[str, float]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _, item in frame.iterrows():
        image_path = Path(str(item["image_path"]))
        image = _read_gray(image_path)
        boxes, scores = _predict_candidates(
            model,
            image,
            image_key=str(image_path),
            crop_size=80,
            stride=32,
            batch_size=512,
            nms_iou=0.3,
            component_filter="light",
            component_cache=component_cache,
            device=device,
        )
        mask = None if normal else _read_gray(Path(str(item["mask_path"]))) > 0
        patient_id = str(item.get("patient_id", item.get("case_id", image_path.stem)))
        sample_id = str(item.get("sample_id", item.get("patch_id", image_path.stem)))
        for candidate_index, (box, score) in enumerate(zip(boxes, scores, strict=True)):
            left, top, right, bottom = box.astype(int)
            crop = image[top:bottom, left:right].astype(np.uint8)
            feature_key = (str(image_path), left, top, right, bottom)
            descriptors = feature_cache.get(feature_key)
            if descriptors is None:
                descriptors = {
                    **appearance_descriptors(crop),
                    **line_descriptors(crop),
                }
                feature_cache[feature_key] = descriptors
            clipped_score = float(np.clip(score, 1e-6, 1.0 - 1e-6))
            rows.append(
                {
                    "dataset": dataset,
                    "is_normal_image": bool(normal),
                    "patient_id": patient_id,
                    "sample_id": sample_id,
                    "image_path": str(image_path),
                    "candidate_index": int(candidate_index),
                    "hit": 0 if normal else int(_mask_hit(box, mask)),
                    "first_score": float(score),
                    "first_logit": float(logit(clipped_score)),
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    **descriptors,
                }
            )
    return rows


def balanced_sample_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels.astype(int), minlength=2).astype(np.float64)
    return np.asarray([len(labels) / (2.0 * counts[int(y)]) for y in labels])


def training_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    source = frame[frame["cbis_partition"].eq("train")].copy()
    positives = source[source["hit"].eq(1)]
    negatives = (
        source[source["hit"].eq(0)]
        .sort_values(["image_path", "first_score"], ascending=[True, False])
        .groupby("image_path", sort=False)
        .head(5)
    )
    return pd.concat([positives, negatives], ignore_index=True)


def fit_reducers(train: pd.DataFrame) -> dict[str, object]:
    features = train.loc[:, BASE_FEATURES].to_numpy(dtype=np.float64)
    labels = train["hit"].to_numpy(dtype=np.int64)
    weights = balanced_sample_weights(labels)
    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000),
    )
    logistic.fit(features, labels)
    tree = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=120,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=0.2,
        random_state=1729,
    )
    tree.fit(features, labels, sample_weight=weights)
    return {"logistic": logistic, "histgb": tree}


def add_reducer_scores(frame: pd.DataFrame, reducers: dict[str, object]) -> pd.DataFrame:
    result = frame.copy()
    features = result.loc[:, BASE_FEATURES].to_numpy(dtype=np.float64)
    for name, model in reducers.items():
        probability = model.predict_proba(features)[:, 1]
        result[name] = probability
        result[f"first_x_{name}"] = result["first_score"] * probability
    return result


def per_image_scores(frame: pd.DataFrame, column: str) -> list[np.ndarray]:
    return [
        group[column].to_numpy(dtype=np.float64)
        for _, group in frame.groupby("image_path", sort=False)
    ]


def evaluate_score(
    frame: pd.DataFrame,
    *,
    score_column: str,
) -> list[dict[str, object]]:
    calibration = frame[
        frame["dataset"].eq("cbis_normal")
        & frame["cbis_partition"].eq("evaluate")
    ]
    calibration_scores = per_image_scores(calibration, score_column)
    rows: list[dict[str, object]] = []
    for target in FP_TARGETS:
        threshold = _threshold_for_fp(calibration_scores, target)
        for dataset, group in frame.groupby("dataset", sort=False):
            if dataset.startswith("cbis_"):
                group = group[group["cbis_partition"].eq("evaluate")]
            image_groups = list(group.groupby("image_path", sort=False))
            if dataset.endswith("normal"):
                counts = np.asarray(
                    [(image[score_column] >= threshold).sum() for _, image in image_groups],
                    dtype=np.float64,
                )
                rows.append(
                    {
                        "score": score_column,
                        "fp_target": target,
                        "dataset": dataset,
                        "fp_per_image": float(counts.mean()),
                        "sensitivity": np.nan,
                        "images": len(counts),
                        "threshold": threshold,
                    }
                )
            else:
                detected = []
                nonlesion = []
                for _, image in image_groups:
                    active = image[score_column].to_numpy() >= threshold
                    hits = image["hit"].to_numpy(dtype=bool)
                    detected.append(int(bool((active & hits).any())))
                    nonlesion.append(int((active & ~hits).sum()))
                rows.append(
                    {
                        "score": score_column,
                        "fp_target": target,
                        "dataset": dataset,
                        "fp_per_image": float(np.mean(nonlesion)),
                        "sensitivity": float(np.mean(detected)),
                        "images": len(detected),
                        "threshold": threshold,
                    }
                )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--group", default="w_o_sparse_hf")
    parser.add_argument("--cbis-global-manifest", type=Path, required=True)
    parser.add_argument("--cbis-positive-manifest", type=Path, required=True)
    parser.add_argument("--inbreast-positive-manifest", type=Path, required=True)
    parser.add_argument("--inbreast-normal-manifest", type=Path, required=True)
    parser.add_argument("--vindr-positive-manifest", type=Path, required=True)
    parser.add_argument("--vindr-normal-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--feature-cache",
        type=Path,
        help="Optional persistent cache for image-window appearance descriptors.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = _load_model(args.run_dir / args.group / "model.pt", device)
    cbis_normal = pd.read_csv(args.cbis_global_manifest)
    cbis_normal = cbis_normal[
        cbis_normal["kind"].eq("global") & cbis_normal["split"].eq("val")
    ]
    specifications = [
        ("cbis_normal", cbis_normal, True),
        ("cbis_positive", pd.read_csv(args.cbis_positive_manifest), False),
        ("inbreast_normal", pd.read_csv(args.inbreast_normal_manifest), True),
        ("inbreast_positive", pd.read_csv(args.inbreast_positive_manifest), False),
        ("vindr_normal", pd.read_csv(args.vindr_normal_manifest), True),
        ("vindr_positive", pd.read_csv(args.vindr_positive_manifest), False),
    ]
    cache: dict = {}
    feature_cache: dict[tuple[str, int, int, int, int], dict[str, float]] = {}
    if args.feature_cache is not None and args.feature_cache.is_file():
        feature_cache = joblib.load(args.feature_cache)
        print(f"Loaded {len(feature_cache)} cached window descriptors", flush=True)
    rows: list[dict[str, object]] = []
    for dataset, frame, normal in specifications:
        print(f"Mining {dataset}: {len(frame)} images", flush=True)
        rows.extend(
            candidate_rows(
                model,
                frame,
                dataset=dataset,
                normal=normal,
                device=device,
                component_cache=cache,
                feature_cache=feature_cache,
            )
        )
    if args.feature_cache is not None:
        args.feature_cache.parent.mkdir(parents=True, exist_ok=True)
        temporary_cache = args.feature_cache.with_suffix(args.feature_cache.suffix + ".tmp")
        joblib.dump(feature_cache, temporary_cache, compress=3)
        temporary_cache.replace(args.feature_cache)
        print(f"Saved {len(feature_cache)} cached window descriptors", flush=True)
    candidates = pd.DataFrame(rows)
    candidates["cbis_partition"] = "external"
    cbis = candidates["dataset"].str.startswith("cbis_")
    candidates.loc[cbis, "cbis_partition"] = candidates.loc[cbis, "patient_id"].map(
        lambda value: "train" if patient_in_training_partition(value) else "evaluate"
    )
    train = training_candidates(candidates)
    reducers = fit_reducers(train)
    scored = add_reducer_scores(candidates, reducers)
    scored.to_csv(args.output_dir / "candidate_scores.csv", index=False)
    metric_rows: list[dict[str, object]] = []
    score_columns = [
        "first_score",
        "logistic",
        "first_x_logistic",
        "histgb",
        "first_x_histgb",
    ]
    for score_column in score_columns:
        metric_rows.extend(evaluate_score(scored, score_column=score_column))
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.output_dir / "froc_metrics.csv", index=False)
    summary = (
        metrics.groupby(["score", "dataset"], as_index=False)
        .agg(
            cpm=("sensitivity", "mean"),
            mean_fp=("fp_per_image", "mean"),
        )
    )
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "features": list(BASE_FEATURES),
                "fp_targets": list(FP_TARGETS),
                "partition": "SHA256(patient_id) mod 10 < 6 trains reducer",
                "negative_candidates_per_training_image": 5,
                "training_candidates": len(train),
                "training_positive_candidates": int(train["hit"].sum()),
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
