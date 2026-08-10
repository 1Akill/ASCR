#!/usr/bin/env python
"""Fit an RCCP residual bank from real CBIS development lesions only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.composition import lesion_mask, read_gray


def _real_residual(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    dilation: int,
    inpaint_radius: int,
) -> tuple[np.ndarray, float, float]:
    annotation = mask > 0
    detected = lesion_mask(image)
    lesion = detected & annotation if annotation.any() else detected
    if not lesion.any():
        lesion = detected
    if not lesion.any():
        raise ValueError("empty lesion mask")
    kernel_size = int(dilation) * 2 + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    support = cv2.dilate(lesion.astype(np.uint8), kernel) > 0
    carrier = cv2.inpaint(
        image.astype(np.uint8),
        support.astype(np.uint8) * 255,
        float(inpaint_radius),
        cv2.INPAINT_TELEA,
    )
    residual = (image.astype(np.float32) - carrier.astype(np.float32)) / 127.5
    residual[~support] = 0.0
    outside = carrier[~support]
    background_std = float(np.std(outside)) if outside.size else 0.0
    return residual.astype(np.float32), float(lesion.sum()), background_std


def _bin(value: float, edges: np.ndarray) -> int:
    return int(np.searchsorted(edges, float(value), side="right"))


def _candidate_keys(density: str, area_bin: int, std_bin: int) -> tuple[str, ...]:
    return (
        f"density={density}|area={area_bin}|std={std_bin}",
        f"density={density}|area={area_bin}",
        f"density={density}",
        "global",
    )


def _fit_group(
    matrix: np.ndarray,
    *,
    variance: float,
    max_rank: int,
    seed: int,
) -> dict[str, np.ndarray | float | int]:
    mean = matrix.mean(axis=0).astype(np.float32)
    scale = matrix.std(axis=0).astype(np.float32)
    scale = np.maximum(scale, 1e-3)
    standardized = (matrix - mean) / scale
    total_variance = float(np.var(standardized, axis=0, ddof=1).sum())
    if not np.isfinite(total_variance) or total_variance <= 1e-8:
        raise ValueError("RCCP group has no usable residual variation")
    available_rank = min(int(max_rank), matrix.shape[0] - 1, matrix.shape[1])
    if available_rank < 1:
        raise ValueError("RCCP group needs at least two samples")
    pca = PCA(
        n_components=available_rank,
        svd_solver="randomized",
        random_state=int(seed),
    )
    pca.fit(standardized)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    if not np.isfinite(cumulative).all():
        raise ValueError("RCCP PCA produced non-finite explained variance")
    rank = min(int(np.searchsorted(cumulative, float(variance)) + 1), available_rank)
    basis = pca.components_[:rank].astype(np.float32)
    rng = np.random.default_rng(int(seed) + 7919)
    random_matrix = rng.standard_normal((matrix.shape[1], rank)).astype(np.float64)
    random_basis = np.linalg.qr(random_matrix, mode="reduced")[0].T.astype(np.float32)
    norms = np.linalg.vector_norm(matrix, axis=1)
    quantiles = np.quantile(norms, np.linspace(0.0, 1.0, 101)).astype(np.float32)
    return {
        "mean": mean,
        "scale": scale,
        "basis": basis,
        "random_basis": random_basis,
        "norm_quantiles": quantiles,
        "rank": rank,
        "explained_variance": float(cumulative[rank - 1]),
    }


def build(args: argparse.Namespace) -> dict[str, object]:
    frame = pd.read_csv(args.manifest)
    required = {"image_path", "mask_path", "split", "breast_density"}
    if missing := required - set(frame.columns):
        raise ValueError(f"real manifest missing columns: {sorted(missing)}")
    frame = frame[frame["split"].astype(str).isin(args.splits)].copy()
    if len(frame) > args.max_samples:
        frame = frame.sample(n=args.max_samples, random_state=args.seed)
    residuals: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    for _, row in frame.sort_values("image_path").iterrows():
        image = read_gray(Path(row["image_path"]))
        mask = read_gray(Path(row["mask_path"]))
        if image.shape != (args.patch_size, args.patch_size) or mask.shape != image.shape:
            continue
        try:
            residual, area, background_std = _real_residual(
                image,
                mask,
                dilation=args.support_dilation,
                inpaint_radius=args.inpaint_radius,
            )
        except ValueError:
            continue
        residuals.append(residual.reshape(-1))
        records.append(
            {
                "density": str(row["breast_density"]),
                "area": area,
                "background_std": background_std,
            }
        )
    if len(residuals) < args.min_group_samples:
        raise ValueError("not enough valid real residuals to fit the global RCCP bank")
    matrix = np.stack(residuals).astype(np.float32)
    area_edges = np.quantile(
        [float(record["area"]) for record in records], [1.0 / 3.0, 2.0 / 3.0]
    )
    std_edges = np.quantile(
        [float(record["background_std"]) for record in records],
        [1.0 / 3.0, 2.0 / 3.0],
    )
    members: dict[str, list[int]] = {"global": list(range(len(records)))}
    for index, record in enumerate(records):
        density = str(record["density"])
        area_bin = _bin(float(record["area"]), area_edges)
        std_bin = _bin(float(record["background_std"]), std_edges)
        for key in _candidate_keys(density, area_bin, std_bin)[:-1]:
            members.setdefault(key, []).append(index)
    members = {
        key: indices
        for key, indices in members.items()
        if key == "global" or len(indices) >= args.min_group_samples
    }
    group_keys = ["global", *sorted(key for key in members if key != "global")]
    arrays: dict[str, np.ndarray] = {}
    group_metadata: list[dict[str, object]] = []
    for group_index, key in enumerate(group_keys):
        fitted = _fit_group(
            matrix[members[key]],
            variance=args.explained_variance,
            max_rank=args.max_rank,
            seed=args.seed + group_index,
        )
        prefix = f"group_{group_index:03d}"
        for name in ("mean", "scale", "basis", "random_basis", "norm_quantiles"):
            arrays[f"{prefix}_{name}"] = np.asarray(fitted[name], dtype=np.float32)
        group_metadata.append(
            {
                "key": key,
                "samples": len(members[key]),
                "rank": int(fitted["rank"]),
                "explained_variance": float(fitted["explained_variance"]),
            }
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    metadata = {
        "format_version": 1,
        "method": "real_reference_carrier_compatible_projection",
        "source_manifest": str(Path(args.manifest).resolve()),
        "splits": list(args.splits),
        "external_data_used": False,
        "patch_size": args.patch_size,
        "support_dilation": args.support_dilation,
        "inpaint_radius": args.inpaint_radius,
        "explained_variance_target": args.explained_variance,
        "max_rank": args.max_rank,
        "area_edges": [float(value) for value in area_edges],
        "background_std_edges": [float(value) for value in std_edges],
        "group_keys": group_keys,
        "groups": group_metadata,
        "valid_samples": len(records),
        "seed": args.seed,
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", dest="splits", action="append", default=[])
    parser.add_argument("--patch-size", type=int, default=80)
    parser.add_argument("--support-dilation", type=int, default=3)
    parser.add_argument("--inpaint-radius", type=int, default=3)
    parser.add_argument("--explained-variance", type=float, default=0.95)
    parser.add_argument("--max-rank", type=int, default=32)
    parser.add_argument("--min-group-samples", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260805)
    args = parser.parse_args()
    if not args.splits:
        args.splits = ["train"]
    if not 0.0 < args.explained_variance <= 1.0:
        parser.error("--explained-variance must be in (0, 1]")
    return args


def main() -> None:
    metadata = build(parse_args())
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
