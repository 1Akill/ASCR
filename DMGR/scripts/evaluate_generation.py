#!/usr/bin/env python
"""Evaluate Global and Local generated medical-image patches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401
from dmgr_medical.quality import (
    compare_distributions,
    screen_nearest_neighbors,
    summarize_distribution,
)


LIMITATION = (
    "这些指标用于生成质量筛查，不证明临床真实性、病灶诊断价值或隐私泄漏；"
    "最终结论需要人工影像复核和后续下游实验。"
)
_MANIFEST_COLUMNS = {"kind", "split", "image_path"}
_METADATA_FIELDS = (
    "source_checkpoint",
    "source_sha256",
    "step",
    "seed",
    "ddim_steps",
    "sample_shape",
)


def _load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a grayscale image: {path}")
    return array


def _manifest_paths(manifest: Path, kind: str, split: str) -> list[Path]:
    frame = pd.read_csv(manifest)
    missing = _MANIFEST_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    selected = frame.loc[
        (frame["kind"] == kind) & (frame["split"] == split), "image_path"
    ]
    if selected.empty:
        raise ValueError(f"Manifest has no {kind!r} rows for split {split!r}")

    paths = []
    for value in selected:
        path = Path(str(value))
        if not path.is_absolute():
            path = manifest.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image does not exist: {path}")
        paths.append(path)
    return paths


def _load_metadata(samples_dir: Path) -> dict[str, Any]:
    metadata_path = samples_dir.parent / "metadata.json"
    if not metadata_path.is_file():
        return {}
    value = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Sample metadata must be a JSON object: {metadata_path}")
    return {field: value[field] for field in _METADATA_FIELDS if field in value}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _plot_intensity(
    generated: dict[str, Any], validation: dict[str, Any], destination: Path
) -> None:
    bins = np.linspace(0.0, 1.0, len(generated["intensity_cdf"]))
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(bins, generated["intensity_cdf"], label="Generated")
    axis.plot(bins, validation["intensity_cdf"], label="Validation")
    axis.set(xlabel="Normalized intensity", ylabel="CDF", title="Intensity CDF")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def _plot_spectrum(
    generated: dict[str, Any], validation: dict[str, Any], destination: Path
) -> None:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(generated["radial_log_power_mean"], label="Generated")
    axis.plot(validation["radial_log_power_mean"], label="Validation")
    axis.set(
        xlabel="Radial frequency bin",
        ylabel="Mean log power",
        title="Radial log-power spectrum",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def _plot_nearest_neighbors(
    matches: list[dict[str, Any]],
    generated_by_name: dict[str, np.ndarray],
    training_by_name: dict[str, np.ndarray],
    destination: Path,
) -> None:
    selected = sorted(matches, key=lambda match: match["distance"])[:16]
    pair_count = len(selected)
    figure, axes = plt.subplots(
        2,
        pair_count,
        figsize=(max(6.0, pair_count * 2.0), 4.5),
        squeeze=False,
    )
    for column, match in enumerate(selected):
        generated_axis = axes[0, column]
        training_axis = axes[1, column]
        generated_axis.imshow(
            generated_by_name[match["generated_name"]], cmap="gray"
        )
        training_axis.imshow(
            training_by_name[match["training_name"]], cmap="gray"
        )
        generated_axis.set_title(Path(match["generated_name"]).name, fontsize=7)
        training_axis.set_title(f"d={match['distance']:.6g}", fontsize=7)
        generated_axis.axis("off")
        training_axis.axis("off")
    axes[0, 0].set_ylabel("Generated")
    axes[1, 0].set_ylabel("Training")
    figure.suptitle(f"{pair_count} closest generated/training pairs")
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def _render_branch_report(result: dict[str, Any]) -> str:
    metadata = result["metadata"]
    generated_metrics = result["generated_metrics"]
    validation_metrics = result["validation_metrics"]
    comparison = result["comparison"]
    lines = [
        f"# {result['kind'].title()} 生成质量筛查",
        "",
        "## 分支、样本与 checkpoint 元数据",
        "",
        f"- 分支：`{result['kind']}`",
        f"- 生成样本数：{result['sample_count']}",
        f"- checkpoint：`{metadata.get('source_checkpoint', '未提供')}`",
        f"- checkpoint step：{metadata.get('step', '未提供')}",
        f"- seed：{metadata.get('seed', '未提供')}",
        f"- DDIM steps：{metadata.get('ddim_steps', '未提供')}",
        "",
        "## 生成样本与验证集指标",
        "",
        "| 指标 | Generated mean | Validation mean | Robust shift |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in generated_metrics:
        lines.append(
            f"| `{name}` | {generated_metrics[name]['mean']:.6g} | "
            f"{validation_metrics[name]['mean']:.6g} | "
            f"{comparison[f'{name}_z_shift']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## 分布距离",
            "",
            "| 指标 | 数值 |",
            "| --- | ---: |",
            f"| Intensity CDF L1 | {comparison['intensity_cdf_l1']:.6g} |",
            "| Radial log-spectrum MAE | "
            f"{comparison['radial_log_spectrum_mae']:.6g} |",
            "",
            "## 风险标记计数",
            "",
            f"- 周期性风险：{result['flags']['periodicity_count']}",
            f"- 重复风险：{result['flags']['repetition_count']}",
            f"- 记忆风险：{result['flags']['memorization_count']}",
            "",
            "## 限制",
            "",
            LIMITATION,
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_branch(
    kind: str,
    samples_dir: Path,
    manifest: Path,
    output_dir: Path,
    expected_count: int = 64,
) -> dict[str, Any]:
    """Evaluate one generated branch and write JSON, Markdown, and plots."""
    if kind not in {"global", "local"}:
        raise ValueError("kind must be 'global' or 'local'")
    if isinstance(expected_count, bool) or not isinstance(expected_count, int):
        raise ValueError("expected_count must be a positive int")
    if expected_count <= 0:
        raise ValueError("expected_count must be a positive int")

    samples_dir = Path(samples_dir)
    manifest = Path(manifest)
    output_dir = Path(output_dir)
    generated_paths = sorted(samples_dir.glob("*.png"))
    if len(generated_paths) != expected_count:
        raise ValueError(
            f"Expected {expected_count} generated PNG files, "
            f"found {len(generated_paths)} in {samples_dir}"
        )

    training_paths = _manifest_paths(manifest, kind, "train")
    validation_paths = _manifest_paths(manifest, kind, "val")
    generated_images = [_load_image(path) for path in generated_paths]
    training_images = [_load_image(path) for path in training_paths]
    validation_images = [_load_image(path) for path in validation_paths]
    generated_names = [str(path) for path in generated_paths]
    training_names = [str(path) for path in training_paths]

    generated_summary = summarize_distribution(generated_images, kind)
    validation_summary = summarize_distribution(validation_images, kind)
    comparison = compare_distributions(generated_summary, validation_summary)
    screening = screen_nearest_neighbors(
        generated_images,
        validation_images,
        training_images,
        generated_names,
        training_names,
    )

    periodic_threshold = validation_summary["metrics"]["periodic_peak_ratio"][
        "p95"
    ]
    periodicity_names = [
        name
        for name, row in zip(
            generated_names, generated_summary["rows"], strict=True
        )
        if row["periodic_peak_ratio"] > periodic_threshold
    ]
    memorization_matches = [
        match for match in screening["matches"] if match["suspicious"]
    ]
    flags = {
        "periodicity_count": len(periodicity_names),
        "repetition_count": len(screening["duplicate_pairs"]),
        "memorization_count": len(memorization_matches),
    }
    result = {
        "kind": kind,
        "sample_count": len(generated_images),
        "metadata": _load_metadata(samples_dir),
        "generated_metrics": generated_summary["metrics"],
        "validation_metrics": validation_summary["metrics"],
        "comparison": comparison,
        "nearest_neighbor_screen": screening,
        "flags": flags,
        "flagged_samples": {
            "periodicity": periodicity_names,
            "repetition": screening["duplicate_pairs"],
            "memorization": memorization_matches,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "metrics.json", result)
    (output_dir / "report.md").write_text(
        _render_branch_report(result), encoding="utf-8"
    )
    _plot_intensity(
        generated_summary, validation_summary, output_dir / "intensity.png"
    )
    _plot_spectrum(
        generated_summary, validation_summary, output_dir / "spectrum.png"
    )
    _plot_nearest_neighbors(
        screening["matches"],
        dict(zip(generated_names, generated_images, strict=True)),
        dict(zip(training_names, training_images, strict=True)),
        output_dir / "nearest_neighbors.png",
    )
    return result


def _render_combined_report(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# CBIS-DDSM 生成质量筛查",
        "",
        "| 分支 | 样本数 | checkpoint | step | 周期性风险 | 重复风险 | 记忆风险 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for kind, result in results.items():
        metadata = result["metadata"]
        flags = result["flags"]
        lines.append(
            f"| {kind} | {result['sample_count']} | "
            f"`{metadata.get('source_checkpoint', '未提供')}` | "
            f"{metadata.get('step', '未提供')} | "
            f"{flags['periodicity_count']} | {flags['repetition_count']} | "
            f"{flags['memorization_count']} |"
        )
    lines.extend(
        [
            "",
            "分支明细与图像：[`global/`](global/report.md)、"
            "[`local/`](local/report.md)。",
            "",
            "## 限制",
            "",
            LIMITATION,
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--global-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--expected-count",
        type=int,
        default=64,
        help="Expected generated PNG count per branch; use 64-100 for validation runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    results = {
        "global": evaluate_branch(
            "global",
            args.global_dir / "samples",
            args.manifest,
            output_dir / "global",
            expected_count=args.expected_count,
        ),
        "local": evaluate_branch(
            "local",
            args.local_dir / "samples",
            args.manifest,
            output_dir / "local",
            expected_count=args.expected_count,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "metrics.json", results)
    (output_dir / "report.md").write_text(
        _render_combined_report(results), encoding="utf-8"
    )
    print(f"Saved combined evaluation report to {output_dir}")


if __name__ == "__main__":
    main()
