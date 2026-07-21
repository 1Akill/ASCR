#!/usr/bin/env python
"""Run the locked, validation-only ASCR mechanism ablation in explicit stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.ascr_pipeline import run as generate_ascr
from dmgr_medical.evaluation.mechanism_audit import audit
from scripts.calibrate_ascr_signal import calibrate_manifest


SCRIPT_DIR = Path(__file__).resolve().parent
GENERATED_GROUPS = (
    "single_local_repaint",
    "local_posthoc",
    "global_local_no_grad",
)
NEGATIVE_CONTROLS = ("global_only_repaint",)
FORMAL_GROUPS = (*GENERATED_GROUPS, "ascr")
PATH_KEYS = {
    "global_checkpoint", "local_checkpoint", "background_dir", "local_dir",
    "background_manifest", "local_manifest", "pair_manifest", "output_dir",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol(path: Path) -> dict[str, Any]:
    protocol = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(protocol, dict):
        raise ValueError("protocol must be a YAML mapping")
    if protocol.get("status") != "ready_to_run":
        raise ValueError("protocol status must be ready_to_run")
    if protocol.get("evaluation_scope") != "validation_only":
        raise ValueError("mechanism ablation must remain validation_only")
    if tuple(protocol.get("formal_groups", [])) != FORMAL_GROUPS:
        raise ValueError(f"formal_groups must be {list(FORMAL_GROUPS)}")
    if protocol.get("evaluation", {}).get("fp_targets") != [0.25, 0.5, 1.0, 2.0, 4.0]:
        raise ValueError("the five locked FROC targets changed")
    serialized = json.dumps(protocol, sort_keys=True).lower()
    for token in protocol.get("execution_gate", {}).get("forbidden_path_tokens", []):
        # The token list and human-readable description necessarily name the
        # forbidden datasets; inspect path-valued fields separately below.
        for key, value in _path_values(protocol):
            if str(token).lower() in value.lower():
                raise ValueError(f"forbidden path token {token!r} in {key}: {value}")
    del serialized
    _verify_hashes(protocol["inputs"])
    return protocol


def _path_values(value: Any, prefix: str = "") -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if key.endswith(("path", "manifest", "checkpoint", "dir", "root")) and isinstance(child, str):
                rows.append((name, child))
            rows.extend(_path_values(child, name))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            rows.extend(_path_values(child, f"{prefix}[{index}]"))
    return rows


def _verify_hashes(inputs: dict[str, Any]) -> None:
    for key, expected in inputs.items():
        if not key.endswith("_sha256"):
            continue
        source_key = key.removesuffix("_sha256")
        path = Path(inputs[source_key])
        if not path.is_file():
            raise FileNotFoundError(f"locked input is missing: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {source_key}: {actual} != {expected}")


def _namespace(values: dict[str, Any]) -> argparse.Namespace:
    converted = dict(values)
    for key in PATH_KEYS:
        if key in converted and converted[key] is not None:
            converted[key] = Path(converted[key])
    return argparse.Namespace(**converted)


def _output_root(protocol: dict[str, Any], override: Path | None) -> Path:
    return override or Path(protocol["output_root"])


def generation_stage(protocol: dict[str, Any], root: Path, overwrite: bool) -> None:
    for group in (*GENERATED_GROUPS, *NEGATIVE_CONTROLS):
        values = dict(protocol["generation"])
        values.update(
            injection_mode=group,
            output_dir=root / "generation" / group,
            overwrite=overwrite,
        )
        result = generate_ascr(_namespace(values))
        print(f"generated {group}: {result['manifest']}", flush=True)


def calibration_stage(protocol: dict[str, Any], root: Path) -> None:
    real_manifest = Path(protocol["inputs"]["local_manifest"])
    for group in GENERATED_GROUPS:
        source = root / "generation" / group / "manifest.csv"
        destination = root / "calibrated" / group
        if not source.is_file():
            raise FileNotFoundError(f"generate stage has not completed: {source}")
        calibrate_manifest(real_manifest, source, destination)
        print(f"calibrated {group}: {destination / 'calibrated_manifest.csv'}", flush=True)


def audit_stage(protocol: dict[str, Any], root: Path) -> None:
    manifests = {
        group: root / "calibrated" / group / "calibrated_manifest.csv"
        for group in GENERATED_GROUPS
    }
    manifests["ascr"] = Path(protocol["inputs"]["canonical_ascr_manifest"])
    manifests["global_only_repaint"] = (
        root / "generation" / "global_only_repaint" / "manifest.csv"
    )
    result = audit(
        manifests=manifests,
        pair_reference=Path(protocol["inputs"]["pair_reference"]),
        real_local_manifest=Path(protocol["inputs"]["local_manifest"]),
        output_dir=root / "audit",
        limit=int(protocol["count"]),
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


def training_command(
    protocol: dict[str, Any], root: Path, seed: int, device: str, workers: int
) -> tuple[str, ...]:
    inputs = protocol["inputs"]
    cfg = protocol["downstream"]
    command = [
        sys.executable, str(SCRIPT_DIR / "train_downstream_patch_classifier.py"),
        "--global-manifest", inputs["global_manifest"],
        "--local-manifest", inputs["local_manifest"],
        "--copy-paste-manifest", inputs["copy_paste_manifest"],
        "--simple-insert-manifest", inputs["simple_insert_manifest"],
        "--ascr-manifest", inputs["canonical_ascr_manifest"],
        "--output-dir", str(root / "downstream" / f"seed{seed}"),
        "--synthetic-limit", str(cfg["synthetic_limit"]),
        "--steps", str(cfg["steps"]), "--batch-size", str(cfg["batch_size"]),
        "--eval-batch-size", str(cfg["eval_batch_size"]),
        "--lr", str(cfg["lr"]), "--weight-decay", str(cfg["weight_decay"]),
        "--seed", str(cfg["sampler_seed"]), "--model-seed", str(seed),
        "--sampler-seed", str(cfg["sampler_seed"]),
        "--augmentation-seed", str(cfg["augmentation_seed"]),
        "--negative-crop-seed", str(cfg["negative_crop_seed"]),
        "--random-translate-px", str(cfg["random_translate_px"]),
        "--random-intensity-shift", str(cfg["random_intensity_shift"]),
        "--random-contrast", str(cfg["random_contrast"]),
        "--random-noise-std", str(cfg["random_noise_std"]),
        "--random-gamma-min", str(cfg["random_gamma_min"]),
        "--random-gamma-max", str(cfg["random_gamma_max"]),
        "--photometric-probability", str(cfg["photometric_probability"]),
        "--negative-photometric-scale", str(cfg["negative_photometric_scale"]),
        "--num-workers", str(workers), "--device", device,
    ]
    for group in GENERATED_GROUPS:
        manifest = root / "calibrated" / group / "calibrated_manifest.csv"
        command += ["--extra-synthetic-manifest", f"{group}={manifest}"]
    for group in FORMAL_GROUPS:
        command += ["--include-group", group]
    return tuple(command)


def froc_command(
    protocol: dict[str, Any], root: Path, device: str
) -> tuple[str, ...]:
    inputs, cfg = protocol["inputs"], protocol["evaluation"]
    command = [
        sys.executable, str(SCRIPT_DIR / "evaluate_froc.py"),
        "--global-manifest", inputs["global_manifest"],
        "--normal-split", cfg["normal_split"],
        "--positive-manifest", f"cbis_val={inputs['cbis_val_positive_manifest']}",
        "--main-dataset", cfg["main_dataset"],
        "--output-dir", str(root / "froc"),
        "--crop-size", str(cfg["crop_size"]), "--stride", str(cfg["stride"]),
        "--batch-size", "512", "--nms-iou", str(cfg["nms_iou"]),
        "--component-filter", cfg["component_filter"], "--device", device,
    ]
    for seed in protocol["downstream"]["model_seeds"]:
        command += ["--run-dir", str(root / "downstream" / f"seed{seed}")]
    for target in cfg["fp_targets"]:
        command += ["--fp-target", str(target)]
    for group in FORMAL_GROUPS:
        command += ["--group", group]
    return tuple(command)


def _run(command: tuple[str, ...], dry_run: bool) -> None:
    print(shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def analysis_stage(protocol: dict[str, Any], root: Path) -> None:
    metrics_path = root / "froc" / "froc_metrics.csv"
    frame = pd.read_csv(metrics_path)
    selected = frame[
        frame["dataset"].eq(protocol["evaluation"]["main_dataset"])
        & frame["dataset_type"].eq("positive")
        & frame["group"].isin(FORMAL_GROUPS)
        & frame["fp_target"].isin(protocol["evaluation"]["fp_targets"])
    ].copy()
    cpm = selected.groupby(["seed", "group"], as_index=False)["sensitivity"].mean()
    cpm = cpm.rename(columns={"sensitivity": "cpm"})
    pivot = cpm.pivot(index="seed", columns="group", values="cpm")
    missing = set(FORMAL_GROUPS) - set(pivot.columns)
    if missing or pivot[list(FORMAL_GROUPS)].isna().any().any():
        raise ValueError(f"incomplete five-seed FROC results; missing groups={sorted(missing)}")
    rows: list[dict[str, Any]] = []
    for group in GENERATED_GROUPS:
        delta = (pivot["ascr"] - pivot[group]).to_numpy(dtype=float)
        sem = stats.sem(delta) if len(delta) > 1 else 0.0
        half = float(stats.t.ppf(0.975, len(delta) - 1) * sem) if len(delta) > 1 else 0.0
        mean = float(delta.mean())
        rows.append({
            "contrast": f"ascr_minus_{group}",
            "n_seeds": len(delta), "mean_delta_cpm": mean,
            "ci95_low": mean - half, "ci95_high": mean + half,
            "p_two_sided": float(stats.ttest_1samp(delta, 0.0).pvalue),
            "ascr_wins": int((delta > 0).sum()),
            "claim_status": "supported" if mean - half > 0 else "inconclusive_or_not_supported",
        })
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    cpm.to_csv(output / "per_seed_cpm.csv", index=False)
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(output / "paired_mechanism_comparisons.csv", index=False)
    headers = list(comparisons.columns)
    markdown_rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in comparisons.iterrows():
        markdown_rows.append(
            "| "
            + " | ".join(
                f"{row[name]:.6g}" if isinstance(row[name], (float, np.floating)) else str(row[name])
                for name in headers
            )
            + " |"
        )
    lines = [
        "# ASCR 机制消融结果", "",
        "这里只使用 CBIS validation。结论不覆盖冻结测试结果。", "",
        *markdown_rows, "",
        "判定规则：ASCR 相对消融组的配对 CPM 差值 95% CI 下界大于 0，才记为 supported。", "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(comparisons.to_string(index=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("generate", "calibrate", "audit", "train", "froc", "analyze"),
        required=True,
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args.protocol)
    root = _output_root(protocol, args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "generate":
        if args.dry_run:
            for group in (*GENERATED_GROUPS, *NEGATIVE_CONTROLS):
                print(f"generate {group} -> {root / 'generation' / group}")
        else:
            generation_stage(protocol, root, args.overwrite)
    elif args.stage == "calibrate":
        calibration_stage(protocol, root)
    elif args.stage == "audit":
        audit_stage(protocol, root)
    elif args.stage == "train":
        if args.model_seed is None:
            raise ValueError("--stage train requires --model-seed")
        if args.model_seed not in protocol["downstream"]["model_seeds"]:
            raise ValueError("model seed is not locked by the protocol")
        _run(training_command(protocol, root, args.model_seed, args.device, args.num_workers), args.dry_run)
    elif args.stage == "froc":
        _run(froc_command(protocol, root, args.device), args.dry_run)
    else:
        analysis_stage(protocol, root)


if __name__ == "__main__":
    main()
