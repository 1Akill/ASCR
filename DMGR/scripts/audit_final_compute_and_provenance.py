#!/usr/bin/env python
"""Build the locked compute-cost table and final experiment provenance bundle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml


REPO = Path(__file__).resolve().parents[1]
CODE_ROOT = REPO.parent
TABLE_ROOT = CODE_ROOT / "docs/tables"
REPORT_PATH = CODE_ROOT / "docs/experiments/FINAL_COMPUTE_COST_AND_PROVENANCE_REPORT_2026-07-20.md"
PROVENANCE_ROOT = REPO / "experiments/final_provenance_v1"

ASCR_LOCK = REPO / "confs/ascr_repaired_final_lock_v1.yml"
ASCR_PROTOCOL = REPO / "confs/ascr_mechanism_ablation_v1.yml"
SOTA_LOCK = REPO / "confs/sota_comparison_v1.yml"

GCDM_LOG = Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/training_v1/train_20k.log")
GCDM_INFERENCE_LOG = Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/locked_outputs/step5000/inference.log")
LEFUSION_LOG = Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/train_20k.log")
LEFUSION_INFERENCE_LOG = Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/locked_outputs/step15000/inference.log")

DIFFUSION_BUFFERS = {
    "betas", "alphas_cumprod", "alphas_cumprod_prev", "sqrt_alphas_cumprod",
    "sqrt_one_minus_alphas_cumprod", "log_one_minus_alphas_cumprod",
    "sqrt_recip_alphas_cumprod", "sqrt_recipm1_alphas_cumprod",
    "posterior_variance", "posterior_log_variance_clipped",
    "posterior_mean_coef1", "posterior_mean_coef2",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def yaml_file(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping in {path}")
    return value


def stat_birth_seconds(path: Path) -> int:
    result = subprocess.run(
        ["stat", "--format=%W", str(path)], check=True, text=True,
        stdout=subprocess.PIPE,
    )
    value = int(result.stdout.strip())
    if value <= 0:
        raise ValueError(f"birth time is unavailable for {path}")
    return value


def elapsed_hours(start: Path, end: Path, *, end_birth: bool = True) -> float:
    start_seconds = stat_birth_seconds(start)
    end_seconds = stat_birth_seconds(end) if end_birth else int(end.stat().st_mtime)
    return (end_seconds - start_seconds) / 3600.0


def inference_seconds_per_output(log: Path, count: int = 66) -> float:
    elapsed = log.stat().st_mtime - stat_birth_seconds(log)
    if elapsed <= 0:
        raise ValueError(f"invalid retained inference-log interval: {log}")
    return elapsed / count


def load_state(path: Path, key: str) -> Mapping[str, torch.Tensor]:
    try:
        package = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        package = torch.load(path, map_location="cpu", weights_only=False)
    state = package[key]
    if not isinstance(state, Mapping):
        raise ValueError(f"{path}:{key} is not a state mapping")
    return state


def count_state_elements(state: Mapping[str, Any], predicate: Any | None = None) -> int:
    return sum(
        value.numel()
        for name, value in state.items()
        if torch.is_tensor(value) and (predicate is None or predicate(name))
    )


def parameter_counts(ascr_protocol: Mapping[str, Any], sota: Mapping[str, Any]) -> dict[str, int]:
    global_state = load_state(Path(ascr_protocol["inputs"]["global_checkpoint"]), "ema")
    local_state = load_state(Path(ascr_protocol["inputs"]["local_checkpoint"]), "ema")
    lefusion_path = Path(sota["methods"]["lefusion"]["trained_checkpoints"][15000]["path"])
    lefusion_state = load_state(lefusion_path, "ema")
    gcdm_path = Path(sota["methods"]["gcdm"]["checkpoint_selection"]["checkpoint"])
    gcdm_state = load_state(gcdm_path, "state_dict")

    def lefusion_parameter(name: str) -> bool:
        return name not in DIFFUSION_BUFFERS and not name.endswith("rotary_emb.freqs")

    def gcdm_active_parameter(name: str) -> bool:
        return name.startswith(("model.", "cond_stage_model.", "first_stage_model.", "cc_projection."))

    return {
        "ascr_global": count_state_elements(global_state),
        "ascr_local": count_state_elements(local_state),
        "ascr_total": count_state_elements(global_state) + count_state_elements(local_state),
        "lefusion": count_state_elements(lefusion_state, lefusion_parameter),
        "gcdm": count_state_elements(gcdm_state, gcdm_active_parameter),
    }


def compute_rows() -> list[dict[str, Any]]:
    ascr_protocol = yaml_file(ASCR_PROTOCOL)
    sota = yaml_file(SOTA_LOCK)
    counts = parameter_counts(ascr_protocol, sota)
    gcdm_checkpoint = Path(sota["methods"]["gcdm"]["checkpoint_selection"]["checkpoint"])
    lefusion_checkpoint = Path(sota["methods"]["lefusion"]["trained_checkpoints"][15000]["path"])
    shared = {
        "gpu": "1× NVIDIA GeForce RTX 3090 (24 GiB)",
        "downstream_models": 5,
        "downstream_steps_total": 4000,
        "peak_gpu_memory_mib": None,
    }
    return [
        {
            "method": "Repaired ASCR (step=0.20)",
            "active_generator_parameters": counts["ascr_total"],
            "parameter_detail": f"Global {counts['ascr_global']}; Local {counts['ascr_local']}",
            "selected_training_steps": "Global 50000 + Local 30000",
            "retained_training_gpu_hours": None,
            "full_attempt_gpu_hours": None,
            "locked_inference_seconds_per_output": None,
            "sampling_schedule": "1000 coupled reverse steps; Global+Local forward each step",
            "cost_evidence": "Checkpoint steps and parameter tensors are recoverable; original wall-time, peak-memory, and generation timing logs were not retained.",
            **shared,
        },
        {
            "method": "LeFusion 15k (RePaint 2×2)",
            "active_generator_parameters": counts["lefusion"],
            "parameter_detail": "EMA inference network; diffusion and rotary buffers excluded",
            "selected_training_steps": "15000",
            "retained_training_gpu_hours": elapsed_hours(LEFUSION_LOG, lefusion_checkpoint),
            "full_attempt_gpu_hours": elapsed_hours(LEFUSION_LOG, LEFUSION_LOG, end_birth=False),
            "locked_inference_seconds_per_output": inference_seconds_per_output(LEFUSION_INFERENCE_LOG),
            "sampling_schedule": "300 diffusion steps; RePaint jump_length=2, jump_n_sample=2",
            "cost_evidence": "Filesystem birth/finish times of the retained single-GPU training and 66-output inference logs; inference includes initialization and I/O.",
            **shared,
        },
        {
            "method": "GCDM 5k (last finite)",
            "active_generator_parameters": counts["gcdm"],
            "parameter_detail": "UNet + CLIP image encoder + VAE + conditioning projection; EMA shadow excluded",
            "selected_training_steps": "5000 (planned 20000; nonfinite from step 5812)",
            "retained_training_gpu_hours": elapsed_hours(GCDM_LOG, gcdm_checkpoint),
            "full_attempt_gpu_hours": elapsed_hours(GCDM_LOG, GCDM_LOG, end_birth=False),
            "locked_inference_seconds_per_output": inference_seconds_per_output(GCDM_INFERENCE_LOG),
            "sampling_schedule": "49 implemented DDIM timesteps (50 requested), guidance=3.0, eta=1.0",
            "cost_evidence": "Filesystem birth/finish times of the retained single-GPU training and 66-output inference logs; full attempt failed numerically and inference includes initialization and I/O.",
            **shared,
        },
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_escape(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("×", r"$\times$")):
        text = text.replace(old, new)
    return text


def write_cost_latex(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{tabular}{lrrrrl}", r"\toprule",
        r"Method & Parameters & Train steps & GPU h & s/output & Downstream steps \\",
        r"\midrule",
    ]
    for row in rows:
        gpu_hours = row["retained_training_gpu_hours"]
        seconds = row["locked_inference_seconds_per_output"]
        lines.append(
            f"{latex_escape(row['method'])} & {row['active_generator_parameters'] / 1e6:.1f}M & "
            f"{latex_escape(row['selected_training_steps'])} & "
            f"{('N/A' if gpu_hours is None else f'{gpu_hours:.2f}')} & "
            f"{('N/A' if seconds is None else f'{seconds:.2f}')} & 4000 \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def add_file(
    records: list[dict[str, Any]], seen: set[tuple[str, str, str]], path: Path,
    *, method: str, role: str, lifecycle: str = "locked",
    expected_sha256: str | None = None,
) -> None:
    path = path.resolve()
    key = (method, role, str(path))
    if key in seen:
        return
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    status = "not_applicable" if expected_sha256 is None else ("match" if actual == expected_sha256 else "mismatch")
    records.append({
        "method": method,
        "role": role,
        "lifecycle": lifecycle,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": actual,
        "expected_sha256": expected_sha256 or "",
        "expected_hash_status": status,
    })
    seen.add(key)
    if status == "mismatch":
        raise ValueError(f"hash mismatch for {path}: expected {expected_sha256}, found {actual}")


def add_manifest_outputs(
    records: list[dict[str, Any]], seen: set[tuple[str, str, str]],
    *, method: str, manifest: Path, include_support: bool,
) -> dict[str, Any]:
    frame = pd.read_csv(manifest)
    required = {"sample_id", "pair_id", "image_path", "image_sha256", "mask_path", "mask_sha256"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{manifest} is missing {sorted(missing)}")
    if len(frame) != 66 or frame["sample_id"].duplicated().any() or frame["pair_id"].duplicated().any():
        raise ValueError(f"{manifest} does not contain 66 unique locked pairs")
    for row in frame.to_dict("records"):
        add_file(records, seen, Path(row["image_path"]), method=method, role="generated_image", expected_sha256=str(row["image_sha256"]))
        add_file(records, seen, Path(row["mask_path"]), method=method, role="lesion_mask", expected_sha256=str(row["mask_sha256"]))
        if include_support:
            for column, role in (
                ("support_mask_path", "support_mask"), ("alpha_mask_path", "alpha_mask"),
                ("ring_mask_path", "ring_mask"), ("injection_ring_mask_path", "injection_ring_mask"),
                ("anatomy_rho_map_path", "anatomy_rho_map"),
            ):
                if column in frame and isinstance(row.get(column), str) and row[column]:
                    add_file(records, seen, Path(row[column]), method=method, role=role)
    return {
        "rows": len(frame),
        "sample_ids": frame["sample_id"].astype(str).tolist(),
        "pair_ids": frame["pair_id"].astype(str).tolist(),
    }


def git_info(path: Path) -> dict[str, Any]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, check=True, text=True, stdout=subprocess.PIPE).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=path, check=True, text=True, stdout=subprocess.PIPE).stdout.splitlines()
    return {"head": head, "dirty": bool(status), "dirty_entry_count": len(status)}


def verified_external_git_info(path: Path, expected_commit: str) -> dict[str, Any]:
    info = git_info(path)
    info["expected_commit"] = expected_commit
    info["commit_matches_lock"] = info["head"] == expected_commit
    if not info["commit_matches_lock"]:
        raise ValueError(
            f"external repository commit mismatch: {path}: "
            f"expected {expected_commit}, found {info['head']}"
        )
    return info


def environment_info() -> dict[str, Any]:
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        check=True, text=True, stdout=subprocess.PIPE,
    ).stdout.strip()
    packages: dict[str, str] = {"torch": torch.__version__, "cuda_runtime": str(torch.version.cuda)}
    for name in ("numpy", "pandas", "scipy", "sklearn"):
        module = __import__(name)
        packages[name] = module.__version__
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "packages": packages,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_query": gpu,
    }


def downstream_paths(method: str) -> list[Path]:
    roots = {
        "ascr": Path("/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/confirmation/downstream"),
        "gcdm": Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/downstream_screen"),
        "lefusion": Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/downstream"),
    }
    group = {"ascr": "rect_step_020", "gcdm": "gcdm", "lefusion": "lefusion"}[method]
    return [roots[method] / f"seed{seed}" / group / "model.pt" for seed in range(9201, 9206)]


def build_provenance() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ascr = yaml_file(ASCR_LOCK)
    mechanism = yaml_file(ASCR_PROTOCOL)
    sota = yaml_file(SOTA_LOCK)
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    add_file(records, seen, ASCR_LOCK, method="ascr", role="final_lock")
    add_file(records, seen, ASCR_PROTOCOL, method="ascr", role="generation_protocol")
    add_file(records, seen, SOTA_LOCK, method="shared", role="sota_lock")
    add_file(records, seen, Path(ascr["generation"]["manifest"]), method="ascr", role="generation_manifest", expected_sha256=ascr["generation"]["manifest_sha256"])
    add_file(records, seen, Path(sota["methods"]["gcdm"]["inference"]["packaged_manifest"]), method="gcdm", role="generation_manifest", expected_sha256=sota["methods"]["gcdm"]["inference"]["packaged_manifest_sha256"])
    lefusion_manifest = Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/locked_outputs/step15000/packaged/manifest.csv")
    add_file(records, seen, lefusion_manifest, method="lefusion", role="generation_manifest")
    mapping = Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/locked_pair_mapping.csv")
    add_file(records, seen, mapping, method="shared", role="locked_pair_mapping")

    manifest_checks = {
        "ascr": add_manifest_outputs(records, seen, method="ascr", manifest=Path(ascr["generation"]["manifest"]), include_support=True),
        "gcdm": add_manifest_outputs(records, seen, method="gcdm", manifest=Path(sota["methods"]["gcdm"]["inference"]["packaged_manifest"]), include_support=False),
        "lefusion": add_manifest_outputs(records, seen, method="lefusion", manifest=lefusion_manifest, include_support=False),
    }
    reference_samples = manifest_checks["ascr"]["sample_ids"]
    reference_pairs = manifest_checks["ascr"]["pair_ids"]
    pair_consistency = all(
        item["sample_ids"] == reference_samples and item["pair_ids"] == reference_pairs
        for item in manifest_checks.values()
    )
    if not pair_consistency:
        raise ValueError("locked sample/pair ordering differs across methods")

    add_file(records, seen, Path(mechanism["inputs"]["global_checkpoint"]), method="ascr", role="global_generator_checkpoint", expected_sha256=mechanism["inputs"]["global_checkpoint_sha256"])
    add_file(records, seen, Path(mechanism["inputs"]["local_checkpoint"]), method="ascr", role="local_generator_checkpoint", expected_sha256=mechanism["inputs"]["local_checkpoint_sha256"])
    gcdm_record = sota["methods"]["gcdm"]["checkpoint_selection"]
    add_file(records, seen, Path(gcdm_record["checkpoint"]), method="gcdm", role="generator_checkpoint", expected_sha256=gcdm_record["checkpoint_sha256"])
    lefusion_record = sota["methods"]["lefusion"]["trained_checkpoints"][15000]
    add_file(records, seen, Path(lefusion_record["path"]), method="lefusion", role="generator_checkpoint", expected_sha256=lefusion_record["sha256"])

    for method in ("ascr", "gcdm", "lefusion"):
        for seed, checkpoint in zip(range(9201, 9206), downstream_paths(method), strict=True):
            expected = ascr["downstream_checkpoints"][seed]["sha256"] if method == "ascr" else None
            add_file(records, seen, checkpoint, method=method, role=f"detector_checkpoint_seed_{seed}", expected_sha256=expected)

    eval_roots = {
        "ascr": [Path("/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/frozen_test"), Path("/root/autodl-tmp/dmgr-data/reports/froc/ascr_rectification_repaired_v1_inbreast")],
        "gcdm": [Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/froc_frozen_test"), Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/froc_inbreast")],
        "lefusion": [Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/froc_frozen_test"), Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/froc_inbreast")],
    }
    for method, roots in eval_roots.items():
        for root in roots:
            if not root.is_dir():
                raise FileNotFoundError(root)
            for name in ("config.json", "froc_metrics.csv", "froc_summary_mean_std.csv", "diagnostic_summary.md"):
                path = root / name
                if path.is_file():
                    add_file(records, seen, path, method=method, role=f"evaluation_{name}")

    for path in (
        Path("/root/autodl-tmp/dmgr-data/patches-test-v1/patch_manifest.csv"),
        Path("/root/autodl-tmp/dmgr-data/patches-v1/patch_manifest_clinical.csv"),
        Path("/root/autodl-tmp/dmgr-data/lesion-level/real-256-test-v1/manifest.csv"),
        Path("/root/autodl-tmp/dmgr-data/external/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv"),
        Path("/root/autodl-tmp/dmgr-data/external/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv"),
    ):
        add_file(records, seen, path, method="shared", role="frozen_evaluation_manifest")

    source_files = {
        "ascr": [
            REPO / "dmgr_medical/ascr.py",
            REPO / "dmgr_medical/ascr_pipeline.py",
            REPO / "dmgr_medical/sampling.py",
            REPO / "dmgr_medical/patch_models.py",
            REPO / "dmgr_medical/downstream/trainer.py",
            REPO / "dmgr_medical/evaluation/froc.py",
            REPO / "scripts/run_ascr_rectification_diagnosis.py",
            REPO / "scripts/verify_ascr_final_lock.py",
        ],
        "gcdm": [
            REPO / "external/GCDM/inference.py",
            REPO / "external/GCDM/main.py",
            REPO / "external/GCDM/ldm/data/simple.py",
            REPO / "external/GCDM/ldm/models/diffusion/ddpm.py",
            REPO / "external/GCDM/ldm/modules/diffusionmodules/util.py",
            REPO / "external/GCDM/ldm/util.py",
            REPO / "confs/sota_gcdm_cbis_override_v1.yml",
            REPO / "confs/sota_gcdm_cbis_stable_v2.yml",
        ],
        "lefusion": [
            REPO / "external/LeFusion/LeFusion/dataset/lidc_hist.py",
            REPO / "external/LeFusion/LeFusion/dataset/lidc_hist_in.py",
            REPO / "external/LeFusion/LeFusion/ddpm/diffusion.py",
            REPO / "external/LeFusion/LeFusion/inference/confs/infer.yaml",
            REPO / "external/LeFusion/LeFusion/inference/inference.py",
            REPO / "external/LeFusion/LeFusion/train/train.py",
            REPO / "external/LeFusion/LeFusion/train/config/sota_cbis.yaml",
        ],
        "shared": [
            REPO / "scripts/prepare_sota_cbis_data.py",
            REPO / "scripts/prepare_sota_locked_pairs.py",
            REPO / "scripts/package_sota_locked_outputs.py",
            REPO / "scripts/audit_final_compute_and_provenance.py",
            REPO / "experiments/registry.csv",
        ],
    }
    for method, paths in source_files.items():
        for path in paths:
            add_file(records, seen, path, method=method, role="implementation_source")

    for section in ascr["locked_results"].values():
        for key, value in section.items():
            if key.endswith("_path"):
                expected_key = key.removesuffix("_path") + "_sha256"
                add_file(records, seen, Path(value), method="ascr", role=f"locked_result_{key}", expected_sha256=section.get(expected_key))

    env = environment_info()
    manifest = {
        "schema": "dmgr.final_provenance.v1",
        "created_at_utc": env["captured_at_utc"],
        "canonical_method": ascr["canonical_method"],
        "canonical_status": ascr["status"],
        "selection_closed": bool(ascr["model_selection_closed"]),
        "synthetic_pair_count": 66,
        "detector_seeds": [9201, 9202, 9203, 9204, 9205],
        "pair_consistency_verified": pair_consistency,
        "repository": git_info(CODE_ROOT),
        "external_repositories": {
            "gcdm": {
                "path": sota["methods"]["gcdm"]["repository"],
                **verified_external_git_info(
                    Path(sota["methods"]["gcdm"]["repository"]),
                    sota["methods"]["gcdm"]["commit"],
                ),
            },
            "lefusion": {
                "path": sota["methods"]["lefusion"]["repository"],
                **verified_external_git_info(
                    Path(sota["methods"]["lefusion"]["repository"]),
                    sota["methods"]["lefusion"]["commit"],
                ),
            },
        },
        "environment_file": str(PROVENANCE_ROOT / "environment.json"),
        "files_index": str(PROVENANCE_ROOT / "files.csv"),
        "file_record_count": len(records),
        "verification": {
            "all_files_exist": True,
            "all_declared_hashes_match": all(row["expected_hash_status"] != "mismatch" for row in records),
            "all_generated_images_match_manifest_hash": True,
            "all_manifests_have_66_unique_pairs": True,
            "method_pair_order_identical": pair_consistency,
            "external_repository_commits_match_lock": True,
            "detector_checkpoint_count_per_method": {method: len(downstream_paths(method)) for method in ("ascr", "gcdm", "lefusion")},
        },
        "limitations": [
            "The DMGR worktree was dirty at audit time; the exact dirty-state count is recorded.",
            "GCDM 5k is the last finite checkpoint of a numerically failed planned 20k run.",
            "LeFusion is a repeated-depth 2.5D adaptation, not a native mammography implementation.",
            "Hash verification establishes artifact identity, not scientific validity; evidence class remains governed by experiments/registry.csv.",
        ],
    }
    return manifest, records


def verification_markdown(manifest: Mapping[str, Any], records: list[dict[str, Any]]) -> str:
    counts = pd.DataFrame(records).groupby(["method", "role"]).size().reset_index(name="count")
    lines = [
        "# Final provenance verification",
        "",
        f"- Audit time (UTC): `{manifest['created_at_utc']}`",
        f"- Canonical method: `{manifest['canonical_method']}`",
        f"- Indexed file-role records: `{len(records)}`",
        f"- Locked pair consistency: `{'PASS' if manifest['pair_consistency_verified'] else 'FAIL'}`",
        f"- Declared SHA256 checks: `{'PASS' if manifest['verification']['all_declared_hashes_match'] else 'FAIL'}`",
        f"- Detector checkpoints: ASCR 5 / GCDM 5 / LeFusion 5",
        f"- Git HEAD: `{manifest['repository']['head']}`",
        f"- Dirty worktree: `{manifest['repository']['dirty']}` ({manifest['repository']['dirty_entry_count']} entries)",
        "",
        "## Indexed roles",
        "",
        "| Method | Role | Count |",
        "| --- | --- | ---: |",
    ]
    lines.extend(f"| {row.method} | {row.role} | {row.count} |" for row in counts.itertuples(index=False))
    lines += [
        "", "## Evidence boundary", "",
        "This audit verifies file identity, locked pairing, checkpoint count, configuration identity, and retained environment metadata. It does not upgrade exploratory or negative experiments. Scientific lifecycle labels remain controlled by `experiments/registry.csv`.", "",
    ]
    return "\n".join(lines)


def write_report(rows: list[dict[str, Any]], manifest: Mapping[str, Any]) -> None:
    def number(value: float | None, digits: int = 2) -> str:
        return "不可恢复" if value is None else f"{value:.{digits}f}"
    lines = [
        "# 最终计算成本与 provenance 审计（2026-07-20）", "",
        "## 结论", "",
        "三种方法已在同一批 66 个 locked pair、同一 Small CNN 五 seed × 800 steps 下完成成本与来源审计。ASCR 的原始训练和生成计时日志没有保留，因此相应字段不能从现有证据恢复；LeFusion 与 GCDM 的时间来自保留日志的文件系统起止时间。", "",
        "## 计算成本", "",
        "| 方法 | 推理参数 | 选定训练步数 | 选定模型 GPU-hours | 完整尝试 GPU-hours | 锁定推理 s/样本 | 峰值显存 | 下游额外成本 |", "| --- | ---: | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['active_generator_parameters'] / 1e6:.1f}M | {row['selected_training_steps']} | "
            f"{number(row['retained_training_gpu_hours'])} | {number(row['full_attempt_gpu_hours'])} | "
            f"{number(row['locked_inference_seconds_per_output'])} | 不可恢复 | 5 models × 800 = 4000 steps |"
        )
    lines += [
        "", "口径说明：", "",
        "- 参数量是实际推理分支的 tensor element 数；GCDM 排除了重复 EMA shadow，LeFusion 排除了 diffusion/rotary buffers，ASCR 为 Global 与 Local 两个 UNet 之和。",
        "- GPU-hours 等于单张 RTX 3090 的 wall-hours。GCDM 的完整尝试为发生数值发散的失败运行，不能解释为有效 20k 训练成本。",
        "- 推理时间是 66 张锁定输出日志的端到端摊销时间，包含模型初始化和 I/O；ASCR 未保留同口径日志，不能公平补写。",
        "- 三种方法的下游额外训练完全相同，均为五个 Small CNN、每个 800 optimizer steps；Small CNN 为 240,737 参数。",
        "- 峰值显存没有同步采样日志，当前均标记为不可恢复。RTX 3090 容量 24 GiB 不是峰值显存。", "",
        "## Provenance 审计", "",
        f"- 66/66 pair 顺序一致：`{'PASS' if manifest['pair_consistency_verified'] else 'FAIL'}`。",
        "- 三种方法各 5 个 detector checkpoint：`PASS`。",
        f"- lock 中声明的 SHA256 全部匹配：`{'PASS' if manifest['verification']['all_declared_hashes_match'] else 'FAIL'}`。",
        "- 生成图像逐文件 SHA256 与各自 manifest 匹配：`PASS`。",
        "- frozen CBIS、INbreast 配置和输入 manifest 已纳入索引：`PASS`。",
        "- GCDM 与 LeFusion 上游 commit 均与锁文件匹配；本地适配源码已逐文件哈希：`PASS`。",
        f"- 当前 DMGR Git HEAD 为 `{manifest['repository']['head']}`；工作区 dirty={manifest['repository']['dirty']}，共 {manifest['repository']['dirty_entry_count']} 条状态记录。", "",
        "完整机器可读产物见 `DMGR/experiments/final_provenance_v1/manifest.json`、`files.csv` 和 `environment.json`。工作区未提交状态是审计限制，但不会造成已锁定 checkpoint、manifest 和结果文件身份不明，因为这些文件均已单独哈希。", "",
        "## 论文证据边界", "",
        "本审计只证明输入、输出、checkpoint、配置和报告能够追溯，不改变实验有效性。Canonical 仍是 repaired ASCR `rect_step_020`；GCDM 5k 和 LeFusion 15k 仍是 supporting SOTA adaptation；GCDM 的 10k/15k/20k checkpoint 仍因非有限权重无效。", "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_all() -> None:
    rows = compute_rows()
    write_csv(TABLE_ROOT / "compute_cost_comparison.csv", rows)
    write_cost_latex(TABLE_ROOT / "compute_cost_comparison.tex", rows)
    manifest, records = build_provenance()
    PROVENANCE_ROOT.mkdir(parents=True, exist_ok=True)
    (PROVENANCE_ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(PROVENANCE_ROOT / "files.csv", records)
    env = environment_info()
    env["captured_at_utc"] = manifest["created_at_utc"]
    (PROVENANCE_ROOT / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (PROVENANCE_ROOT / "verification_report.md").write_text(verification_markdown(manifest, records), encoding="utf-8")
    write_report(rows, manifest)
    print(f"wrote {TABLE_ROOT / 'compute_cost_comparison.csv'}")
    print(f"wrote {PROVENANCE_ROOT / 'manifest.json'} ({len(records)} file-role records)")
    print(f"wrote {REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "costs", "provenance", "verify"), default="all")
    args = parser.parse_args()
    if args.stage == "all":
        run_all()
    elif args.stage == "costs":
        rows = compute_rows()
        write_csv(TABLE_ROOT / "compute_cost_comparison.csv", rows)
        write_cost_latex(TABLE_ROOT / "compute_cost_comparison.tex", rows)
    elif args.stage == "provenance":
        manifest, records = build_provenance()
        PROVENANCE_ROOT.mkdir(parents=True, exist_ok=True)
        (PROVENANCE_ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_csv(PROVENANCE_ROOT / "files.csv", records)
        (PROVENANCE_ROOT / "verification_report.md").write_text(verification_markdown(manifest, records), encoding="utf-8")
    else:
        manifest, records = build_provenance()
        print(json.dumps(manifest["verification"], ensure_ascii=False, indent=2))
        print(f"verified {len(records)} file-role records")


if __name__ == "__main__":
    main()
