#!/usr/bin/env python
"""Trace and screen causes of ASCR rectification degradation."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import stats

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.ascr_pipeline import run as generate_ascr
from dmgr_medical.evaluation.mechanism_audit import audit
from dmgr_medical.evaluation.final_metrics import lesion_location_metrics
from scripts.calibrate_ascr_signal import calibrate_manifest
from scripts.run_ascr_mechanism_ablation import load_protocol as load_base_protocol


PATH_KEYS = {
    "global_checkpoint", "local_checkpoint", "background_dir", "local_dir",
    "background_manifest", "local_manifest", "pair_manifest", "output_dir",
}
SCRIPT_DIR = Path(__file__).resolve().parent


def load_diagnosis(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    diagnosis = yaml.safe_load(path.read_text(encoding="utf-8"))
    if diagnosis.get("status") != "ready_to_run":
        raise ValueError("diagnosis protocol status must be ready_to_run")
    if diagnosis.get("evaluation_scope") != "validation_only":
        raise ValueError("rectification diagnosis must remain validation_only")
    base = load_base_protocol(Path(diagnosis["base_protocol"]))
    return diagnosis, base


def _namespace(values: dict[str, Any]) -> argparse.Namespace:
    converted = dict(values)
    for key in PATH_KEYS:
        if key in converted and converted[key] is not None:
            converted[key] = Path(converted[key])
    return argparse.Namespace(**converted)


def _generation_values(
    base: dict[str, Any], output: Path, count: int, overrides: dict[str, Any]
) -> dict[str, Any]:
    values = dict(base["generation"])
    values.update(
        injection_mode="ascr_score_rect",
        output_dir=output,
        count=int(count),
        diagnostic_timesteps=[],
        ascr_step_schedule="constant",
        overwrite=False,
    )
    values.update(overrides)
    return values


def trace_stage(diagnosis: dict[str, Any], base: dict[str, Any], root: Path) -> None:
    trace = diagnosis["trace"]
    overrides = dict(trace.get("overrides", {}))
    overrides["diagnostic_timesteps"] = list(trace["timesteps"])
    values = _generation_values(
        base,
        root / "trace" / "current_ascr",
        int(trace["count"]),
        overrides,
    )
    result = generate_ascr(_namespace(values))
    trace_path = Path(result["rectification_trace"])
    summarize_trace(trace_path, root / "trace" / "summary")
    print(f"trace: {trace_path}", flush=True)


def summarize_trace(trace_path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(trace_path)
    grad_columns = [name for name in frame if name.startswith("grad_abs_mean_")]
    cosine_columns = [name for name in frame if name.startswith("cos_")]
    summary_rows: list[dict[str, Any]] = []
    for timestep, subset in frame.groupby("timestep", sort=False):
        for column in grad_columns:
            summary_rows.append(
                {
                    "timestep": int(timestep),
                    "component": column.removeprefix("grad_abs_mean_"),
                    "mean_weighted_grad_abs": float(subset[column].mean()),
                    "median_weighted_grad_abs": float(subset[column].median()),
                }
            )
    cosine_rows: list[dict[str, Any]] = []
    for column in cosine_columns:
        values = frame[column].dropna()
        cosine_rows.append(
            {
                "pair": column.removeprefix("cos_"),
                "mean_cosine": float(values.mean()),
                "negative_fraction": float((values < 0).mean()),
                "strong_conflict_fraction": float((values < -0.5).mean()),
            }
        )
    update_columns = [
        "timestep", "guide_factor", "effective_step_size", "raw_grad_abs_mean",
        "update_abs_mean", "update_abs_max", "preclip_fraction",
    ]
    update_columns += [
        name for name in (
            "robust_grad_scale", "scheduled_time_confidence",
            "trust_region_scale_mode_quantile",
            "agreement_cosine", "agreement_confidence", "total_confidence",
            "mean_cap_scale", "pre_cap_update_abs_mean",
            "pre_cap_update_abs_max",
        )
        if name in frame
    ]
    update_summary = frame[update_columns].groupby("timestep").agg(["mean", "std"])
    output_dir.mkdir(parents=True, exist_ok=True)
    gradient_summary = pd.DataFrame(summary_rows)
    cosine_summary = pd.DataFrame(
        cosine_rows,
        columns=(
            "pair", "mean_cosine", "negative_fraction",
            "strong_conflict_fraction",
        ),
    )
    gradient_summary.to_csv(output_dir / "component_gradient_summary.csv", index=False)
    cosine_summary.to_csv(output_dir / "gradient_cosine_summary.csv", index=False)
    update_summary.to_csv(output_dir / "update_scale_summary.csv")
    dominant = (
        gradient_summary.groupby("component")["mean_weighted_grad_abs"]
        .mean().sort_values(ascending=False)
    )
    conflicts = cosine_summary.sort_values("mean_cosine").head(10)
    lines = [
        "# ASCR rectification gradient trace", "", "## Mean weighted gradient", "",
        dominant.to_string(), "", "## Strongest gradient conflicts", "",
        conflicts.to_string(index=False), "", "## Update scale", "",
        update_summary.to_string(), "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def generate_stage(
    diagnosis: dict[str, Any], base: dict[str, Any], root: Path, overwrite: bool,
    selected: list[str] | None = None,
) -> None:
    count = int(diagnosis["screen"]["count"])
    candidates = diagnosis["screen"]["candidates"]
    names = selected or list(candidates)
    if unknown := set(names) - set(candidates):
        raise ValueError(f"unknown candidate(s): {sorted(unknown)}")
    for name in names:
        overrides = candidates[name]
        values = _generation_values(
            base, root / "generation" / name, count, dict(overrides)
        )
        values["overwrite"] = bool(overwrite)
        result = generate_ascr(_namespace(values))
        print(f"generated {name}: {result['manifest']}", flush=True)


def calibrate_stage(
    diagnosis: dict[str, Any], base: dict[str, Any], root: Path,
    selected: list[str] | None = None,
) -> None:
    real = Path(base["inputs"]["local_manifest"])
    candidates = diagnosis["screen"]["candidates"]
    names = selected or list(candidates)
    if unknown := set(names) - set(candidates):
        raise ValueError(f"unknown candidate(s): {sorted(unknown)}")
    for name in names:
        source = root / "generation" / name / "manifest.csv"
        destination = root / "calibrated" / name
        calibrate_manifest(real, source, destination)
        print(f"calibrated {name}", flush=True)


def audit_stage(diagnosis: dict[str, Any], base: dict[str, Any], root: Path) -> None:
    manifests = {
        name: root / "calibrated" / name / "calibrated_manifest.csv"
        for name in diagnosis["screen"]["candidates"]
    }
    manifests.update(
        {
            "ascr": Path(base["inputs"]["canonical_ascr_manifest"]),
            "global_local_no_grad": Path(base["output_root"])
            / "calibrated/global_local_no_grad/calibrated_manifest.csv",
        }
    )
    audit_dir = root / "audit"
    audit(
        manifests=manifests,
        pair_reference=Path(base["inputs"]["pair_reference"]),
        real_local_manifest=Path(base["inputs"]["local_manifest"]),
        output_dir=audit_dir,
        limit=int(diagnosis["screen"]["count"]),
    )
    write_location_summary(
        manifests,
        audit_dir / "lesion_location_summary.csv",
        limit=int(diagnosis["screen"]["count"]),
    )
    write_quality_gate(diagnosis, base, root, audit_dir)


def _read_gray(path: object) -> np.ndarray:
    with Image.open(Path(str(path))) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def write_location_summary(
    manifests: dict[str, Path], output: Path, *, limit: int
) -> None:
    rows: list[dict[str, Any]] = []
    for group, manifest in manifests.items():
        for _, record in pd.read_csv(manifest).head(limit).iterrows():
            rows.append(
                {
                    "group": group,
                    "sample_id": str(record["sample_id"]),
                    **lesion_location_metrics(
                        _read_gray(record["image_path"]),
                        _read_gray(record["mask_path"]) > 0,
                        _read_gray(record["support_mask_path"]) > 0,
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    summary = (
        frame.groupby("group", as_index=False)[
            ["lesion_iou", "component_recall", "mask_spill_ratio"]
        ]
        .mean()
    )
    summary.to_csv(output, index=False)


def write_quality_gate(
    diagnosis: dict[str, Any], base: dict[str, Any], root: Path, audit_dir: Path
) -> None:
    gate = diagnosis["quality_gate"]
    reference = gate["reference_group"]
    current = gate["current_group"]
    rows = pd.read_csv(audit_dir / "three_axis_rows.csv")
    means = rows.groupby("group").mean(numeric_only=True)
    shifts = pd.read_csv(audit_dir / "lesion_realism_shift.csv")
    highpass = shifts[shifts["metric"].eq("lesion_highpass_p95")].set_index("group")
    current_shift = abs(float(highpass.loc[current, "standardized_shift"]))
    no_grad_manifest = pd.read_csv(
        Path(base["output_root"])
        / "calibrated/global_local_no_grad/calibrated_manifest.csv"
    )
    no_grad_signal = float(no_grad_manifest["calibrated_signal_score"].mean())
    results = []
    excluded = {reference, current}
    for group in sorted(set(means.index) - excluded):
        edge_delta = float(
            means.loc[group, "support_background_edge_mae"]
            - means.loc[reference, "support_background_edge_mae"]
        )
        ssim_delta = float(
            means.loc[group, "support_background_ssim"]
            - means.loc[reference, "support_background_ssim"]
        )
        background_delta = float(
            means.loc[group, "support_background_mae"]
            - means.loc[reference, "support_background_mae"]
        )
        outside_exact = bool(
            means.loc[group, "outside_support_max_abs"] <= 1e-12
        )
        highpass_shift = abs(float(highpass.loc[group, "standardized_shift"]))
        candidate_manifest = pd.read_csv(
            root / "calibrated" / group / "calibrated_manifest.csv"
        )
        candidate_signal = float(
            candidate_manifest["calibrated_signal_score"].mean()
        )
        signal_ratio = candidate_signal / no_grad_signal
        passed = (
            edge_delta <= float(gate["maximum_edge_mae_delta"])
            and ssim_delta >= float(gate["minimum_ssim_delta"])
            and background_delta <= float(gate["maximum_background_mae_delta"])
            and (outside_exact or not gate["require_exact_outside_support"])
            and (
                highpass_shift <= current_shift
                or not gate["require_highpass_shift_no_worse_than_current"]
            )
            and signal_ratio >= float(gate["minimum_signal_ratio_vs_no_grad"])
            and signal_ratio <= float(gate["maximum_signal_ratio_vs_no_grad"])
        )
        results.append(
            {
                "group": group,
                "edge_mae_delta_vs_no_grad": edge_delta,
                "ssim_delta_vs_no_grad": ssim_delta,
                "background_mae_delta_vs_no_grad": background_delta,
                "outside_support_exact": outside_exact,
                "highpass_abs_shift": highpass_shift,
                "current_ascr_highpass_abs_shift": current_shift,
                "calibrated_signal_mean": candidate_signal,
                "signal_ratio_vs_no_grad": signal_ratio,
                "quality_gate_passed": passed,
            }
        )
    result = pd.DataFrame(results)
    result.to_csv(audit_dir / "candidate_quality_gate.csv", index=False)
    passed = result[result["quality_gate_passed"]]
    payload = {
        "passed_candidates": passed["group"].tolist(),
        "stopped_candidates": result.loc[~result["quality_gate_passed"], "group"].tolist(),
        "downstream_allowed": bool(len(passed)),
    }
    (audit_dir / "quality_gate.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(result.to_string(index=False), flush=True)


def _passed_candidates(root: Path) -> list[str]:
    path = root / "audit" / "quality_gate.json"
    if not path.is_file():
        raise FileNotFoundError(f"quality gate has not been run: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = list(payload.get("passed_candidates", []))
    if not candidates:
        raise RuntimeError("no candidate passed the generation-quality gate")
    return candidates


def training_command(
    diagnosis: dict[str, Any], base: dict[str, Any], root: Path,
    device: str, workers: int, selected_candidates: list[str] | None = None,
) -> tuple[str, ...]:
    passed = _passed_candidates(root)
    candidates = selected_candidates or passed
    if unknown := set(candidates) - set(passed):
        raise ValueError(
            f"confirmation candidate(s) did not pass quality gate: {sorted(unknown)}"
        )
    inputs, cfg = base["inputs"], base["downstream"]
    seed = int(diagnosis["diagnostic_downstream"]["model_seed"])
    steps = int(diagnosis["diagnostic_downstream"]["steps"])
    command = [
        sys.executable, str(SCRIPT_DIR / "train_downstream_patch_classifier.py"),
        "--global-manifest", inputs["global_manifest"],
        "--local-manifest", inputs["local_manifest"],
        "--copy-paste-manifest", inputs["copy_paste_manifest"],
        "--simple-insert-manifest", inputs["simple_insert_manifest"],
        "--ascr-manifest", inputs["canonical_ascr_manifest"],
        "--output-dir", str(root / "downstream" / f"seed{seed}_steps{steps}"),
        "--synthetic-limit", str(cfg["synthetic_limit"]),
        "--steps", str(steps), "--batch-size", str(cfg["batch_size"]),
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
        "--extra-synthetic-manifest",
        "global_local_no_grad=" + str(
            Path(base["output_root"])
            / "calibrated/global_local_no_grad/calibrated_manifest.csv"
        ),
        "--include-group", "ascr", "--include-group", "global_local_no_grad",
    ]
    for candidate in candidates:
        command += [
            "--extra-synthetic-manifest",
            f"{candidate}={root / 'calibrated' / candidate / 'calibrated_manifest.csv'}",
            "--include-group", candidate,
        ]
    return tuple(command)


def froc_command(
    diagnosis: dict[str, Any], base: dict[str, Any], root: Path, device: str,
    selected_candidates: list[str] | None = None,
) -> tuple[str, ...]:
    passed = _passed_candidates(root)
    candidates = selected_candidates or passed
    if unknown := set(candidates) - set(passed):
        raise ValueError(
            f"confirmation candidate(s) did not pass quality gate: {sorted(unknown)}"
        )
    seed = int(diagnosis["diagnostic_downstream"]["model_seed"])
    steps = int(diagnosis["diagnostic_downstream"]["steps"])
    command = [
        sys.executable, str(SCRIPT_DIR / "evaluate_froc.py"),
        "--global-manifest", base["inputs"]["global_manifest"],
        "--normal-split", "val",
        "--positive-manifest",
        f"cbis_val={base['inputs']['cbis_val_positive_manifest']}",
        "--main-dataset", "cbis_val",
        "--run-dir", str(root / "downstream" / f"seed{seed}_steps{steps}"),
        "--output-dir", str(root / "froc_diagnostic"),
        "--crop-size", "80", "--stride", "32", "--batch-size", "512",
        "--nms-iou", "0.3", "--component-filter", "light", "--device", device,
    ]
    for target in (0.25, 0.5, 1.0, 2.0, 4.0):
        command += ["--fp-target", str(target)]
    for group in ["ascr", "global_local_no_grad", *candidates]:
        command += ["--group", group]
    return tuple(command)


def _run(command: tuple[str, ...]) -> None:
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def analyze_downstream(diagnosis: dict[str, Any], root: Path) -> None:
    candidates = _passed_candidates(root)
    frame = pd.read_csv(root / "froc_diagnostic" / "froc_metrics.csv")
    selected = frame[
        frame["dataset"].eq("cbis_val")
        & frame["dataset_type"].eq("positive")
        & frame["group"].isin(["ascr", "global_local_no_grad", *candidates])
    ]
    cpm = selected.groupby("group", as_index=False)["sensitivity"].mean()
    cpm = cpm.rename(columns={"sensitivity": "diagnostic_cpm"})
    reference = float(
        cpm.loc[cpm["group"].eq("global_local_no_grad"), "diagnostic_cpm"].iloc[0]
    )
    cpm["delta_vs_no_grad"] = cpm["diagnostic_cpm"] - reference
    cpm["status"] = np.where(
        cpm["group"].isin(candidates) & (cpm["delta_vs_no_grad"] > 0),
        "eligible_for_5_seed_confirmation",
        "stop_or_reference",
    )
    location_path = root / "audit" / "lesion_location_summary.csv"
    if location_path.is_file():
        cpm = cpm.merge(pd.read_csv(location_path), on="group", how="left")
        position_ok = (
            cpm["lesion_iou"].ge(0.72)
            & cpm["component_recall"].ge(0.95)
            & cpm["mask_spill_ratio"].le(0.02)
        )
        cpm["position_gate_passed"] = position_ok
    output = root / "analysis_diagnostic"
    output.mkdir(parents=True, exist_ok=True)
    cpm.to_csv(output / "one_seed_cpm.csv", index=False)
    (output / "report.md").write_text(
        "# Rectification one-seed diagnostic\n\n"
        "This 200-step, one-seed run is a triage gate, not paper evidence.\n\n"
        + cpm.to_csv(index=False),
        encoding="utf-8",
    )
    print(cpm.to_string(index=False), flush=True)


def confirmation_training_command(
    diagnosis: dict[str, Any], base: dict[str, Any], root: Path,
    seed: int, device: str, workers: int,
) -> tuple[str, ...]:
    candidate, references = confirmation_selection(diagnosis, root)
    selected = [
        name for name in dict.fromkeys([candidate, *references])
        if name not in {"ascr", "global_local_no_grad"}
    ]
    command = list(
        training_command(
            diagnosis, base, root, device, workers,
            selected_candidates=selected,
        )
    )
    replacements = {
        "--output-dir": str(root / "confirmation" / "downstream" / f"seed{seed}"),
        "--steps": str(base["downstream"]["steps"]),
        "--model-seed": str(seed),
    }
    for flag, value in replacements.items():
        command[command.index(flag) + 1] = value
    return tuple(command)


def confirmation_froc_command(
    diagnosis: dict[str, Any], base: dict[str, Any], root: Path, device: str
) -> tuple[str, ...]:
    candidate, references = confirmation_selection(diagnosis, root)
    candidates = [
        name for name in dict.fromkeys([candidate, *references])
        if name not in {"ascr", "global_local_no_grad"}
    ]
    command = [
        sys.executable, str(SCRIPT_DIR / "evaluate_froc.py"),
        "--global-manifest", base["inputs"]["global_manifest"],
        "--normal-split", "val",
        "--positive-manifest",
        f"cbis_val={base['inputs']['cbis_val_positive_manifest']}",
        "--main-dataset", "cbis_val",
        "--output-dir", str(root / "confirmation" / "froc"),
        "--crop-size", "80", "--stride", "32", "--batch-size", "512",
        "--nms-iou", "0.3", "--component-filter", "light", "--device", device,
    ]
    for seed in base["downstream"]["model_seeds"]:
        command += [
            "--run-dir", str(root / "confirmation" / "downstream" / f"seed{seed}")
        ]
    for target in (0.25, 0.5, 1.0, 2.0, 4.0):
        command += ["--fp-target", str(target)]
    for group in ["ascr", "global_local_no_grad", *candidates]:
        command += ["--group", group]
    return tuple(command)


def confirmation_selection(
    diagnosis: dict[str, Any], root: Path
) -> tuple[str, list[str]]:
    passed = _passed_candidates(root)
    config = diagnosis.get("confirmation") or {}
    candidate = config.get("candidate")
    if candidate is None:
        if len(passed) != 1:
            raise ValueError(
                "confirmation.candidate is required when multiple candidates pass"
            )
        candidate = passed[0]
    candidate = str(candidate)
    if candidate not in passed:
        raise ValueError(f"confirmation candidate did not pass quality gate: {candidate}")
    references = [
        str(value)
        for value in config.get(
            "references", ["global_local_no_grad", "ascr"]
        )
    ]
    allowed = {"ascr", "global_local_no_grad", *passed}
    if unknown := set(references) - allowed:
        raise ValueError(f"unknown confirmation reference(s): {sorted(unknown)}")
    if candidate in references:
        raise ValueError("confirmation candidate cannot also be a reference")
    return candidate, references


def analyze_confirmation(diagnosis: dict[str, Any], root: Path) -> None:
    frame = pd.read_csv(root / "confirmation" / "froc" / "froc_metrics.csv")
    selected = frame[
        frame["dataset"].eq("cbis_val") & frame["dataset_type"].eq("positive")
    ]
    cpm = (
        selected.groupby(["seed", "group"], as_index=False)["sensitivity"]
        .mean().rename(columns={"sensitivity": "cpm"})
    )
    pivot = cpm.pivot(index="seed", columns="group", values="cpm")
    candidate, references = confirmation_selection(diagnosis, root)
    required = {candidate, *references}
    if missing := required - set(pivot):
        raise ValueError(f"confirmation FROC is missing groups: {sorted(missing)}")
    rows = []
    for reference in references:
        delta = (pivot[candidate] - pivot[reference]).to_numpy(dtype=float)
        sem = float(stats.sem(delta))
        half = float(stats.t.ppf(0.975, len(delta) - 1) * sem)
        mean = float(delta.mean())
        rows.append(
            {
                "contrast": f"{candidate}_minus_{reference}",
                "n_seeds": len(delta), "mean_delta_cpm": mean,
                "ci95_low": mean - half, "ci95_high": mean + half,
                "p_two_sided": float(stats.ttest_1samp(delta, 0.0).pvalue),
                "candidate_wins": int((delta > 0).sum()),
                "repair_confirmed": bool(mean > 0 and (delta > 0).sum() >= 4),
                "strict_superiority": bool(mean - half > 0),
            }
        )
    output = root / "confirmation" / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    cpm.to_csv(output / "per_seed_cpm.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(output / "paired_confirmation.csv", index=False)
    (output / "report.md").write_text(
        "# Rectification repair confirmation\n\n"
        + result.to_csv(index=False)
        + "\nRepair is confirmed only for validation when mean delta is positive and at least 4/5 seeds win.\n",
        encoding="utf-8",
    )
    print(pivot.to_string(), flush=True)
    print(result.to_string(index=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=(
            "trace", "generate", "calibrate", "audit", "train", "froc", "analyze",
            "confirm_train", "confirm_froc", "confirm_analyze",
        ),
        required=True,
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--candidate", action="append",
        help="Run only this screen candidate; may be repeated.",
    )
    parser.add_argument("--model-seed", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    diagnosis, base = load_diagnosis(args.protocol)
    root = args.output_root or Path(diagnosis["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "trace":
        trace_stage(diagnosis, base, root)
    elif args.stage == "generate":
        generate_stage(diagnosis, base, root, args.overwrite, args.candidate)
    elif args.stage == "calibrate":
        calibrate_stage(diagnosis, base, root, args.candidate)
    elif args.stage == "audit":
        audit_stage(diagnosis, base, root)
    elif args.stage == "train":
        _run(training_command(diagnosis, base, root, args.device, args.num_workers))
    elif args.stage == "froc":
        _run(froc_command(diagnosis, base, root, args.device))
    elif args.stage == "analyze":
        analyze_downstream(diagnosis, root)
    elif args.stage == "confirm_train":
        if args.model_seed not in base["downstream"]["model_seeds"]:
            raise ValueError("confirm_train requires a locked --model-seed")
        _run(
            confirmation_training_command(
                diagnosis, base, root, args.model_seed, args.device, args.num_workers
            )
        )
    elif args.stage == "confirm_froc":
        _run(confirmation_froc_command(diagnosis, base, root, args.device))
    else:
        analyze_confirmation(diagnosis, root)


if __name__ == "__main__":
    main()
