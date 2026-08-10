#!/usr/bin/env python
"""Build final provenance v2 by extending v1 with locked VinDr evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
CODE = REPO.parent
V1 = REPO / "experiments/final_provenance_v1"
V2 = REPO / "experiments/final_provenance_v2"
FREEZE = Path("/root/autodl-tmp/dmgr-data/external/vindr-mammo-v1/processed/patch256_frozen_v1")
FROC = Path("/root/autodl-tmp/experiments/reports/froc/vindr_external_frozen_v1")
BOOTSTRAP = FROC / "analysis/study_bootstrap"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info() -> dict[str, Any]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE, check=True, text=True, stdout=subprocess.PIPE).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=CODE, check=True, text=True, stdout=subprocess.PIPE).stdout.splitlines()
    return {"head_before_provenance_commit": head, "dirty_before_provenance_commit": bool(status), "dirty_entry_count": len(status)}


def add(records: list[dict[str, Any]], seen: set[tuple[str, str]], path: Path, *, role: str, expected: str | None = None) -> None:
    path = path.resolve()
    key = (role, str(path))
    if key in seen:
        return
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if expected is not None and actual != expected:
        raise ValueError(f"hash mismatch for {path}")
    records.append({"role": role, "path": str(path), "size_bytes": path.stat().st_size, "sha256": actual,
                    "expected_sha256": expected or "", "expected_hash_status": "match" if expected else "not_applicable"})
    seen.add(key)


def build() -> None:
    if V2.exists():
        raise FileExistsError(f"final provenance v2 already exists: {V2}")
    if not BOOTSTRAP.is_dir():
        raise FileNotFoundError(f"run VinDr study bootstrap first: {BOOTSTRAP}")
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for name in ("manifest.json", "files.csv", "environment.json", "verification_report.md"):
        add(records, seen, V1 / name, role="parent_provenance_v1")
    parent = json.loads((V1 / "manifest.json").read_text())

    for name in ("freeze_lock.json", "audit_report.json", "positive_manifest.csv", "normal_manifest.csv",
                 "source_dicom_provenance.csv", "source_table_provenance.csv", "protocol.yml"):
        add(records, seen, FREEZE / name, role="vindr_frozen_input")
    positive = pd.read_csv(FREEZE / "positive_manifest.csv")
    normal = pd.read_csv(FREEZE / "normal_manifest.csv")
    if len(positive) != 115 or len(normal) != 800:
        raise ValueError("frozen VinDr manifest counts changed")
    for frame in (positive, normal):
        for row in frame.itertuples(index=False):
            add(records, seen, Path(row.image_path), role="vindr_patch_image", expected=str(row.image_sha256))
            add(records, seen, Path(row.mask_path), role="vindr_patch_mask", expected=str(row.mask_sha256))

    evaluation_provenance = json.loads((FROC / "analysis/evaluation_provenance.json").read_text())
    if evaluation_provenance["included_checkpoint_count"] != 30:
        raise ValueError("VinDr evaluation does not contain 30 locked checkpoints")
    for item in evaluation_provenance["included_checkpoints"]:
        add(records, seen, Path(item["path"]), role=f"vindr_detector_{item['method']}_seed_{item['seed']}", expected=item["sha256"])

    for path in sorted(FROC.glob("*")):
        if path.is_file():
            add(records, seen, path, role="vindr_raw_evaluation")
    for path in sorted((FROC / "analysis").glob("*")):
        if path.is_file():
            add(records, seen, path, role="vindr_analysis")
    for path in sorted(BOOTSTRAP.glob("*")):
        if path.is_file():
            add(records, seen, path, role="vindr_study_bootstrap")

    for path in (
        CODE / "docs/experiments/VINDR_EXTERNAL_PATCH256_FREEZE_REPORT_2026-07-21.md",
        CODE / "docs/experiments/VINDR_EXTERNAL_EVALUATION_REPORT_2026-07-21.md",
        REPO / "confs/vindr_external_patch256_frozen_v1.yml",
        REPO / "scripts/build_vindr_external_patches.py",
        REPO / "scripts/analyze_vindr_external.py",
        REPO / "scripts/bootstrap_vindr_by_study.py",
        REPO / "scripts/build_final_provenance_v2.py",
        REPO / "experiments/registry.csv",
        REPO / "experiments/artifact_manifest.csv",
    ):
        add(records, seen, path, role="vindr_source_or_report")

    V2.mkdir(parents=True)
    with (V2 / "files.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    role_counts = pd.DataFrame(records).groupby("role").size().to_dict()
    manifest = {
        "schema": "dmgr.final_provenance.v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "extends": str(V1 / "manifest.json"),
        "parent_manifest_sha256": sha256_file(V1 / "manifest.json"),
        "parent_files_index_sha256": sha256_file(V1 / "files.csv"),
        "inherited_file_record_count": int(parent["file_record_count"]),
        "added_file_record_count": len(records),
        "added_role_counts": role_counts,
        "repository": git_info(),
        "vindr": {
            "status": "completed_one_shot_external_transfer",
            "positive_patches": 115,
            "positive_studies": 54,
            "normal_patches": 800,
            "normal_studies": 200,
            "detector_checkpoints": 30,
            "bootstrap_unit": "study",
            "bootstrap_replicates": 10_000,
            "selection_on_vindr": False,
        },
        "verification": {
            "all_added_files_exist": True,
            "all_declared_hashes_match": all(row["expected_hash_status"] != "mismatch" for row in records),
            "parent_bundle_hash_locked": True,
            "frozen_manifest_counts_match": True,
            "checkpoint_count_match": True,
        },
        "limitations": [
            "VinDr positive labels are official bounding-box weak labels.",
            "FP is measured per 256x256 evaluation patch, not per full mammogram.",
            "Study-bootstrap intervals are conditional on five fixed checkpoints and exclude retraining uncertainty.",
            "The repository state is recorded before the provenance bundle is committed; bind the bundle with the subsequent annotated Git tag.",
        ],
    }
    (V2 / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    lines = ["# Final provenance v2 verification", "", f"- Parent v1 records: `{parent['file_record_count']}`",
             f"- Added v2 records: `{len(records)}`", "- VinDr frozen patches: `115 positive / 800 normal`",
             "- Included detector checkpoints: `30`", "- VinDr study bootstrap: `10,000 replicates`",
             "- Declared hashes: `PASS`", "", "This bundle extends v1 by hash and does not overwrite it.", ""]
    (V2 / "verification_report.md").write_text("\n".join(lines))
    print(json.dumps(manifest["verification"], indent=2))
    print(f"wrote {V2} with {len(records)} added records")


def verify() -> None:
    manifest = json.loads((V2 / "manifest.json").read_text())
    records = pd.read_csv(V2 / "files.csv").fillna("")
    failures = []
    for row in records.itertuples(index=False):
        path = Path(row.path)
        if not path.is_file() or sha256_file(path) != row.sha256:
            failures.append(str(path))
    if sha256_file(V1 / "manifest.json") != manifest["parent_manifest_sha256"]:
        failures.append(str(V1 / "manifest.json"))
    if sha256_file(V1 / "files.csv") != manifest["parent_files_index_sha256"]:
        failures.append(str(V1 / "files.csv"))
    if failures:
        raise ValueError(f"provenance verification failed for {len(failures)} files: {failures[:5]}")
    print(f"final provenance v2 PASS: {len(records)} added records plus v1 parent")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("build", "verify"), required=True)
    args = parser.parse_args()
    build() if args.stage == "build" else verify()


if __name__ == "__main__":
    main()
