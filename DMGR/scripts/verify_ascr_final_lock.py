#!/usr/bin/env python
"""Verify every artifact referenced by the final repaired-ASCR lock."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import yaml


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locked_artifacts(protocol: dict[str, Any]) -> list[tuple[Path, str]]:
    artifacts = [
        (
            Path(protocol["supersedes_selection_record"]),
            protocol["supersedes_selection_record_sha256"],
        ),
        (
            Path(protocol["generation"]["manifest"]),
            protocol["generation"]["manifest_sha256"],
        ),
    ]
    for record in protocol["downstream_checkpoints"].values():
        artifacts.append((Path(record["path"]), record["sha256"]))
    for record in protocol["locked_results"].values():
        path_key = next(key for key in record if key.endswith("_path"))
        sha_key = path_key.removesuffix("_path") + "_sha256"
        artifacts.append((Path(record[path_key]), record[sha_key]))
        if "paired_path" in record:
            artifacts.append((Path(record["paired_path"]), record["paired_sha256"]))
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("confs/ascr_repaired_final_lock_v1.yml"),
    )
    args = parser.parse_args()
    protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("status") != "final_model_frozen":
        raise ValueError("protocol is not a final model lock")
    for path, expected in locked_artifacts(protocol):
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"hash mismatch: {path}: expected {expected}, found {actual}")
        print(f"OK {actual} {path}")
    print("Final repaired ASCR lock verified")


if __name__ == "__main__":
    main()
