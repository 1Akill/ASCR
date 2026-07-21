#!/usr/bin/env python
"""Run the ASCR mainline pipeline from a single top-level entry point."""

from __future__ import annotations

import argparse
import os
import json
from pathlib import Path
from typing import Any

import yaml

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.composites import evaluate_composites
from dmgr_medical.ascr_pipeline import run as run_ascr_generation


_GENERATION_PATH_KEYS = {
    "global_checkpoint",
    "local_checkpoint",
    "background_dir",
    "local_dir",
    "background_manifest",
    "local_manifest",
    "pair_manifest",
    "output_dir",
}


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    config = _expand(config)
    generation = config.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("Config must contain a 'generation' mapping")
    return config


def _generation_namespace(generation: dict[str, Any]) -> argparse.Namespace:
    values = dict(generation)
    for key in _GENERATION_PATH_KEYS:
        if key in values and values[key] is not None:
            values[key] = Path(values[key])
    return argparse.Namespace(**values)


def _maybe_path(value: Any) -> Path | None:
    if value is None:
        return None
    return Path(value)


def run_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    generation_cfg = config["generation"]
    generation_result = run_ascr_generation(_generation_namespace(generation_cfg))

    evaluation_cfg = config.get("evaluation") or {}
    composite_cfg = evaluation_cfg.get("composite_quality") or {}
    composite_result = None
    if composite_cfg:
        composite_result = evaluate_composites(
            manifest=Path(generation_result["manifest"]),
            output_dir=Path(composite_cfg["output_dir"]),
            reference_manifest=_maybe_path(composite_cfg.get("reference_manifest")),
            reference_kind=str(composite_cfg.get("reference_kind", "global")),
            train_split=str(composite_cfg.get("train_split", "train")),
            val_split=str(composite_cfg.get("val_split", "val")),
            tissue_threshold=int(composite_cfg.get("tissue_threshold", 5)),
            boundary_width=int(composite_cfg.get("boundary_width", 5)),
        )

    return {
        "config": config,
        "generation": generation_result,
        "composite_quality": composite_result,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load the config and print the intended pipeline stages without running them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.dry_run:
        stages = ["generation"]
        if (config.get("evaluation") or {}).get("composite_quality"):
            stages.append("composite_quality")
        print(
            json.dumps(
                {
                    "config": str(args.config.resolve()),
                    "stages": stages,
                    "output_dir": config["generation"].get("output_dir"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    result = run_pipeline(config)
    print(
        json.dumps(
            {
                "generation_manifest": result["generation"]["manifest"],
                "composite_report": (
                    str(
                        Path(config["evaluation"]["composite_quality"]["output_dir"])
                        / "report.md"
                    )
                    if result["composite_quality"] is not None
                    else None
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
