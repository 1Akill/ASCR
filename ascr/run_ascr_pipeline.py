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
    "ascr_strc_checkpoint",
    "ascr_tail_gradient_controller_checkpoint",
    "carrier_projection_strength_manifest",
    "rccp_reference_bank",
}


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def _deep_merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge a small derived experiment config into its parent."""

    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge_config(result[key], value)
        else:
            result[key] = value
    return result


def _load_config_mapping(path: Path, seen: set[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Config inheritance cycle detected at {resolved}")
    seen.add(resolved)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    parent_value = config.pop("extends", None)
    if parent_value is not None:
        parent = Path(str(parent_value))
        if not parent.is_absolute():
            parent = path.parent / parent
        config = _deep_merge_config(
            _load_config_mapping(parent, seen), config
        )
    seen.remove(resolved)
    return config


def load_config(path: Path) -> dict[str, Any]:
    config = _load_config_mapping(path, set())
    config = _expand(config)
    generation = config.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("Config must contain a 'generation' mapping")
    return config


def _generation_namespace(generation: dict[str, Any]) -> argparse.Namespace:
    values = dict(generation)
    carrier_projection = values.pop("carrier_projection", None)
    if carrier_projection is not None:
        if not isinstance(carrier_projection, dict):
            raise ValueError("generation.carrier_projection must be a mapping")
        strengths = carrier_projection.get("strengths")
        if strengths is not None:
            if not isinstance(strengths, list) or len(strengths) != 1:
                raise ValueError(
                    "One canonical generation run requires exactly one carrier "
                    "projection strength; create matched runs for 0.05 and 0.10"
                )
            strength = strengths[0]
        else:
            strength = carrier_projection.get("strength", 1.0)
        values.update(
            {
                "carrier_projection_enabled": bool(
                    carrier_projection.get("enabled", False)
                ),
                "carrier_projection_mode": str(
                    carrier_projection.get(
                        "mode", "real_reference_conditional_distribution"
                    )
                ),
                "carrier_residual_strength": float(strength),
                "carrier_projection_strength_manifest": carrier_projection.get(
                    "strength_manifest"
                ),
                "carrier_projection_strength_column": str(
                    carrier_projection.get(
                        "strength_column", "ascr_carrier_residual_strength"
                    )
                ),
            }
        )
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
        generation_args = _generation_namespace(config["generation"])
        stages = ["generation"]
        if (config.get("evaluation") or {}).get("composite_quality"):
            stages.append("composite_quality")
        print(
            json.dumps(
                {
                    "config": str(args.config.resolve()),
                    "stages": stages,
                    "output_dir": config["generation"].get("output_dir"),
                    "ascr_tail_gradient_controller_checkpoint": (
                        str(generation_args.ascr_tail_gradient_controller_checkpoint)
                        if getattr(
                            generation_args,
                            "ascr_tail_gradient_controller_checkpoint",
                            None,
                        ) is not None
                        else None
                    ),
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
