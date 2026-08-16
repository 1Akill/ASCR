#!/usr/bin/env python
"""Run the frozen ASCR generation pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.ascr_pipeline import run as run_ascr_generation


_PATH_KEYS = {
    "global_checkpoint",
    "local_checkpoint",
    "background_dir",
    "local_dir",
    "background_manifest",
    "local_manifest",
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
        config = _expand(yaml.safe_load(handle))
    if not isinstance(config, dict) or not isinstance(config.get("generation"), dict):
        raise ValueError("Config must contain a generation mapping")
    return config


def generation_namespace(generation: dict[str, Any]) -> argparse.Namespace:
    values = dict(generation)
    for key in _PATH_KEYS:
        if values.get(key) is not None:
            values[key] = Path(values[key])
    return argparse.Namespace(**values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    generation = generation_namespace(config["generation"])
    if args.dry_run:
        print(
            json.dumps(
                {
                    "config": str(args.config.resolve()),
                    "output_dir": str(generation.output_dir),
                    "count": generation.count,
                    "seed": generation.seed,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    result = run_ascr_generation(generation)
    print(json.dumps({"generation_manifest": result["manifest"]}, indent=2))


if __name__ == "__main__":
    main()
