#!/usr/bin/env python
"""Run a versioned trajectory-rectification sampling config."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    config = _expand(config)
    generation = config.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("Config must contain a 'generation' mapping")
    return config


def _append_option(command: list[str], key: str, value: Any) -> None:
    option = f"--{key.replace('_', '-')}"
    if isinstance(value, bool):
        if value:
            command.append(option)
        return
    if value is None:
        return
    if isinstance(value, list):
        for item in value:
            command.extend([option, str(item)])
        return
    command.extend([option, str(value)])


def build_command(config: dict[str, Any], repo_root: Path) -> list[str]:
    generation = config["generation"]
    command = [
        sys.executable,
        str(repo_root / "scripts" / "sample_global_local_rectified.py"),
    ]
    for key, value in generation.items():
        _append_option(command, key, value)
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved command without executing sampling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config = _load_config(args.config)
    command = build_command(config, repo_root)
    print(shlex.join(command))
    if not args.dry_run:
        subprocess.run(command, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
