"""Command-line configuration for the frozen downstream detector."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from dmgr_medical.patch_models import MODEL_ARCHITECTURES


def build_parser(description: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--group-name", default="real_reference_distribution")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=80)
    parser.add_argument(
        "--model-arch", choices=sorted(MODEL_ARCHITECTURES), required=True
    )
    parser.add_argument("--synthetic-limit", type=int, default=66)
    parser.add_argument("--seed", type=int, default=9101)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--sampler-seed", type=int, default=9101)
    parser.add_argument("--augmentation-seed", type=int, default=9101)
    parser.add_argument("--negative-crop-seed", type=int, default=9101)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--swa-start-step", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--synthetic-positive-per-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--random-translate-px", type=int, default=4)
    parser.add_argument("--random-intensity-shift", type=float, default=0.04)
    parser.add_argument("--random-contrast", type=float, default=0.08)
    parser.add_argument("--random-noise-std", type=float, default=0.015)
    parser.add_argument("--photometric-probability", type=float, default=1.0)
    return parser


def parse_args(
    argv: Sequence[str] | None = None, *, description: str | None = None
) -> argparse.Namespace:
    return build_parser(description).parse_args(argv)
