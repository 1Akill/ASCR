"""Command-line configuration for downstream patch experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from dmgr_medical.patch_models import MODEL_ARCHITECTURES


def build_parser(description: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--copy-paste-manifest", type=Path, required=True)
    parser.add_argument("--simple-insert-manifest", type=Path, required=True)
    parser.add_argument("--ascr-manifest", type=Path, required=True)
    parser.add_argument("--extra-synthetic-manifest", action="append", default=[],
        help="Additional synthetic positive group as NAME=PATH.")
    parser.add_argument(
        "--counterfactual-twin-manifest",
        action="append",
        default=[],
        help=(
            "Carrier-twin negatives as NAME=PATH. NAME must identify a synthetic "
            "positive group; twins replace the same number of real negatives."
        ),
    )
    parser.add_argument("--include-group", action="append",
        help="Train only selected group(s). Can be repeated.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=80)
    parser.add_argument("--model-arch", choices=sorted(MODEL_ARCHITECTURES), default="small_cnn")
    parser.add_argument("--synthetic-limit", type=int, default=256)
    parser.add_argument("--seed", type=int, default=9101)
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--sampler-seed", type=int)
    parser.add_argument("--augmentation-seed", type=int)
    parser.add_argument("--negative-crop-seed", type=int)
    parser.add_argument("--negative-crop-manifest", type=Path)
    parser.add_argument("--hard-negative-manifest", type=Path)
    parser.add_argument("--hard-negative-fraction", type=float)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-train-augmentation", action="store_true")
    parser.add_argument("--random-translate-px", type=int, default=4)
    parser.add_argument(
        "--real-positive-translate-px",
        type=int,
        default=0,
        help=(
            "A2: random translate applied ONLY to real-positive patches "
            "(breaks centering prior). 0 disables. e.g. 24."
        ),
    )
    parser.add_argument("--random-intensity-shift", type=float, default=0.04)
    parser.add_argument("--random-contrast", type=float, default=0.08)
    parser.add_argument("--random-noise-std", type=float, default=0.015)
    parser.add_argument("--random-gamma-min", type=float, default=1.0)
    parser.add_argument("--random-gamma-max", type=float, default=1.0)
    parser.add_argument("--photometric-probability", type=float, default=1.0)
    parser.add_argument("--negative-photometric-scale", type=float, default=1.0)
    parser.add_argument("--fresh-augmentation-per-draw", action="store_true")
    parser.add_argument("--fresh-negative-augmentation-per-draw", action="store_true")
    parser.add_argument("--random-blur-sigma-min", type=float, default=0.0)
    parser.add_argument("--random-blur-sigma-max", type=float, default=0.0)
    parser.add_argument("--random-blur-probability", type=float, default=0.0)
    parser.add_argument("--scanner-consistency-weight", type=float, default=0.0)
    parser.add_argument("--scanner-consistency-margin", type=float, default=0.1)
    parser.add_argument("--scanner-positive-consistency-multiplier", type=float, default=1.0)
    parser.add_argument("--source-balanced-batches", action="store_true")
    parser.add_argument(
        "--spacr-phase-components",
        type=str,
        default=None,
        help=(
            "SPACR strength-paced schedule as 'phase1|phase2|...' where each "
            "phase lists allowed strength components comma-separated, e.g. "
            "'0,1|2|3|4' = easy-to-hard (0.05/0.10 -> 0.25 -> 0.50 -> s*). "
            "Components are the balanced-locked-cycle indices from the "
            "conditional_reference_distribution_strengths convention "
            "(0=0.05, 1=0.10, 2=0.25, 3=0.50, 4=real-reference). "
            "Implies --source-balanced-batches."
        ),
    )
    parser.add_argument(
        "--morph-rebalance-json",
        type=str,
        default=None,
        help=(
            "Path to JSON mapping primary morphology -> sample weight for "
            "candidate B (frequency rebalancing). Implies source-balanced "
            "batches."
        ),
    )
    parser.add_argument("--synthetic-positive-per-batch", type=int, default=4)
    parser.add_argument("--synthetic-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--counterfactual-loss-weight",
        type=float,
        default=1.0,
        help="Loss weight applied only to sources prefixed with counterfactual_.",
    )
    parser.add_argument(
        "--loss-name", choices=("bce", "focal", "pauc_cvar"), default="bce"
    )
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--pauc-beta", type=float, default=0.2)
    parser.add_argument("--pauc-margin", type=float, default=1.0)
    parser.add_argument("--pauc-eta", type=float, default=0.1)
    parser.add_argument("--mixstyle-probability", type=float, default=0.0)
    parser.add_argument("--mixstyle-alpha", type=float, default=0.1)
    parser.add_argument("--swa-start-step", type=int, default=0)
    parser.add_argument("--spectral-hf-target-rms", type=float)
    parser.add_argument("--spectral-hf-sigma", type=float, default=1.0)
    return parser


def parse_args(argv: Sequence[str] | None = None, *, description: str | None = None) -> argparse.Namespace:
    return build_parser(description).parse_args(argv)


def resolve_component_seeds(args: argparse.Namespace) -> argparse.Namespace:
    for name in ("model_seed", "sampler_seed", "augmentation_seed", "negative_crop_seed"):
        if getattr(args, name) is None:
            setattr(args, name, int(args.seed))
    return args


def validate_hard_negative_args(args: argparse.Namespace) -> None:
    fraction = args.hard_negative_fraction
    if fraction is None:
        if args.hard_negative_manifest is not None:
            raise ValueError("hard-negative manifest requires --hard-negative-fraction")
        return
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("hard-negative fraction must be between 0 and 1")
    if fraction > 0 and args.hard_negative_manifest is None:
        raise ValueError("positive hard-negative fraction requires a hard-negative manifest")
