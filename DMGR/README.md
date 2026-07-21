# DMGR Medical Implementation Workspace

当前项目任务、正式结果、失败实验和唯一下一步见 [`../CURRENT_STATUS.md`](../CURRENT_STATUS.md)。不要从单个输出目录或历史计划推断当前结论。

This repository contains the CBIS-DDSM implementation code used by the current
research mainline.

The canonical research positioning, task decomposition, and baseline plan now
live in `../docs/README.md` and `../docs/research_positioning_v1/`.

Read these first:

- `../README.md`
- `../docs/README.md`
- `../docs/research_positioning_v1/paper_storyline_v1.md`
- `../docs/experiments/EXPERIMENT_LOG.md`

## Repository Layout

```text
DMGR/
├── dmgr_medical/                  # CBIS data, diagnostics, sampling, training helpers
├── guided_diffusion/              # Diffusion and UNet implementation
├── scripts/                       # CLI entry points for preprocessing, sampling, evaluation
├── confs/                         # Training configs
├── experiments/                   # Canonical experiment registry and status
├── docs/                          # Migration pointer to the workspace-level documentation index
├── papers/                        # Machine-local literature cache; entire directory ignored by Git
├── vendor_patches/                # Reproducible patches for ignored third-party checkouts
├── tests/                         # Unit and CLI tests
├── requirements-medical.txt
├── requirements-torch-cu128.txt
└── pyproject.toml
```

Experiment artifacts are expected outside the source tree:

```bash
export DMGR_REPO=/path/to/DMGR
export DMGR_DATA_ROOT=/path/to/dmgr-data
export CBIS_DATA_ROOT=/path/to/cbis-ddsm-archive
```

The data root should contain generated patches, checkpoints, synthetic
composites, downstream outputs, reports, and the final experiment log.

In the current workspace, `/root/autodl-tmp/` is the live heavy-artifact root.
The repository-level `../autodl-tmp/` contains only selected lightweight Git
snapshots for provenance and must not be used as a new output root.

## Installation

```bash
cd "$DMGR_REPO"
python -m pip install -r requirements-torch-cu128.txt
python -m pip install -r requirements-medical.txt
python -m pip install --editable .
```

Run the test suite:

```bash
python -m pytest -q
```

All scripts under `scripts/` are compatibility wrappers around the package
modules and can still be executed directly from the repository root, for
example:

```bash
python -m dmgr_medical.evaluation.generation --help
```

See `../docs/engineering/ARCHITECTURE.md` for module boundaries, `scripts/README.md` for a
grouped CLI index, `confs/README.md` for configuration lifecycle, and
`experiments/registry.csv` before reusing any result.

## CBIS-DDSM Preprocessing

Build the calcification manifest:

```bash
python scripts/build_cbis_manifest.py \
  --data-root "$CBIS_DATA_ROOT" \
  --output "$DMGR_DATA_ROOT/manifests/calcification_manifest.csv" \
  --val-fraction 0.2 \
  --seed 42
```

Generate Global and Local training patches:

```bash
python scripts/generate_cbis_patches.py \
  --manifest "$DMGR_DATA_ROOT/manifests/calcification_manifest.csv" \
  --output-dir "$DMGR_DATA_ROOT/patches-v1" \
  --splits train val \
  --global-size 256 \
  --local-size 96 \
  --global-per-image 4 \
  --local-per-lesion 2 \
  --mask-threshold 127 \
  --seed 42
```

The current research docs in `../docs/research_positioning_v1/` describe the
active positioning, assumptions, and open questions. Experiment conclusions are
merged into `../docs/experiments/EXPERIMENT_LOG.md`.

## Core CLIs

- `scripts/train_diffusion.py`: train a single-channel Global or Local diffusion branch.
- `scripts/sample_medical.py`: sample from an EMA checkpoint with DDPM/DDIM.
- `scripts/reject_generated_samples.py`: nearest-neighbor, duplicate, and morphology-aware rejection.
- `scripts/compose_synthetic_dataset.py`: build copy-paste, simple insert, and mask-inpaint baselines.
- `scripts/evaluate_composites.py`: measure boundary artifacts, lesion signal, repetition, and memorization.
- `scripts/train_downstream_patch_classifier.py`: downstream patch classifier with
  Small CNN, ResNet-18, DenseNet-121, EfficientNet-B0, and ConvNeXt-Tiny
  backbones. It is a compatibility CLI over the reusable
  `dmgr_medical/downstream/` package.
- `dmgr_medical/evaluation/generation.py` and `scripts/evaluate_generation.py`: generated patch quality screening.
- `dmgr_medical/evaluation/froc.py` and `scripts/evaluate_froc.py`: real lesion-level FROC with fixed FP/image targets.
- `dmgr_medical/evaluation/weak_detection.py` and `scripts/evaluate_weak_detection.py`: weak detector evaluation.
- `dmgr_medical/evaluation/split_leakage.py` and `scripts/audit_split_leakage.py`: leakage and split audit.
- `run_ascr_pipeline.py`: run the ASCR mainline generation and composite evaluation pipeline.

Run the ASCR pipeline:

```bash
python run_ascr_pipeline.py --config confs/cbis_ascr.yml
```

Add `--dry-run` to print the intended stages without executing them.

## License

This project keeps the upstream DMGR academic-use license terms. Confirm data
and checkpoint redistribution rights before releasing any derived artifacts.
