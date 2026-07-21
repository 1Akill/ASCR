# Project Architecture

This document defines the intended boundaries of the DMGR medical workspace.
It is the first reference for deciding where new code belongs.

## Source Of Truth

- `dmgr_medical/`: reusable data, generation, training, and evaluation code.
- `scripts/`: thin CLIs and bounded experiment runners.
- `confs/`: versioned configuration for repeatable mainline runs.
- `experiments/registry.csv`: status and canonical artifact locations for experiments.
- `../research_positioning_v1/current_paper_evidence_2026-07-14.md`: current paper-result wording and frozen CBIS table.
- `../protocols/PAIRED_ASCR_PROTOCOL.md`: Paired-ASCR v1 reproducibility boundary; v1 is complete and its frozen CBIS non-inferiority endpoint failed.
- `docs/AI_ARTIFACT_HARD_NEGATIVE_PROTOCOL.md`: gate for any future AI-artifact hard-negative work.
- `docs/FULL_MAMMOGRAM_EVALUATION_PROTOCOL.md`: locked evaluation-only protocol for FP per complete mammogram.
- external data root: datasets, checkpoints, generated images, and reports.

Do not infer result validity from a directory name alone. The experiment
registry distinguishes canonical, exploratory, negative, and invalid runs.

## Package Boundaries

```text
dmgr_medical/
├── data/                    # CBIS manifests, datasets, and patch extraction
├── downstream/              # Patch-detector records, datasets, training, and reports
├── evaluation/              # FROC, quality, leakage, and diagnostic metrics
├── ascr.py                  # ASCR mechanism
├── ascr_pipeline.py         # ASCR orchestration
├── composition.py           # Simple insert, copy-paste, and composition primitives
├── ddpm_inpainting.py       # Mask-conditioned DDPM baseline
├── spade_baseline.py        # Mask-conditioned SPADE baseline
├── patch_models.py          # Downstream detector backbone factory
├── signal_calibration.py    # CBIS-train-only lesion signal calibration
├── sampling.py              # Diffusion sampling helpers
└── training.py              # Shared diffusion training helpers
```

Reusable logic belongs in the package. A script may parse arguments, call
package functions, write artifacts, and print a summary; it should not become
a second implementation of a model or metric.

## Supported Evaluation Protocol

The canonical downstream comparison uses:

- patient-separated CBIS validation data for threshold calibration;
- INbreast only as an external evaluation cohort;
- FP/image targets `0.25, 0.5, 1, 2, 4`;
- CPM as the mean sensitivity across those five targets;
- identical downstream seeds and training protocol for paired method comparisons.

Results that use INbreast for selection or tune positive and negative samples
with different augmentation strength are not canonical.

## Current Technical Debt

Downstream patch training is now split by responsibility:

```text
dmgr_medical/downstream/
├── config.py                # CLI schema and argument validation
├── records.py               # Manifest readers and immutable patch records
├── datasets.py              # Image loading and deterministic augmentation
├── samplers.py              # Controlled positive/negative batch sampling
├── metrics.py               # Patch-classification validation metrics
├── trainer.py               # Single-group training and checkpoint writing
├── experiment.py            # Comparable augmentation-group construction
└── reporting.py             # CSV and Markdown summaries
```

`scripts/train_downstream_patch_classifier.py` is a compatibility CLI. Keep
new reusable behavior in the package and preserve its existing arguments,
checkpoint keys, and artifact filenames.

The experiment runner scripts are retained for reproducibility. New one-off
runners should be added only when a configuration file cannot express the run.

The next major cleanup target is the inconsistent manifest and provenance
schema across ASCR, SPADE, DDPM, and Poisson generation workflows.
