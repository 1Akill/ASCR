# Storage cleanup — 2026-07-31

## Batch 1 scope

The active experiment volume was at 94% utilization before the first batch.
That batch removed only reproducible old model weights and candidate tables
that were superseded or verified as duplicates. Reports, metric tables,
configurations, training records, safety gates, and current external candidate
tables were kept in batch 1; later sections record the wider scopes of batches
2--5.

| Group | Files | Bytes | Reason |
|---|---:|---:|---|
| `downstream/backbone_comparison_v1/**/model.pt` | 60 | 3,011,687,660 | Supporting backbone diagnostic; retained FROC reports and training/validation records |
| `repaired-ascr-backbone-confirmation-v1/**/model.pt` | 30 | 2,341,362,550 | Negative validation-only diagnostic; retained analysis and metrics |
| `ascr-dual-scale-candidate-gate-v1/**/candidate_scores.csv` | 10 | 240,709,169 | Failed gate; retained summaries, metrics, configs, and safety report |
| `ascr-conservative-candidate-gate-v2-frozen/**/candidate_scores.csv` | 10 | 230,844,987 | Superseded by v3 tables; retained checkpoints and analyses |
| `ascr-conservative-candidate-gate-v2/seed9201/{candidate_scores.csv,model.pt}` | 2 | 18,174,418 | Superseded single-seed screen; retained report and summary |
| `ascr-image-relative-candidate-gate-v3/cbis/seed*/candidate_scores.csv` | 5 | 82,581,364 | Verified row-identical to the CBIS subsets of the retained external tables |
| **Total** | **117** | **5,925,360,148** | **5.518 GiB** |

## Explicit exclusions

The cleanup does not touch external datasets, generator training checkpoints,
LeFusion or GCDM checkpoints, the locked GCDM 5k checkpoint, SOTA result tables,
the current ASCR v3 candidate source, archived 2026-07-14 evidence, or
`ascr-image-relative-candidate-gate-v3/external/seed*/candidate_scores.csv`.

The removed model weights can be recreated only by retraining. Their derived
reports and tabular evidence remain available.

## Outcome

- Deleted files: 117
- Deleted bytes: 5,925,360,148 (5.518 GiB)
- Experiment-volume utilization: 94% before cleanup, 86% after cleanup
- Available space after cleanup: 11 GiB
- Required reports and summaries checked: 11 present, 0 missing
- Current v3 external candidate tables checked: 5 present
- Current ASCR candidate-source tables checked: 5 present
- Locked GCDM 5k checkpoint checked: present

## Batch 2

The second cleanup batch applies the same evidence-preserving rule to 33 failed,
negative, or superseded ASCR branches, Paired-ASCR negative branches, archived
legacy detector weights, and negative downstream detector weights.

Deleted file classes are model/checkpoint files, array and estimator caches,
generated images outside report/analysis/figure directories, explicitly named
candidate-level raw tables, and large candidate/detail/prediction record tables.
All Markdown reports, JSON safety/config files, YAML configurations, logs,
summary/FROC CSV tables, and report figures are retained.

- Planned files: 14,639
- Planned bytes: 2,251,798,987 (2.097 GiB)
- Final-provenance references among targets: 0
- Largest removable groups:
  - carrier residual offsets v2: 406.2 MiB
  - carrier residual screen v1: 256.0 MiB
  - archived legacy model weights: 252.3 MiB
  - Paired-ASCR v1 binary/image intermediates: 173.2 MiB
  - blob-isotropic v8 intermediates: 135.4 MiB
  - real-reference-adaptive v2 intermediates: 135.1 MiB

### Batch 2 outcome

- Deleted files: 14,639
- Deleted bytes: 2,251,798,987 (2.097 GiB)
- Cleaned experiment roots retaining text/table evidence: 33 of 33
- Archived legacy model weights remaining: 0
- Experiment-volume utilization after batch 2: 83%
- Available space after batch 2: 13 GiB

Across both batches, 14,756 files and 8,177,159,135 bytes (7.615 GiB) were
removed. Current v3 external candidate tables, current ASCR source candidate
tables, external datasets, and locked baseline checkpoints remain intact.

## Batch 3

The third cleanup batch removed only the user-approved low-risk tier. Before
deletion, every target was checked against `final_provenance_v2`; none was
referenced. The selected final checkpoints, aggregate metrics, JSON locks, and
analysis reports were verified separately and retained.

| Group | Files | Bytes | Reason |
|---|---:|---:|---|
| `training/local-80-filtered/checkpoints/step_0025000.pt` | 1 | 402,498,781 | Intermediate resume point; retained final `step_0030000.pt` |
| `sota-cbis-v1/lefusion/checkpoints/model-{1,2}.pt` | 2 | 573,922,532 | Unselected checkpoints; retained locked `model-3.pt` |
| `full-mammogram-evaluation-v1/{inbreast,validation,test}/candidates.csv` | 3 | 203,511,279 | Candidate-level raw rows; retained metrics, CPM summaries, locks, JSON, and reports |
| Eleven negative/supporting FROC `froc_positive_details.csv` files | 11 | 191,701,142 | Candidate-level detail rows; retained each `froc_metrics.csv` and its registered conclusion/report artifact |
| **Total** | **17** | **1,371,633,734** | **1.277 GiB** |

The FROC detail group covers the backbone comparison, seed-instability,
counterfactual-filter, ring-filter, hard-negative, gray-shortcut,
AI-artifact-negative, and Paired-ASCR exploratory evaluations. Canonical CBIS,
external, LeFusion, GCDM, and current ASCR FROC details were not included.

### Batch 3 outcome

- Deleted files: 17
- Deleted logical bytes: 1,371,633,734 (1.277 GiB)
- Remaining target matches after deletion: 0
- Explicitly checked retained artifacts: 23 present, 0 missing
- Experiment-volume utilization: 83% before cleanup, 81% after cleanup
- Available space: 13,054,705,664 bytes before cleanup; 14,426,378,240 bytes after cleanup

Across all three batches, 14,773 files and 9,548,792,869 bytes (8.893 GiB)
were removed. The removed checkpoints require retraining to reproduce, while
the removed candidate/detail tables require rerunning evaluation. Their
selected successors, aggregate evidence, configurations, and reports remain.

## Batch 4

The fourth cleanup batch follows the storage-root classification in
`ascr/experiments/ascr_storage_roots.csv`. It affects only seven of the 43
closed ASCR roots. The three active roots and four formal-evidence roots are
protected in full.

| Group | Files | Bytes | Retained evidence |
|---|---:|---:|---|
| Image-relative gate external candidate rows | 5 | 159,773,024 | Paired comparison tables, per-seed summary, report, and safety gate |
| Candidate-label audit labeled rows | 5 | 70,928,061 | Label counts, training audits, rule metrics, configs, and reports |
| Trust-region mean-floor FROC detail rows | 2 | 15,815,139 | FROC aggregates, five-seed CPM analysis, configs, and reports |
| Trust-region reproducible PNG intermediates | 5,516 | 59,883,135 | Generation/calibration manifests, rectification traces, audit tables, configs, reports, and quality gates |
| Failed dual-scale and conservative-gate checkpoints | 10 | 12,096,490 | Per-seed metrics, training histories, configs, reports, and safety gates |
| **Total** | **5,538** | **318,495,849** | **0.297 GiB** |

Before deletion, none of the selected paths occurred in
`final_provenance_v2`. Cleanup used explicit file-class and closed-root
boundaries. It did not remove any external dataset, current v3/SWA/reducer
artifact, formal ASCR evidence, SOTA result, LeFusion/GCDM checkpoint, or GCDM
5k checkpoint.

### Batch 4 outcome

- Remaining selected target matches: 0
- Active and formal-evidence roots checked: 7 present of 7
- Explicit retained reports, summaries, traces, configs, and safety gates: 10 present of 10
- Logical bytes removed: 318,495,849
- Physical available-space increase: 335,998,976 bytes
- Experiment-volume utilization after cleanup: 81%
- Available experiment-volume space after cleanup: 14,762,184,704 bytes

Across all four batches, 20,311 files and 9,867,288,718 logical bytes (9.190
GiB) were removed. The current mainline and formal evidence remain intact.

## Batch 5

The fifth pass organizes the wider workspace rather than only `ascr-*` roots.
It removes closed-branch training records, unregistered old evaluation detail,
local caches, and reproducible exports while repairing the current experiment
indexes. No selected path appears in `final_provenance_v1`,
`final_provenance_v2`, or `artifact_manifest.csv`.

| Storage area | Files | Logical bytes | Physical available-space increase |
|---|---:|---:|---:|
| Experiment volume | 927 | 479,950,083 | 482,365,440 |
| Repository-local ignored/generated files | 348 | 327,750,852 | 327,778,304 |
| **Total** | **1,275** | **807,700,935** | **810,143,744** |

The experiment-volume group comprises 912 closed-branch records/checkpoints
and 15 candidate-level files from two unregistered old external evaluations.
The repository-local group comprises same-text literature PDFs, reproducible
on-demand Python alternate-figure TIFF exports, runtime caches, one invalid
HTML response, and ignored IdeaSpark intermediates. The current R submission
figure bundle remains complete.

After batch 5, the experiment volume is at 80% utilization with approximately
15 GB available. Across all five batches, 21,586 files and 10,674,989,653
logical bytes (9.942 GiB) were removed. The later data-root retirement and
documentation consolidation are recorded in
`../experiments/RETIRED_EXPERIMENT_DATA_LEDGER_2026-08-04.md`.

## Batch 6 — closed-root retirement (2026-08-01)

At the user's direction, the remaining 43 ASCR roots classified as `closed`
were retired after their experiment roles and terminal results were
consolidated into a durable Markdown ledger and a machine-readable CSV. The
deletion set contained 2,329 files and 226,640,282 logical bytes (216.141
MiB). Its path intersection with both `final_provenance_v1` and
`final_provenance_v2` was zero.

The three active roots and four formal-evidence roots were excluded by exact
name and remain byte-for-byte unchanged from the pre-deletion audit. After the
retirement, only these seven top-level `ascr-*` directories remain. The total
number of top-level experiment-data directories fell from 75 to 32.

Across all six batches, 23,915 files and 10,901,629,935 logical bytes (10.153
GiB) were removed. The closed-experiment record is
`docs/experiments/CLOSED_ASCR_EXPERIMENT_LEDGER_2026-08-01.md`; exact per-root
counts are in `docs/tables/closed_ascr_deleted_roots_2026-08-01.csv`.
