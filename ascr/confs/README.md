# Configuration index

`experiments/registry.csv` remains the authority for whether an experiment can support a paper claim. A YAML `status` field describes execution state at the time the file was written; it does not override the registry.

Files stay in one directory because many scripts and frozen manifests contain exact paths. This index supplies the lifecycle boundary without breaking those references.

`registry.csv` provides machine-readable coverage for every YAML file. The
human-readable tables below retain the scientific explanation for each group.

## RCCP structural gate

`ascr_rccp_v1.yml` filters the Local--Global x0 residual through a
CBIS-train real-reference subspace before the unchanged ASCR rectification.
Its matched controls are `ascr_rccp_random_basis_v1.yml`,
`ascr_rccp_norm_only_v1.yml`, and `ascr_rccp_parent_v1.yml`. Build the bank
with `scripts/build_rccp_reference_bank.py` before running these configs.

## Current locks and completed comparison protocols

| Configuration | Lifecycle | Purpose |
| --- | --- | --- |
| `ascr_repaired_final_lock_v1.yml` | final lock | Hash-locked repaired ASCR model and results. |
| `ascr_rectification_repaired_v1_frozen.yml` | frozen | Single-transfer repaired rectification protocol. |
| `ascr_real_reference_distribution_v3.yml` | current development reference | Real-reference conditional distribution v3; fixed reducer settings are downstream and must not be retuned on external data. |
| `ascr_strc_v1.yml` | implementation ready; predictor pending | Optional sample tail-response conditioning on top of v3. It is default-off until a paired-response predictor is trained and locked. |
| `ascr_constraint_leave_one_out_v1.yml` | completed formal evidence | Five-seed constraint leave-one-out study. |
| `locked_candidate_full_mammogram_v1.yml` | completed negative stress test | Locked full-mammogram proposal/reducer transfer; not a new selection surface. |
| `sota_comparison_v1.yml` | completed lock | LeFusion/GCDM comparison is complete; retained as the immutable selection and transfer record. |
| `sota_gcdm_cbis_override_v1.yml` | completed adaptation | CBIS-specific GCDM training override retained for provenance; no new run is planned. |
| `vindr_external_patch256_frozen_v1.yml` | pre-evaluation external lock | Frozen VinDr test-only cohort and deterministic 256x256 patch construction; model, threshold and post-processing selection on VinDr are forbidden. |

## Canonical training ancestry

| Configuration | Lifecycle | Purpose |
| --- | --- | --- |
| `cbis_global.yml` | retained ancestry | Global diffusion training. |
| `cbis_local.yml` | retained ancestry | Original Local diffusion training. |
| `cbis_local_64_filtered.yml` | retained ancestry | Historical filtered Local variant. |
| `cbis_local_80_filtered.yml` | retained ancestry | Final Local-80 training family. |
| `cbis_local_80_filtered_dense_resume.yml` | retained resume | Historical 25k resume point. |
| `cbis_local_80_filtered_v2.yml` | retained ancestry | Local-80 protocol variant. |
| `cbis_ascr.yml` | retained ancestry | Original ASCR pipeline entry. |
| `ascr_v3e_n128.yml` | retained ancestry | Original selected ASCR generation setup. |

## Completed mechanism and scope studies

| Configuration | Registry interpretation |
| --- | --- |
| `ascr_mechanism_ablation_v1.yml` | Canonical/supporting mechanism comparison input. |
| `ascr_rectification_diagnosis_v1.yml` | Diagnostic parent protocol that produced the repaired model. |

## Closed negative or invalid directions

Their configuration files were removed on 2026-08-04 after the purpose,
metrics, stop reason, and evidence boundary had been consolidated in
`experiments/registry.csv`, the closed-experiment ledger, and
`docs/tables/closed_experiment_source_cleanup_2026-08-04.csv`. The retained
`ascr_external_fp_repair_v1_frozen.yml` is a completed locked transfer record,
not an active repair direction.

## Completed exploratory rectification diagnostics

These are retained for mechanism provenance and should not be launched as new mainline searches:

- `ascr_component_adaptive_topk_v1.yml`
- `ascr_component_coverage_v1.yml`
- `ascr_componentwise_guide_v1.yml`
- `ascr_conditional_contrast_v1.yml`

The frozen choice remains `rect_step_020`; checkpoint selection is closed.
