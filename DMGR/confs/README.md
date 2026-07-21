# Configuration index

`experiments/registry.csv` remains the authority for whether an experiment can support a paper claim. A YAML `status` field describes execution state at the time the file was written; it does not override the registry.

Files stay in one directory because many scripts and frozen manifests contain exact paths. This index supplies the lifecycle boundary without breaking those references.

## Current locks and completed comparison protocols

| Configuration | Lifecycle | Purpose |
| --- | --- | --- |
| `ascr_repaired_final_lock_v1.yml` | final lock | Hash-locked repaired ASCR model and results. |
| `ascr_rectification_repaired_v1_frozen.yml` | frozen | Single-transfer repaired rectification protocol. |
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
| `full_mammogram_evaluation_v1.yml` | Negative scope-boundary result; patch-trained models do not transfer to full images. |
| `ascr_rectification_diagnosis_v1.yml` | Diagnostic parent protocol that produced the repaired model. |

## Stopped negative or invalid directions

| Configuration | Stop reason |
| --- | --- |
| `paired_ascr_v1.yml` | Frozen-test non-inferiority failed. |
| `paired_ascr_bnlocked_v2.yml` | Pair loss did not beat its lambda-zero control. |
| `ntis_v1.yml` | Classifier-gradient gate selected no candidates. |
| `representation_sign_recovery_v1.yml` | TSUS/representation gate showed unstable normal-tail ordering. |
| `ascr_external_fp_factorial_v1.yml` | Fresh-only arm was invalid because weighted sampling did not emit draw indices. |
| `ascr_external_fp_repair_v1_frozen.yml` | Locked transfer completed, but lower INbreast FP came with unacceptable sensitivity loss; it does not replace `rect_step_020`. |
| `ascr_external_fp_negative_fresh_v1.yml` | Passed the one-seed legacy gate but was dominated by balance-only and did not advance. |
| `ascr_external_fp_factorial_v2.yml` | Balance-only improved clean and mean-stress CPM but failed five-seed worst-stress FP/CPM gates. |
| `ascr_external_fp_bilateral_consistency_v1.yml` | Reduced noise FP and improved blur CPM, but collapsed noise-positive CPM and failed the corrected mean-stress gate. |
| `ascr_external_fp_bilateral_consistency_v2.yml` | Stronger positive preservation caused moving-anchor collapse and failed clean/mean-stress CPM gates. |
| `ascr_rectification_trust_region_v1.yml` | Trust-region repair did not establish downstream benefit. |
| `ascr_rectification_trust_region_mean_floor_v1.yml` | Mean-floor candidate did not beat repaired ASCR. |

## Completed exploratory rectification diagnostics

These are retained for mechanism provenance and should not be launched as new mainline searches:

- `ascr_component_adaptive_topk_v1.yml`
- `ascr_component_coverage_v1.yml`
- `ascr_componentwise_guide_v1.yml`
- `ascr_conditional_contrast_v1.yml`

The frozen choice remains `rect_step_020`; checkpoint selection is closed.
