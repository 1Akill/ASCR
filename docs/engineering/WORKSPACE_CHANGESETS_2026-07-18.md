# Workspace changeset map

This document separates the currently uncommitted work by scientific purpose. It is a commit-planning aid, not an experiment registry.

## Repaired ASCR and mechanism evidence

- Core implementation: `dmgr_medical/ascr.py`, `dmgr_medical/ascr_pipeline.py`, `run_ascr_pipeline.py`.
- Diagnosis and audit: `scripts/run_ascr_rectification_diagnosis.py`, `scripts/run_ascr_mechanism_ablation.py`, `scripts/audit_ascr_mechanism_ablation.py`.
- Configurations: repaired lock, mechanism ablation, and retained component diagnostics under `confs/`; stopped trust-region variants were removed after consolidation.
- Verification: `tests/test_ascr.py`, `tests/test_ascr_rectification_diagnosis.py`, `tests/test_ascr_mechanism_ablation.py`, `scripts/verify_ascr_final_lock.py`.
- Reports: repaired mechanism, trust-region and metric-analysis documents under `/root/code/docs/experiments/`.

## Final metrics and full-mammogram scope audit

- Metrics: `dmgr_medical/evaluation/final_metrics.py`, `scripts/evaluate_ascr_final_generation_metrics.py`, `scripts/bootstrap_frozen_cbis_by_patient.py`.
- Full-image evaluation: `dmgr_medical/evaluation/full_mammogram.py` and the retained locked-candidate runner `scripts/run_locked_candidate_full_mammogram.py`.
- Tests: `tests/test_final_metrics.py`, `tests/test_full_mammogram_evaluation.py`.
- Interpretation: the full-mammogram result is a registered negative scope boundary and does not replace patch-level CPM.

## Closed NTIS and representation-recovery branch

The implementation, runners, tests, and stopped configurations were removed
on 2026-08-04. Their negative conclusions remain in `experiments/registry.csv`
and `docs/experiments/CLOSED_ASCR_EXPERIMENT_LEDGER_2026-08-01.md`.

## SOTA adaptation

- Protocols: `confs/sota_comparison_v1.yml`, `confs/sota_gcdm_cbis_override_v1.yml`.
- Data adapters: `scripts/prepare_sota_cbis_data.py`, `scripts/prepare_sota_locked_pairs.py`.
- Output adapter: `scripts/package_sota_locked_outputs.py`.
- Third-party modifications: reproducible patches and overlays under `vendor_patches/`; upstream checkouts remain under ignored `external/` directories.
- Current policy: LeFusion uses the pre-validation training-loss-selected 15k checkpoint and fixed RePaint 2/2 sampling. GCDM remains pending formal training and validation-only selection.

## Suggested commit order

1. Repaired ASCR core, tests and final lock.
2. Final metrics and full-mammogram scope audit.
3. SOTA adapters, vendor patches and locked protocol.
4. Documentation, literature archive and registry updates.
