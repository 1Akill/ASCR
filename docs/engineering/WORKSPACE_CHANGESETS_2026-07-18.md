# Workspace changeset map

This document separates the currently uncommitted work by scientific purpose. It is a commit-planning aid, not an experiment registry.

## Repaired ASCR and mechanism evidence

- Core implementation: `dmgr_medical/ascr.py`, `dmgr_medical/ascr_pipeline.py`, `run_ascr_pipeline.py`.
- Diagnosis and audit: `scripts/run_ascr_rectification_diagnosis.py`, `scripts/run_ascr_mechanism_ablation.py`, `scripts/audit_ascr_mechanism_ablation.py`.
- Configurations: repaired lock, mechanism ablation, component diagnostics and stopped trust-region variants under `confs/`.
- Verification: `tests/test_ascr.py`, `tests/test_ascr_rectification_diagnosis.py`, `tests/test_ascr_mechanism_ablation.py`, `scripts/verify_ascr_final_lock.py`.
- Reports: repaired mechanism, trust-region and metric-analysis documents under `/root/code/docs/experiments/`.

## Final metrics and full-mammogram scope audit

- Metrics: `dmgr_medical/evaluation/final_metrics.py`, `scripts/evaluate_ascr_final_generation_metrics.py`, `scripts/bootstrap_frozen_cbis_by_patient.py`.
- Full-image evaluation: `dmgr_medical/evaluation/full_mammogram.py`, `scripts/run_full_mammogram_evaluation.py`.
- Tests: `tests/test_final_metrics.py`, `tests/test_full_mammogram_evaluation.py`.
- Interpretation: the full-mammogram result is a registered negative scope boundary and does not replace patch-level CPM.

## NTIS and TSUS/representation recovery

- NTIS: `dmgr_medical/ntis.py`, `dmgr_medical/evaluation/ntis_gate.py`, `scripts/run_ntis_diagnostic.py`, `scripts/score_ntis_samples.py`, `scripts/evaluate_ntis_gate.py`.
- TSUS/representation recovery: `dmgr_medical/representation_sign_recovery.py`, `scripts/run_representation_sign_recovery.py`.
- Tests: `tests/test_ntis.py`, `tests/test_ntis_gate.py`, `tests/test_representation_sign_recovery.py`.
- Lifecycle: stopped negative/invalid directions; conclusions remain useful, but neither is an active model branch.
- Research provenance: `/root/code/archive/research_runs/idea_run_ascr_next_20260714` and `/root/code/archive/research_runs/idea_run_ntis_v11_20260715`.

## SOTA adaptation

- Protocols: `confs/sota_comparison_v1.yml`, `confs/sota_gcdm_cbis_override_v1.yml`.
- Data adapters: `scripts/prepare_sota_cbis_data.py`, `scripts/prepare_sota_locked_pairs.py`.
- Output adapter: `scripts/package_sota_locked_outputs.py`.
- Third-party modifications: reproducible patches and overlays under `vendor_patches/`; upstream checkouts remain under ignored `external/` directories.
- Current policy: LeFusion uses the pre-validation training-loss-selected 15k checkpoint and fixed RePaint 2/2 sampling. GCDM remains pending formal training and validation-only selection.

## Suggested commit order

1. Repaired ASCR core, tests and final lock.
2. Final metrics and full-mammogram scope audit.
3. NTIS and TSUS negative-mechanism evidence.
4. SOTA adapters, vendor patches and locked protocol.
5. Documentation, literature archive and registry updates.
