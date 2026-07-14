# Experiment artifact archive — 2026-07-14

This archive is a reversible organization pass. No experiment result or checkpoint was deleted.

The active result paths in `CURRENT_STATUS.md` and the primary artifacts in `registry.csv` were not moved. The archive contains only explicitly named smoke outputs, quick tests, single-seed diagnostics, and validation-era reports superseded by later registered or frozen results.

## Archive root

`/root/autodl-tmp/dmgr-data/archive/2026-07-14/`

## Archived FROC report directories

All paths below moved from `/root/autodl-tmp/dmgr-data/reports/froc/<name>` to `/root/autodl-tmp/dmgr-data/archive/2026-07-14/reports/froc/<name>`.

- `ascr_baseline_mild_gray_v1`
- `ascr_signal_gray_v1`
- `ascr_v3d_vs_real_simple_limit64_val_expanded_fp`
- `ascr_v3d_vs_simple_limit64_val`
- `ascr_v3d_vs_simple_realonly_limit64_val_expanded_fp`
- `ascr_v7a_2x2_signal_boundary_limit21_val`
- `ascr_v7a_cf_filter_limit66_val`
- `ascr_v7a_drift_stratified_limit64_val`
- `ascr_v7a_harmful_drift_stratified_limit64_val`
- `ascr_v7a_signal_matched_boundary_limit64_val`
- `ascr_v7a_vs_simple_realonly_limit64_val_expanded_fp`
- `fixed_protocol_5seed_v1`
- `frozen_quicktest_ascr_v3d_vs_real_simple_limit64`
- `frozen_quicktest_ascr_v3d_vs_real_simple_limit64_clean`
- `gray_ablation_v1`
- `gray_fair_current_v1`
- `gray_shrink_v1`
- `inbreast_external_v1_cluster3`
- `paired_ascr_v1_eps4_d005_l005_seed9201_val`

## Archived checkpoint and smoke groups

The following directories moved from `downstream/` to `archive/2026-07-14/downstream/`:

- `ascr_hard_negative_smoke`
- `ascr_mixed_hard_negative_smoke`
- `ascr_signal_gray_smoke`
- `baseline_additions_smoke`
- `seed_instability_smoke`

Thirty-nine validation-era checkpoint directories moved from `downstream/` to `archive/2026-07-14/downstream_legacy/`. They belong to the archived `v3d`, pre-frozen five-way, gray-ablation, drift, signal-matching, x0-target, and other superseded report families. Exact directory names are preserved unchanged below `downstream_legacy/`.

The following miscellaneous smoke or cache directories moved to `archive/2026-07-14/misc/`:

- `dmgr-data__paired-ascr-bnlocked-v2-smoke`
- `dmgr-data__rectified-smoke-step50k30k`
- `reports__smoke-step50k30k`
- `training__.ipynb_checkpoints`

## Retention rule

- Treat the archive as read-only.
- Do not use archived artifacts for a new headline result.
- Restore an item only when reproducing the historical experiment that created it.
- Add future artifacts to `artifact_manifest.csv` before using them as paper evidence.
