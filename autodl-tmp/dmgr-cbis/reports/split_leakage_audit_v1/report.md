# Split and Selection Leakage Audit v1

## Verdict

- Canonical manifest: `/root/autodl-tmp/dmgr-cbis/manifests/calcification_manifest.csv`.
- Patient overlap rows: 0.
- Source split violations: 0.
- Configs that look like validation-set selection runs: 0.
- Configs that reference test split or test manifests: 0.

## Split Summary

| Split | Rows | Patients | Complete rows |
| --- | ---: | ---: | ---: |
| test | 326 | 151 | 326 |
| train | 1224 | 481 | 1223 |
| val | 322 | 121 | 322 |

## Required Frozen Test Protocol

1. Treat all existing val results as model and hyperparameter selection only.
2. Build the test positive lesion patch manifest once from the canonical manifest.
3. Run held-out FROC only for frozen rows: real-only, A0_256_final, simple_insert_256_final, mixed_256_final.
4. Keep NMS IoU at 0.2 and component_filter at light for the frozen final table.
5. Do not change synthetic budgets, mixed ratio, detector seeds, NMS, component filter, or thresholds after seeing test results.

Suggested CPU/GPU handoff commands:

```bash
python scripts/build_real_lesion_level_patches.py \
  --manifest /root/autodl-tmp/dmgr-cbis/manifests/calcification_manifest.csv \
  --output-dir dmgr-data/lesion-level/real-256-test-v1 \
  --split test \
  --patch-size 256 \
  --mask-threshold 127 \
  --tissue-threshold 5 \
  --overwrite
```

Then rerun `scripts/evaluate_froc.py` with `--normal-split test` and
`--positive-manifest real_lesion_test=dmgr-data/lesion-level/real-256-test-v1/manifest.csv`.

## Artifacts

- `split_summary.csv`: canonical split row and patient counts.
- `patient_overlap.csv`: patients assigned to more than one split.
- `source_split_violations.csv`: rows where CBIS source train/test contradicts final split.
- `positive_manifest_audit.csv`: positive patch manifests checked against canonical patient split.
- `config_usage_audit.csv`: scanned config.json validation/test usage.
