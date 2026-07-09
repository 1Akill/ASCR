# Split and Selection Leakage Audit v1

## Verdict

- Canonical manifest: `/root/autodl-tmp/dmgr-data/patches-v1/patch_manifest_clinical.csv`.
- Patient overlap rows: 0.
- Source split violations: 0.
- Configs that look like validation-set selection runs: 0.
- Configs that reference test split or test manifests: 0.
- No existing declared test positive manifest was found in this audit.

## Split Summary

| Split | Rows | Patients | Complete rows |
| --- | ---: | ---: | ---: |
| train | 6318 | 481 | 6318 |
| val | 1635 | 121 | 1635 |

## Required Frozen Test Protocol

1. Treat all existing val results as model and hyperparameter selection only.
2. Build the test positive lesion patch manifest once from the canonical manifest.
3. Run held-out FROC only for frozen rows: real-only, copy-paste, simple-insert, ASCR.
4. Keep NMS IoU and component_filter fixed for the frozen final table.
5. Do not change synthetic budgets, detector seeds, NMS, component filter, or thresholds after seeing test results.

Suggested CPU/GPU handoff commands:

```bash
python scripts/build_real_lesion_level_patches.py \
  --manifest /root/autodl-tmp/dmgr-data/patches-v1/patch_manifest_clinical.csv \
  --output-dir /root/autodl-tmp/dmgr-data/lesion-level/real-256-test-v1 \
  --split test \
  --patch-size 256 \
  --mask-threshold 127 \
  --tissue-threshold 5 \
  --overwrite
```

Then rerun `scripts/evaluate_froc.py` with `--normal-split test` and
`--positive-manifest real_lesion_test=/root/autodl-tmp/dmgr-data/lesion-level/real-256-test-v1/manifest.csv`.

## Artifacts

- `split_summary.csv`: canonical split row and patient counts.
- `patient_overlap.csv`: patients assigned to more than one split.
- `source_split_violations.csv`: rows where CBIS source train/test contradicts final split.
- `positive_manifest_audit.csv`: positive patch manifests checked against canonical patient split.
- `config_usage_audit.csv`: scanned config.json validation/test usage.
