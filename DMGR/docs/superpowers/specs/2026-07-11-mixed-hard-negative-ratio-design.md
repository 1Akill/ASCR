# Mixed Hard-Negative Ratio Experiment Design

## Objective

Test whether a limited dose of CBIS hard negatives can improve mean zero-shot INbreast CPM without the external sensitivity loss caused by replacing the full negative pool with four hard negatives per source image.

## Evidence Motivating the Experiment

The full fixed multi-crop condition reduced mean INbreast CPM from 0.4542 to 0.2560 while reducing external FP/image. Top-four hard-negative training partially recovered CPM to 0.3975 and improved CBIS CPM to 0.6012, but remained below the single-crop baseline and increased seed variance. This indicates useful hard-negative signal combined with excessive CBIS-specific negative pressure.

## Negative Pools

### Ordinary pool

Reuse the exact single-crop records produced by `negative_crop_seed=9101`: one deterministic 80-by-80 crop for every CBIS training-normal global patch.

### Hard pool

Reuse the existing Real-only ensemble candidate scores. Select only the highest-scoring candidate for each CBIS training-normal global patch. Ties are resolved by ascending candidate index. The hard pool therefore contains exactly 3,908 records and contributes at most one crop per source patch.

Both pools contain CBIS training patients only. CBIS validation and INbreast remain excluded.

## Sampling Conditions

Compare three ASCR conditions:

| Condition | Ordinary share within negative draws | Hard share within negative draws |
|---|---:|---:|
| `hard_0` | 1.00 | 0.00 |
| `hard_25` | 0.75 | 0.25 |
| `hard_50` | 0.50 | 0.50 |

The ratios apply to negative draws, not manifest row counts. The trainer must construct a batch sampler that first preserves the existing positive-versus-negative balance and then allocates negative draws between ordinary and hard pools according to the requested ratio.

For batch size 64, use 32 positive and 32 negative draws. Use a deterministic repeating allocation for negative draws so `hard_25` draws 24 ordinary and 8 hard negatives per batch, while `hard_50` draws 16 ordinary and 16 hard negatives. Sampling within each pool uses replacement and the fixed sampler seed 9101.

Online augmentation remains deterministic under augmentation seed 9101. Only model initialization changes across seeds.

## Trainer Interface

Add:

- `--hard-negative-manifest PATH`;
- `--hard-negative-fraction {0,0.25,0.5}`.

Fraction zero preserves the current single-crop protocol and does not require a hard-negative manifest. Positive records, ordinary negative records, and hard-negative records remain separately identifiable in `train_records.csv`.

The trainer rejects:

- a positive fraction without a hard-negative manifest;
- fractions outside `[0, 0.5]` for this experiment;
- overlap in sample IDs between ordinary and hard pools;
- hard rows outside the CBIS training split;
- batch sizes that cannot express the requested per-batch allocation exactly.

## Controlled Training

Use model seeds 9201, 9202, 9203, 9204, and 9205. Train all three conditions for 800 steps with:

- batch size 64;
- 66 ASCR synthetic positives;
- sampler seed 9101;
- augmentation seed 9101;
- ordinary negative crop seed 9101;
- unchanged optimizer and augmentation magnitudes.

This produces 15 paired ASCR fits.

## Evaluation and Success Criteria

Calibrate FROC thresholds only on CBIS validation normals. Evaluate CBIS lesion CPM, INbreast lesion CPM, and achieved INbreast normal FP/image at FP targets 0.25, 0.5, 1, 2, and 4.

A mixed condition passes only if, relative to `hard_0`:

1. mean INbreast CPM is higher;
2. at least three of five paired model seeds improve;
3. mean INbreast FP/image does not increase;
4. mean CBIS CPM decreases by no more than 0.02;
5. INbreast CPM standard deviation does not exceed 0.1254.

`hard_25` is the preferred condition if both ratios pass, because it introduces less CBIS-specific hard-negative pressure.

## Outputs

Produce:

- top-one hard-negative manifest;
- resolved per-condition sampling allocation;
- 15 model checkpoints;
- per-seed CBIS/INbreast metrics;
- paired deltas against `hard_0`;
- mean, standard deviation, win count, and pass/fail report.

Existing full multi-crop and top-four results remain unchanged.

## Verification

Tests must verify top-one selection, exact 24:8 and 16:16 negative allocations, deterministic pool sampling, pool separation in training records, invalid fraction rejection, legacy hard-zero behavior, 15-run matrix completeness, and paired analysis.

Before formal training, run a two-step smoke for all conditions. Final verification requires 15 checkpoints, complete FROC rows, `git diff --check`, and the full pytest suite.

## Interpretation Boundary

This experiment tests the dose of previously mined CBIS hard negatives. It does not tune the hard-negative fraction against INbreast during execution: both 0.25 and 0.50 ratios and all success criteria are predeclared here.
