# Mixed Hard-Negative Ratio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train ASCR with exact 0%, 25%, and 50% hard-negative shares inside fixed negative batch slots and evaluate five paired model seeds.

**Architecture:** Extend mining output with one hard crop per source image. Replace the trainer's weighted sampler only when ratio mode is active with a deterministic batch sampler that draws fixed positive, ordinary-negative, and hard-negative counts; preserve the existing trainer for all other workflows. Add a resumable 15-run CLI and a ratio-specific paired report.

**Tech Stack:** Python 3.12, PyTorch BatchSampler/DataLoader, pandas, NumPy, pytest, existing FROC evaluator.

## Global Constraints

- Reuse Real-only ensemble scores; do not rescore against INbreast.
- Use top-one hard negative per CBIS training-normal source patch.
- Compare hard fractions 0, 0.25, and 0.50 only.
- For batch size 64, draw 32 positives and 32 negatives; allocate negative slots as 32:0, 24:8, and 16:16 ordinary:hard.
- Use replacement within each pool and sampler seed 9101.
- Use model seeds 9201–9205, augmentation seed 9101, 66 ASCR positives, and 800 steps.
- Calibrate thresholds only on CBIS validation normals.

---

### Task 1: Emit top-one hard-negative manifest

**Files:**
- Modify: `dmgr_medical/evaluation/hard_negatives.py`
- Modify: `scripts/build_hard_negative_manifests.py`
- Modify: `tests/test_hard_negatives.py`

- [ ] Write a failing test that top-one selection returns exactly one highest-score row per source and resolves ties by candidate index.
- [ ] Implement `select_top_hard_negative(scored: pd.DataFrame) -> pd.DataFrame` by reusing validated hard-negative ordering.
- [ ] Extend the mining CLI test to require `hard_negative_top1_manifest.csv` with one row per source.
- [ ] Write the top-one output and record its count in `config.json`.
- [ ] Run `pytest -q tests/test_hard_negatives.py`; expect all tests to pass.
- [ ] Commit with `git commit -m "Add top-one hard-negative manifest"`.

---

### Task 2: Deterministic fixed-ratio batch sampler

**Files:**
- Modify: `scripts/train_downstream_patch_classifier.py`
- Create: `tests/test_fixed_ratio_batch_sampler.py`

**Interfaces:**
- Produces `FixedRatioBatchSampler(positive_indices, ordinary_negative_indices, hard_negative_indices, *, batch_size, hard_fraction, steps, seed)`.
- Each iterator yield is a list of exactly `batch_size` record indices.

- [ ] Write failing tests for exact 32/32 class allocation and 32:0, 24:8, 16:16 negative allocations.
- [ ] Add failing deterministic tests: identical seed produces identical batches; a different seed changes within-pool draws.
- [ ] Add failing validation tests for empty required pools, unsupported fractions, odd batch size, and nonintegral allocation.
- [ ] Implement replacement sampling with three independent `torch.Generator` instances derived from sampler seed and shuffle each composed batch deterministically.
- [ ] Run `pytest -q tests/test_fixed_ratio_batch_sampler.py`; expect all tests to pass.
- [ ] Commit with `git commit -m "Add fixed-ratio hard-negative sampler"`.

---

### Task 3: Route ratio mode through downstream training

**Files:**
- Modify: `scripts/train_downstream_patch_classifier.py`
- Modify: `tests/test_downstream_component_seeds.py`

**Interfaces:**
- Adds `--hard-negative-manifest PATH` and `--hard-negative-fraction FLOAT`.
- Keeps `--negative-crop-manifest` behavior unchanged outside ratio mode.

- [ ] Write failing argument/record tests for hard fraction without manifest, sample-ID overlap, and hard source labeling.
- [ ] Load ordinary negatives from fixed `negative_crop_seed`; load hard negatives through existing strict manifest validation with source `real_global_train_hard_negative`.
- [ ] Build separate positive, ordinary, and hard index lists after concatenating records.
- [ ] Use `FixedRatioBatchSampler` through DataLoader `batch_sampler=` only when `--hard-negative-fraction` is explicitly provided; retain WeightedRandomSampler otherwise.
- [ ] Save resolved batch allocations and hard manifest SHA256 in config/checkpoints.
- [ ] Run `pytest -q tests/test_downstream_component_seeds.py tests/test_fixed_ratio_batch_sampler.py tests/test_patch_dataset.py`.
- [ ] Commit with `git commit -m "Support mixed hard-negative training"`.

---

### Task 4: Resumable ratio experiment runner

**Files:**
- Create: `scripts/run_mixed_hard_negative_experiment.py`
- Create: `tests/test_mixed_hard_negative_experiment.py`

- [ ] Write a failing matrix test for hard_0/hard_25/hard_50 across seeds 9201–9205, totaling 15 unique run names.
- [ ] Implement immutable matrix records with fraction values 0, 0.25, and 0.50.
- [ ] Write failing command tests requiring top-one manifest for all ratio-mode commands and fixed sampler/augmentation/crop seeds 9101.
- [ ] Implement `--dry-run`, checkpoint resume, and `experiment_matrix.csv` output.
- [ ] Run `pytest -q tests/test_mixed_hard_negative_experiment.py`.
- [ ] Commit with `git commit -m "Add mixed hard-negative experiment runner"`.

---

### Task 5: Paired ratio analysis

**Files:**
- Create: `scripts/analyze_mixed_hard_negative_experiment.py`
- Modify: `tests/test_mixed_hard_negative_experiment.py`

- [ ] Write failing tests that pair hard_25 and hard_50 with hard_0 within the same model seed.
- [ ] Aggregate INbreast CPM, CBIS CPM, and INbreast normal FP/image over the five fixed FP targets.
- [ ] Compute per-seed deltas, means, SDs, win counts, and the predeclared variance threshold 0.1254.
- [ ] Implement all five pass criteria and prefer hard_25 when both conditions pass.
- [ ] Write `per_seed_metrics.csv`, `paired_deltas.csv`, `summary_mean_std.csv`, and `report.md`.
- [ ] Run `pytest -q tests/test_mixed_hard_negative_experiment.py`.
- [ ] Commit with `git commit -m "Add mixed hard-negative ratio analysis"`.

---

### Task 6: Smoke and command handoff

- [ ] Regenerate the mining outputs and confirm 3,908 top-one hard rows.
- [ ] Run all three ratio conditions for two steps and confirm 15 smoke checkpoints.
- [ ] Preview the formal runner and confirm exactly 15 commands.
- [ ] Run `pytest -q` and `git diff --check`.
- [ ] Deliver commands for top-one generation, formal training, combined FROC, and paired analysis.
