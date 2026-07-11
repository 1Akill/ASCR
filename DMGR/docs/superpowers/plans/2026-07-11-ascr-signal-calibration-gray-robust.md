# ASCR Signal Calibration and Gray Robustness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a CBIS-train-calibrated ASCR manifest, add deterministic gamma augmentation, train three conditions over five seeds, and report both intervention stages.

**Architecture:** Keep signal measurement and image calibration in a focused module and CLI. Extend the existing patch dataset with optional gamma augmentation while preserving gamma=1 legacy behavior. Add one resumable runner and one paired analyzer for the three predeclared conditions.

**Tech Stack:** Python 3.12, NumPy, OpenCV, Pillow, pandas, PyTorch, pytest, existing downstream trainer and FROC evaluator.

## Global Constraints

- Reference signal statistics use only CBIS `local/train` rows.
- Do not use CBIS validation or INbreast for calibration or tuning.
- Preserve pixels outside the existing alpha mask exactly.
- Train 66 synthetic positives for 800 steps over model seeds 9201–9205.
- Fix sampler, augmentation, and negative-crop seeds to 9101.

---

### Task 1: Signal scoring and quantile calibration

**Files:**
- Create: `dmgr_medical/signal_calibration.py`
- Create: `scripts/calibrate_ascr_signal.py`
- Create: `tests/test_signal_calibration.py`

- [ ] Write failing tests for top-k positive high-frequency score and empirical quantile targets.
- [ ] Implement `positive_high_frequency_score`, `empirical_targets`, and input validation.
- [ ] Write a failing image test that calibration moves score toward target and preserves alpha-exterior pixels exactly.
- [ ] Implement low-pass residual scaling with gain clipped to `[0.10,2.00]` and alpha blending.
- [ ] Write a failing CLI fixture test requiring calibrated images, manifest audit columns, and score summaries.
- [ ] Implement the calibration CLI over CBIS local train and ASCR manifests.
- [ ] Run `pytest -q tests/test_signal_calibration.py` and commit.

### Task 2: Deterministic gamma augmentation

**Files:**
- Modify: `scripts/train_downstream_patch_classifier.py`
- Modify: `tests/test_downstream_component_seeds.py`

- [ ] Write failing tests that gamma=1 preserves legacy output and fixed seed makes nontrivial gamma deterministic.
- [ ] Add `random_gamma_min/max` to `PatchClassificationDataset`, applying log-uniform gamma in `[0,1]` intensity space.
- [ ] Add CLI arguments `--random-gamma-min` and `--random-gamma-max`, both defaulting to 1.0.
- [ ] Validate positive ordered bounds and disable gamma on validation.
- [ ] Run downstream focused tests and commit.

### Task 3: Three-condition runner and analyzer

**Files:**
- Create: `scripts/run_signal_gray_experiment.py`
- Create: `scripts/analyze_signal_gray_experiment.py`
- Create: `tests/test_signal_gray_experiment.py`

- [ ] Write failing tests for 3 conditions × 5 seeds and exact manifest/augmentation routing.
- [ ] Implement resumable training commands and `experiment_matrix.csv`.
- [ ] Write failing paired-analysis tests for baseline→calibrated and calibrated→gray-robust comparisons.
- [ ] Implement FROC aggregation, paired deltas, pass criteria, and report outputs.
- [ ] Run focused tests and commit.

### Task 4: Execute and verify

- [ ] Build the calibrated ASCR manifest and audit signal distributions.
- [ ] Run a two-step 15-condition smoke.
- [ ] Train all 15 formal 800-step models.
- [ ] Run combined CBIS/INbreast FROC and paired analysis.
- [ ] Update `EXPERIMENT_LOG.md`, run full pytest, `git diff --check`, and verify 15 checkpoints.
