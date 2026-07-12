# Counterfactual Utility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score ASCR intervention pairs with frozen real-only detectors and write a stratified selected manifest.

**Architecture:** A pure core module owns pair validation, candidate partitioning, utility aggregation, and deterministic stratified selection. A CLI loads fold-bound checkpoints, obtains fixed-grid logits from FROC, and serializes scores without touching training.

**Tech Stack:** Python, NumPy, pandas, PyTorch, pytest.

## Global Constraints

- Do not modify `dmgr_medical/ascr.py` or `scripts/train_downstream_patch_classifier.py`.
- Use only pre-NMS fixed candidate grids from `dmgr_medical.evaluation.froc._score_candidate_grid`.
- Require explicit `FOLD=PATH` checkpoint bindings.

---

### Task 1: Counterfactual Core

**Files:**
- Create: `dmgr_medical/counterfactual_froc.py`
- Test: `tests/test_counterfactual_froc.py`

**Interfaces:**
- Produces `load_intervention_pairs`, `candidate_partition`, `counterfactual_utility`, and `select_by_stratum`.

- [ ] Write failing tests for positive lesion margin, background drift penalty, deterministic stratum selection, and patient-fold isolation.
- [ ] Run `pytest -q tests/test_counterfactual_froc.py` and confirm missing-interface failures.
- [ ] Implement only the validated pure functions.
- [ ] Re-run the test file and confirm it passes.

### Task 2: Utility Scoring CLI

**Files:**
- Create: `scripts/score_counterfactual_utility.py`
- Test: `tests/test_counterfactual_utility_script.py`

**Interfaces:**
- Produces `cf_froc_utility.csv` and `ascr_v3d_cf_selected_manifest.csv` under `--output-dir`.

- [ ] Write a failing integration test with synthetic images and a tiny checkpoint.
- [ ] Run the test and confirm the missing CLI module failure.
- [ ] Implement explicit fold-checkpoint parsing, fixed-grid paired scoring, and CSV serialization.
- [ ] Run the test and confirm output fields and selected strata.

### Task 3: Verification

**Files:**
- Test: `tests/test_counterfactual_froc.py`
- Test: `tests/test_counterfactual_utility_script.py`

- [ ] Run related FROC and ASCR tests.
- [ ] Run `pytest -q` and inspect all failures before reporting completion.
