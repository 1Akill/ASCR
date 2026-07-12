# Counterfactual Ring Utility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the degenerate whole-background median penalty with a lesion-adjacent ring penalty that can distinguish ASCR samples.

**Architecture:** Fixed-grid boxes are partitioned with both lesion and support masks into lesion, ring, and far-background regions. Utility uses a high quantile of lesion logit change minus `eta` times a high quantile of absolute ring logit change; far-background drift is reported only as a diagnostic.

**Tech Stack:** Python, NumPy, pandas, PyTorch, pytest.

## Global Constraints

- Preserve the existing fixed-grid pre-NMS scoring path.
- Keep existing output fields readable while adding explicit ring diagnostics.
- Require `support_mask_path` for real counterfactual scoring.
- Do not change downstream training or FROC evaluation behavior.

---

### Task 1: Candidate Region Partitioning

**Files:**
- Modify: `dmgr_medical/counterfactual_froc.py`
- Test: `tests/test_counterfactual_froc.py`

**Interfaces:**
- Produces: `candidate_regions(boxes, lesion_mask, support_mask) -> tuple[np.ndarray, np.ndarray, np.ndarray]`.

- [ ] Add tests showing lesion, support-only ring, and far-background boxes are disjoint and non-empty.
- [ ] Run the focused test and confirm it fails because `candidate_regions` is absent.
- [ ] Implement region partitioning and validation.
- [ ] Run the focused test and confirm it passes.

### Task 2: Quantile Ring Utility

**Files:**
- Modify: `dmgr_medical/counterfactual_froc.py`
- Test: `tests/test_counterfactual_froc.py`

**Interfaces:**
- Extends: `counterfactual_utility` with `ring_flags`, `far_background_flags`, `lesion_quantile`, and `background_quantile`.
- Produces: `lesion_margin`, `ring_drift`, `background_drift`, `far_background_drift`, and `utility`.

- [ ] Add a failing test proving a large ring logit change reduces utility while far-background change is diagnostic only.
- [ ] Implement quantile aggregation with range and mask validation.
- [ ] Run the focused tests and confirm they pass.

### Task 3: CLI Integration

**Files:**
- Modify: `scripts/score_counterfactual_utility.py`
- Test: `tests/test_counterfactual_utility_script.py`

**Interfaces:**
- Consumes: manifest `support_mask_path`.
- Adds: `--lesion-quantile` and `--background-quantile`.
- Produces: CSV columns for ring and far-background drift.

- [ ] Extend the integration fixture with a support mask and assert new output columns.
- [ ] Run the CLI test and confirm it fails before implementation.
- [ ] Load the support mask, partition regions, and pass quantile settings to utility scoring.
- [ ] Run all counterfactual, FROC, and ASCR tests.

