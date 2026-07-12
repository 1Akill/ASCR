# Counterfactual FROC Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make ASCR composites auditable intervention pairs and expose their pre-filter detector candidate grid.

**Architecture:** ASCR generation records immutable pairing provenance in each manifest row. FROC separates fixed-grid inference from post-processing so later counterfactual scoring can compare logits at identical boxes without altering existing FROC metrics.

**Tech Stack:** Python, NumPy, PyTorch, pytest.

## Global Constraints

- Do not modify `dmgr_medical/ascr.py` or the baseline training script.
- Preserve the existing `_predict_candidates()` post-filter/NMS behavior.
- Do not implement utility selection or pair training loss in this change.

---

### Task 1: Persist ASCR Pair Provenance

**Files:**
- Modify: `dmgr_medical/ascr_pipeline.py`
- Test: `tests/test_ascr_pipeline_pairing.py`

**Interfaces:**
- Produces manifest fields `background_sha256`, `pair_id`, and `ascr_config_hash`.

- [ ] Write a failing test that exercises the manifest-row provenance helpers with a stable background path and generation configuration.
- [ ] Run `pytest tests/test_ascr_pipeline_pairing.py -v` and confirm the missing helper failure.
- [ ] Implement deterministic SHA-256 provenance helpers and add the three fields to generated rows.
- [ ] Run `pytest tests/test_ascr_pipeline_pairing.py -v` and confirm it passes.

### Task 2: Expose the Fixed Candidate Grid

**Files:**
- Modify: `dmgr_medical/evaluation/froc.py`
- Test: `tests/test_counterfactual_froc.py`

**Interfaces:**
- Produces `_score_candidate_grid(model, image, crop_size, stride, batch_size, device) -> tuple[np.ndarray, np.ndarray]`.
- Preserves `_predict_candidates(...) -> tuple[np.ndarray, np.ndarray]`.

- [ ] Write a failing test proving two same-sized paired images produce identical boxes before NMS and retain per-grid logits.
- [ ] Run `pytest tests/test_counterfactual_froc.py -v` and confirm import failure.
- [ ] Extract only the windowing/model scoring code into `_score_candidate_grid`; make `_predict_candidates` consume it before its existing filter and NMS steps.
- [ ] Run `pytest tests/test_counterfactual_froc.py -v` and confirm it passes.

### Task 3: Regression Verification

**Files:**
- Test: `tests/test_ascr_pipeline_pairing.py`
- Test: `tests/test_counterfactual_froc.py`

- [ ] Run the two new test files and the existing ASCR/evaluation test modules.
- [ ] Run `pytest -q` and inspect all failures before reporting completion.
