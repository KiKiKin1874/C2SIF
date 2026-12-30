# RACR-V1.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a leakage-free counterfactual utility router that selectively promotes A3 supplementary candidates into the protected A0 ranking.

**Architecture:** A standalone core module defines ranking, features, promotion, routing, and metrics. A label generator creates route-train/dev counterfactual datasets. A formal training script learns a benefit-harm router and selects the routing configuration on route-dev. A separate analysis script reports Tail/Mid/Head and A0-only/A3-only behavior.

**Tech Stack:** Python, NumPy, PyTorch, pytest, existing MITRec data loader and exported embeddings.

## Global Constraints

- Do not modify existing A0/A3 files or previous CAGate/RACR results.
- Candidate set is Top100(A3) minus Top20(A0).
- Test is evaluated exactly once after route-dev selection.
- Popularity and activity statistics use training interactions only.
- Default pilot is Sports seed42.

---

### Task 1: Core ranking and counterfactual utilities

**Files:**
- Create: `racr_v11_core.py`
- Test: `tests/test_racr_v11.py`

- [x] Write failing tests for candidate construction, boundary promotion, metric changes, feature construction, standardization, routing budget, and deterministic splitting.
- [x] Run tests and verify they fail because the module is absent.
- [x] Implement the minimal core behavior.
- [x] Run the tests and verify they pass.

### Task 2: Counterfactual dataset generation

**Files:**
- Create: `generate_counterfactual_labels.py`
- Test: `tests/test_racr_v11.py`

- [x] Add a synthetic test proving useful candidates are retained and neutral sampling is bounded.
- [x] Implement route-train/dev label generation without accessing test targets.
- [x] Save NPZ datasets and JSON protocol metadata.
- [x] Verify the test suite.

### Task 3: Benefit-harm router training and route-dev selection

**Files:**
- Create: `formal_racr_v11.py`
- Test: `tests/test_racr_v11.py`

- [x] Add failing tests for class weighting and two-head loss backpropagation.
- [x] Implement standardized two-head training with early stopping.
- [x] Implement route-dev grid selection and final one-time test evaluation.
- [x] Save model checkpoint and complete JSON results.
- [x] Verify a synthetic router training smoke test.

### Task 4: Closed-loop analysis

**Files:**
- Create: `racr_v11_closed_loop_analysis.py`
- Test: `tests/test_racr_v11.py`

- [x] Add failing tests for hit-type classification and group aggregation.
- [x] Implement candidate probability, promotion, and Hit@20 analysis by popularity and expert hit type.
- [x] Verify the test suite.

### Task 5: AutoDL execution package

**Files:**
- Create: `run_racr_v11_sports42.sh`
- Create: `RACR_V11_README.md`

- [x] Add compilation, tests, label generation, training, and closed-loop analysis to one script.
- [x] Validate shell syntax.
- [x] Run the full local unit and smoke-test suite.
