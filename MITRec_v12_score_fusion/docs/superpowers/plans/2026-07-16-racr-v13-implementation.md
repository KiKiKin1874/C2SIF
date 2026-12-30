# RACR-V1.3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement joint hierarchical routing that separates user intervention prediction from conditional candidate ranking while reusing RACR-V1.2 user-list data.

**Architecture:** A shared candidate encoder produces masked mean/max list context. A gate head predicts whether to intervene; a rank head orders candidates only for true intervention users. Training uses rank warm-up followed by joint optimization, task-score checkpointing, route-dev quantile threshold selection, one-time test evaluation, diagnosis, and closed-loop analysis.

**Tech Stack:** Python, NumPy, PyTorch, pytest, existing `racr_v12_core.py`, existing MITRec data loader and A0/A3 embeddings.

## Global Constraints

- Reuse `formal_racr_v12_data`; do not regenerate labels.
- Fixed `candidate_k=100`, `protected_topk=20`, `promote_k=10`, `budget=1`.
- Do not modify V1.2 or earlier code/results.
- Test labels are excluded from training and threshold selection.
- Output only under `formal_racr_v13_*`.

---

### Task 1: Core model and losses

**Files:**
- Create: `racr_v13_core.py`
- Create: `tests/test_racr_v13.py`

- [ ] Write failing tests for mask-safe model outputs, gate class weight, soft utility targets, rank loss exclusion for NO_OP users, hard-negative loss, and quantile threshold ordering.
- [ ] Run tests to verify RED.
- [ ] Implement `HierarchicalRACRRouter`, gate/rank losses, metrics, threshold helpers, and action prediction.
- [ ] Run focused tests to verify GREEN.

### Task 2: Two-stage training and main evaluation

**Files:**
- Create: `formal_racr_v13.py`
- Modify: `tests/test_racr_v13.py`

- [ ] Write failing tests for gate freezing, joint updates, task-score checkpoint ordering, tiny training, and threshold selection.
- [ ] Run tests to verify RED.
- [ ] Implement rank warm-up, joint training, route-dev diagnostics, checkpoint selection, threshold-rate sweep, and one-time test evaluation.
- [ ] Run focused and full tests.

### Task 3: Diagnosis and closed-loop analysis

**Files:**
- Create: `diagnose_racr_v13.py`
- Create: `racr_v13_closed_loop_analysis.py`
- Modify: `tests/test_racr_v13.py`

- [ ] Write failing grouped-analysis test.
- [ ] Implement route-dev gate/rank diagnosis and test group analysis.
- [ ] Run tests.

### Task 4: Runner, documentation, and package

**Files:**
- Create: `run_racr_v13_sports42.sh`
- Create: `RACR_V13_README.md`
- Create: `VERIFICATION_V13.txt`

- [ ] Add exact AutoDL commands and resume-safe runner.
- [ ] Run pytest, py_compile, `--help`, and `bash -n` checks.
- [ ] Package only V1.3 source, tests, docs, and verification evidence into `RACR_V13_delivery.zip`.
