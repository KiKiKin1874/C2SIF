# CAGate-V4C Symmetric Direction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add balanced two-sided expert-direction supervision to the existing V4B dynamic gate without changing its data or evaluation protocol.

**Architecture:** Keep V4B as the authoritative pipeline and replace only its gate training function through a small Python wrapper. Put the pure directional loss in a separately testable module, then provide automated smoke/formal execution and result summarization.

**Tech Stack:** Python, PyTorch, NumPy, pytest, existing MITRec V4B scripts.

## Global Constraints

- Alpha is the A3 expert weight.
- Default A0 margin is 0.40 and A3 margin is 0.60.
- Default direction weight is 0.10.
- Default A0/A3 side weights are 0.50/0.50.
- V4B files and results must not be overwritten.
- Test data must not be used for training or hyperparameter selection.

---

### Task 1: Pure symmetric direction loss

**Files:**
- Create: `v4c_losses.py`
- Test: `tests/test_v4c_losses.py`

**Interfaces:**
- Produces: `balanced_direction_loss(alpha, targets, margin_a0, margin_a3, weight_a0, weight_a3)`.

- [x] Write tests for expected margin penalty, gradient directions, missing groups, neutral samples, and invalid margins.
- [x] Run tests and verify they fail because the module is absent.
- [x] Implement the minimal differentiable loss helper.
- [x] Run `python -m pytest -q tests/test_v4c_losses.py` and verify all tests pass.

### Task 2: V4B-compatible V4C training wrapper

**Files:**
- Create: `formal_dynamic_gate_fusion_v4c_symmetric.py`

**Interfaces:**
- Consumes: the existing V4B module's `ResidualDynamicGate`, `fused_score_from_features`, `set_seed`, and `main`.
- Produces: a drop-in `train_residual_gate_v4c` with the original function signature.

- [x] Parse V4C-only CLI options while preserving all V4B CLI options.
- [x] Load the V4B base module with explicit and fallback module names.
- [x] Preserve rank, anchor, and preference losses.
- [x] Add balanced positive-item direction loss and per-epoch diagnostics.
- [x] Save direction configuration and best-dev diagnostics in `gate_meta`.
- [x] Compile the script with `python -m py_compile`.

### Task 3: Reproducible smoke and formal runner

**Files:**
- Create: `run_v4c_all.py`

**Interfaces:**
- Consumes: V4B closed-loop logs or explicit path templates.
- Produces: V4C train results/logs and closed-loop results/logs.

- [x] Recover exact A0/A3 paths from V4B logs.
- [x] Add one-run smoke mode and nine-run formal mode.
- [x] Stream console output while retaining logs.
- [x] Use V4C-specific output directories.
- [x] Compile the runner.

### Task 4: Closed-loop aggregate report

**Files:**
- Create: `summarize_v4c_closed_loop.py`

**Interfaces:**
- Consumes: `closed_loop_analysis.json` files.
- Produces: `v4c_closed_loop_summary.csv` and `v4c_closed_loop_summary.md`.

- [x] Aggregate direction correctness, alpha means, and Hit@20 deltas.
- [x] Compare paired V4C and V4B runs when V4B results exist.
- [x] Generate an acceptance decision from explicit thresholds.
- [x] Compile the summarizer.

### Task 5: Delivery and verification

**Files:**
- Create: `README_上传运行说明.md`
- Create: `MITRec_V4C_symmetric.zip`

- [x] Document upload, smoke, formal, summary, and fallback commands.
- [x] Run fresh unit tests, compile checks, synthetic wrapper smoke test, and synthetic summary test.
- [x] Build the zip and inspect its contents.
