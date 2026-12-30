# RACR-V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a frozen-embedding RACR-V1 prototype that conditionally adds bounded A3 residuals to an A0 backbone without using test information for training or model selection.

**Architecture:** Reuse the existing MITRec A0/A3 embeddings and dataset loader. Implement RACR as a standalone post-training validation prototype with a lightweight router, validation-only hyperparameter selection, test-once evaluation, and a separate closed-loop behavior analyzer.

**Tech Stack:** Python 3, NumPy, PyTorch, pytest, existing `MITRec.load_data` interfaces.

## Global Constraints

- A0 is the default backbone.
- Route only on `Top100(A0) ∪ Top100(A3)`.
- A3 may only contribute a bounded non-negative residual.
- Validation users must be split 80/20 into route-train and route-dev.
- Test data must not influence training, early stopping, gamma selection, or tau selection.
- Route probability initializes near 0.10.
- Sparse route budget defaults to 0.15.
- Test is evaluated exactly once.
- Do not modify existing A0/A3/V3/V4B files or outputs.

---

### Task 1: RACR mathematical core and invariants

**Files:**
- Create: `formal_racr_v1.py`
- Test: `tests/test_racr_v1.py`

**Interfaces:**
- Produces: `positive_residual(z0, z3, tau) -> Tensor`, `apply_racr_scores(z0, residual, route, candidate_mask, gamma) -> Tensor`, `RiskAwareRouter(input_dim, hidden_dim, dropout, initial_route_prob)`.

- [ ] **Step 1: Write failing invariant tests**

```python
import torch
from formal_racr_v1 import RiskAwareRouter, apply_racr_scores, positive_residual


def test_zero_route_returns_backbone_exactly():
    z0 = torch.tensor([0.2, -0.1, 0.8])
    residual = torch.tensor([0.4, 0.2, 0.1])
    route = torch.zeros(3)
    mask = torch.ones(3)
    assert torch.equal(apply_racr_scores(z0, residual, route, mask, 1.0), z0)


def test_non_candidate_items_remain_backbone_exactly():
    z0 = torch.tensor([0.2, -0.1])
    residual = torch.tensor([0.4, 0.4])
    route = torch.ones(2)
    mask = torch.tensor([1.0, 0.0])
    out = apply_racr_scores(z0, residual, route, mask, 1.0)
    assert out[1].item() == z0[1].item()


def test_positive_residual_never_negative_and_is_clipped():
    z0 = torch.tensor([1.0, 0.0])
    z3 = torch.tensor([0.0, 2.0])
    out = positive_residual(z0, z3, tau=0.5)
    assert torch.allclose(out, torch.tensor([0.0, 0.5]))


def test_router_initial_probability_is_ten_percent():
    router = RiskAwareRouter(5, 64, 0.1, 0.10)
    out = router(torch.zeros(16, 5))
    assert torch.allclose(out, torch.full((16,), 0.10), atol=1e-5)
```

- [ ] **Step 2: Run tests and verify missing-symbol failures**

Run: `pytest -q tests/test_racr_v1.py`
Expected: collection/import failure because `formal_racr_v1.py` does not exist.

- [ ] **Step 3: Implement minimal core functions and router**

```python
def positive_residual(z0, z3, tau):
    return torch.clamp(torch.relu(z3 - z0), max=float(tau))


def apply_racr_scores(z0, residual, route, candidate_mask, gamma):
    return z0 + float(gamma) * route * residual * candidate_mask
```

Implement `RiskAwareRouter` with hidden widths 64 and 32, ReLU/dropout, sigmoid output, zero final weights, and final bias `log(p/(1-p))`.

- [ ] **Step 4: Run tests and verify pass**

Run: `pytest -q tests/test_racr_v1.py`
Expected: 4 passed.

### Task 2: Candidate-union feature construction and loss terms

**Files:**
- Modify: `formal_racr_v1.py`
- Modify: `tests/test_racr_v1.py`

**Interfaces:**
- Produces: `build_racr_features(...)`, `compute_racr_losses(...)`, feature name constant `RACR_FEATURE_NAMES`.

- [ ] **Step 1: Add failing tests for candidate masking, feature flags, protection, and sparse budget**

Tests must assert: union mask equals logical OR of Top-K flags; A0-only/A3-only/both flags are mutually consistent; protection loss is zero when RACR margin is at least A0 margin and positive otherwise; sparse loss is zero at route mean 0.15 and positive above it.

- [ ] **Step 2: Run targeted tests and verify expected assertion/import failures**

Run: `pytest -q tests/test_racr_v1.py -k 'candidate or protection or sparse'`
Expected: FAIL because functions are absent.

- [ ] **Step 3: Implement feature construction and loss computation**

Feature order must be exactly:

```python
RACR_FEATURE_NAMES = [
    "z0", "z3", "positive_residual", "abs_z3_minus_z0",
    "rank0_percentile", "rank3_percentile", "rank3_minus_rank0",
    "top0_flag", "top3_flag", "a0_only_flag", "a3_only_flag",
    "both_top_flag", "a0_confidence", "item_popularity_norm",
    "user_activity_norm", "tail_flag", "mid_flag", "head_flag",
]
```

`compute_racr_losses` must return a dictionary with `total`, `rank`, `benefit`, `protect`, and `sparse` tensors.

- [ ] **Step 4: Run full unit tests**

Run: `pytest -q tests/test_racr_v1.py`
Expected: all tests pass.

### Task 3: Validation pair construction and router training

**Files:**
- Modify: `formal_racr_v1.py`
- Modify: `tests/test_racr_v1.py`

**Interfaces:**
- Produces: `split_route_users(valid_user_ids, seed, train_fraction=0.8)`, `build_pairwise_route_dataset(...)`, `train_router(...)`.

- [ ] **Step 1: Add failing deterministic split and no-overlap tests**

```python
def test_route_split_is_deterministic_and_disjoint():
    users = list(range(20))
    train1, dev1 = split_route_users(users, seed=42)
    train2, dev2 = split_route_users(users, seed=42)
    assert train1 == train2 and dev1 == dev2
    assert set(train1).isdisjoint(dev1)
    assert sorted(train1 + dev1) == users
```

Add a tiny synthetic optimization test showing one training step does not produce NaN and returns all loss fields.

- [ ] **Step 2: Run tests and verify failures**

Run: `pytest -q tests/test_racr_v1.py -k 'split or training'`
Expected: FAIL because training interfaces are absent.

- [ ] **Step 3: Implement deterministic split, pair builder, and early-stopped training**

Pair builder must sample negatives only from the A0/A3 Top-K union, include all validation positives, and never access test dictionaries. Training uses AdamW, default batch size 4096, early stopping patience 5, and saves the best state by route-dev objective.

- [ ] **Step 4: Run unit tests**

Run: `pytest -q tests/test_racr_v1.py`
Expected: all tests pass.

### Task 4: Ranking evaluation and validation-only gamma/tau selection

**Files:**
- Modify: `formal_racr_v1.py`
- Modify: `tests/test_racr_v1.py`

**Interfaces:**
- Produces: `evaluate_racr_methods(...)`, `balanced_metric_score(metrics)`, `select_gamma_tau_on_dev(...)`.

- [ ] **Step 1: Add failing tests for geometric score and conservative tie-breaking**

Assert that the balanced score is the geometric mean of the four requested metrics. Construct equal-score candidates and assert selection prefers lower route rate, then smaller gamma, then smaller tau.

- [ ] **Step 2: Run targeted tests and verify failures**

Run: `pytest -q tests/test_racr_v1.py -k 'balanced or tie'`
Expected: FAIL because selection interfaces are absent.

- [ ] **Step 3: Implement batched evaluation and grid selection**

Evaluation must return A0, A3, Static Fusion, RACR, route mean/std, routeable fraction, and test user count. Grid selection evaluates only route-dev users for the 16 gamma/tau pairs and never calls the test evaluator.

- [ ] **Step 4: Run all tests**

Run: `pytest -q tests/test_racr_v1.py`
Expected: all tests pass.

### Task 5: Formal CLI, persistence, and test-once protocol

**Files:**
- Modify: `formal_racr_v1.py`
- Create: `run_racr_v1_sports42.sh`
- Modify: `tests/test_racr_v1.py`

**Interfaces:**
- CLI outputs: `formal_racr_v1_results/{dataset}/seed{seed}/racr_v1_results.json` and `racr_v1_model.pt`.

- [ ] **Step 1: Add failing serialization metadata test**

Test a pure helper `build_result_payload(...)` and assert it contains `evaluation_protocol`, `feature_names`, validation split sizes, selected gamma/tau, train-derived degree thresholds, loss weights, test evaluation count equal to 1, and model path.

- [ ] **Step 2: Run test and verify failure**

Run: `pytest -q tests/test_racr_v1.py -k payload`
Expected: FAIL because helper is absent.

- [ ] **Step 3: Implement CLI and result persistence**

CLI defaults: candidate K 100, hidden 64, dropout 0.10, route budget 0.15, benefit weight 1.0, protect weight 2.0, sparse weight 1.0, gamma grid `0.25,0.5,0.75,1.0`, tau grid `0.25,0.5,0.75,1.0`, epochs 50, patience 5. Print explicit `SELECTED_GAMMA`, `SELECTED_TAU`, `RACR_ROUTE_MEAN`, `RESULT_SAVED`, and `MODEL_SAVED` lines.

- [ ] **Step 4: Add executable Sports seed42 runner**

The script must invoke existing A0/A3 paths, use `formal_racr_v1_results`, and tee to `formal_racr_v1_logs/sports/seed42_racr_v1.log`.

- [ ] **Step 5: Run tests and syntax checks**

Run: `pytest -q tests/test_racr_v1.py && python -m py_compile formal_racr_v1.py && bash -n run_racr_v1_sports42.sh`
Expected: all tests pass and both syntax checks exit 0.

### Task 6: Closed-loop analyzer

**Files:**
- Create: `racr_v1_closed_loop_analysis.py`
- Modify: `tests/test_racr_v1.py`

**Interfaces:**
- Output: `formal_racr_v1_closed_loop_results/{dataset}/seed{seed}/racr_v1_closed_loop.json`.

- [ ] **Step 1: Add failing tests for hit-type classification and group aggregation**

Test exact classification of `both_hit`, `a0_only_hit`, `a3_only_hit`, and `neither_hit`; test aggregation of route mean and Hit@20 delta.

- [ ] **Step 2: Run tests and verify failures**

Run: `pytest -q tests/test_racr_v1.py -k 'hit_type or aggregate'`
Expected: FAIL because analyzer helpers are absent.

- [ ] **Step 3: Implement analyzer**

Reload the saved RACR model and selected gamma/tau. Report route probability, applied correction, and RACR-vs-Static Hit@20 deltas for Tail/Mid/Head and the four expert hit types. Popularity groups must come only from train interactions.

- [ ] **Step 4: Run complete verification**

Run: `pytest -q tests/test_racr_v1.py && python -m py_compile racr_v1_closed_loop_analysis.py`
Expected: all tests pass and syntax check exits 0.

### Task 7: Package and handoff

**Files:**
- Create: `RACR_V1_delivery.zip`

- [ ] **Step 1: Run final verification**

Run: `pytest -q tests/test_racr_v1.py && python -m py_compile formal_racr_v1.py racr_v1_closed_loop_analysis.py && bash -n run_racr_v1_sports42.sh`
Expected: all tests pass, no syntax errors.

- [ ] **Step 2: Package only the new implementation files, tests, design, and plan**

```bash
zip -r RACR_V1_delivery.zip \
  formal_racr_v1.py \
  racr_v1_closed_loop_analysis.py \
  run_racr_v1_sports42.sh \
  tests/test_racr_v1.py \
  docs/superpowers/specs/2026-07-16-racr-v1-design.md \
  docs/superpowers/plans/2026-07-16-racr-v1-implementation.md
```

- [ ] **Step 3: Report exact AutoDL upload and execution commands**

Provide compile/test command, Sports seed42 run command, result extraction command, and closed-loop analysis command.
