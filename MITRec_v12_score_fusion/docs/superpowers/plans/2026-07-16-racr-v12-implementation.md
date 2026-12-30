# RACR-V1.2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible RACR-V1.2 post-hoc validation pipeline that chooses one user-level action—NO_OP or one A3 complementary candidate promoted to the A0 Top-10 boundary—using a masked listwise model.

**Architecture:** Reuse frozen A0/A3 embeddings and the existing MITRec data loader. Convert route-train and route-dev users into variable-length action lists, train a shared candidate encoder plus list-context NO_OP/candidate scorers, select one `no_op_bias` on route-dev, and evaluate test users exactly once. Keep closed-loop and diagnosis logic in separate scripts so no test labels enter model training or configuration selection.

**Tech Stack:** Python 3.9+, NumPy, PyTorch, pytest, existing `MITRec.load_data`, existing A0/A3 `.npz` embeddings.

## Global Constraints

- `candidate_k = 100`.
- `protected_topk = 20`.
- `promote_k = 10`.
- `budget = 1`.
- Candidate set is exactly `Top100(A3) - Top20(A0)`.
- Existing A0/A3, CAGate-V4B, RACR-V1, RACR-V1.1, and Oracle files must never be modified or overwritten.
- Route-train and route-dev may use their own split targets to generate labels; test labels must not be consumed by training, early stopping, or `no_op_bias` selection.
- Popularity and user-activity features must be computed only from training interactions.
- The only selected post-training scalar is `no_op_bias ∈ {-1.5,-1.0,-0.5,0.0,0.5,1.0,1.5}`.
- Main model selection uses the geometric mean of Recall@10, Recall@20, NDCG@10, and NDCG@20.
- Ties prefer fewer interventions, then larger `no_op_bias`.
- All new output paths use the `formal_racr_v12_*` prefix.

---

## File Structure

- Create `racr_v12_core.py`  
  Ranking utilities, features, list records, padding/collation, model, masked loss, metrics, deterministic target selection, action application, checkpoint helpers.

- Create `build_racr_v12_user_lists.py`  
  Build route-train/route-dev user-list datasets from existing A0/A3 embeddings and save compressed arrays plus metadata.

- Create `formal_racr_v12.py`  
  Load user lists, train with early stopping, select `no_op_bias` on route-dev, evaluate A0/A3/Static/RACR on test, and save model/results.

- Create `racr_v12_closed_loop_analysis.py`  
  Load the selected model and calculate Tail/Mid/Head and A0-only/A3-only Hit@20 plus intervention behavior.

- Create `diagnose_racr_v12.py`  
  Report action-label balance, intervention precision/recall/F1, NO_OP accuracy, positive-user candidate Top-1 accuracy, action confusion, and bias-table behavior.

- Create `run_racr_v12_sports42.sh`  
  End-to-end Sports seed42 pipeline with resume-safe data generation.

- Create `RACR_V12_README.md`  
  Upload, test, run, inspect, and interpretation instructions.

- Create `tests/test_racr_v12.py`  
  Unit and small synthetic integration tests.

- Reuse without modification:
  - `MITRec/load_data.py`
  - `formal_racr_v11.py`
  - `racr_v11_core.py`

---

### Task 1: Core Ranking, Action Labels, and Padding

**Files:**
- Create: `racr_v12_core.py`
- Create: `tests/test_racr_v12.py`
- Reuse: `racr_v11_core.py`

**Interfaces:**
- Produces:
  - `NO_OP_ACTION: int = 0`
  - `V12_FEATURE_NAMES: tuple[str, ...]`
  - `candidate_items_a3_minus_a0(...) -> np.ndarray`
  - `promote_one_at_boundary(base_ranking, candidate, promote_k=10, max_k=20) -> np.ndarray`
  - `select_target_action(candidate_ids, utilities, a3_ranks, boundary_gaps) -> int`
  - `ListRecord`
  - `pad_list_records(records) -> dict[str, torch.Tensor]`
  - `masked_mean_max(encoded, candidate_mask) -> tuple[Tensor, Tensor]`

- [ ] **Step 1: Write failing tests for NO_OP, promotion, and deterministic action target**

```python
def test_noop_action_preserves_a0_top20_exactly():
    base = np.arange(20)
    result = apply_action_to_ranking(base, candidate_ids=np.array([90]), action_index=0)
    np.testing.assert_array_equal(result, base)


def test_candidate_action_promotes_exactly_one_item_to_top10_boundary():
    base = np.arange(20)
    result = apply_action_to_ranking(
        base,
        candidate_ids=np.array([99, 98]),
        action_index=1,
        promote_k=10,
    )
    assert result[9] == 99
    assert len(result) == 20
    assert len(set(result.tolist())) == 20


def test_target_action_prefers_utility_then_rank_then_gap_then_item_id():
    action = select_target_action(
        candidate_ids=np.array([30, 20, 10]),
        utilities=np.array([0.2, 0.2, 0.2]),
        a3_ranks=np.array([4, 2, 2]),
        boundary_gaps=np.array([0.1, 0.3, 0.3]),
    )
    assert action == 3
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "noop or promotes or target_action"
```

Expected: collection/import failure because `racr_v12_core.py` does not exist.

- [ ] **Step 3: Implement ranking and deterministic-label utilities**

Implement:

```python
NO_OP_ACTION = 0

def apply_action_to_ranking(base_ranking, candidate_ids, action_index, promote_k=10):
    if action_index == NO_OP_ACTION:
        return np.asarray(base_ranking, dtype=np.int64).copy()
    candidate = int(candidate_ids[action_index - 1])
    return promote_one_at_boundary(base_ranking, candidate, promote_k, max_k=20)
```

`select_target_action` must return `0` when no utility is strictly positive and otherwise return the one-based candidate action index after the specified deterministic sort.

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "noop or promotes or target_action"
```

Expected: `3 passed`.

- [ ] **Step 5: Write failing tests for padding and masked pooling**

```python
def test_padding_mask_excludes_padding_from_mean_and_max():
    encoded = torch.tensor([
        [[1.0, 2.0], [3.0, 4.0], [999.0, 999.0]],
    ])
    mask = torch.tensor([[True, True, False]])
    mean, maximum = masked_mean_max(encoded, mask)
    torch.testing.assert_close(mean, torch.tensor([[2.0, 3.0]]))
    torch.testing.assert_close(maximum, torch.tensor([[3.0, 4.0]]))


def test_empty_candidate_list_has_zero_context_and_only_noop_valid():
    batch = pad_list_records([make_record(candidate_count=0, target_action=0)])
    assert batch["candidate_mask"].shape == (1, 1)
    assert not bool(batch["candidate_mask"][0, 0])
    assert bool(batch["action_mask"][0, 0])
    assert not bool(batch["action_mask"][0, 1])
```

- [ ] **Step 6: Run padding tests and verify RED**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "padding or empty_candidate"
```

Expected: failure because list records/collation/pooling are missing.

- [ ] **Step 7: Implement `ListRecord`, padded collation, and masked pooling**

Requirements:

- pad candidate tensors to at least length 1;
- `candidate_mask=True` only for real candidates;
- `action_mask[:,0]=True` for NO_OP;
- `action_mask[:,1:]=candidate_mask`;
- target action remains zero-based in the combined action list;
- masked mean for empty lists returns zero;
- masked max for empty lists returns zero rather than `-inf`.

- [ ] **Step 8: Run Task 1 tests**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "noop or promotes or target_action or padding or empty_candidate"
```

Expected: all focused tests pass.

- [ ] **Step 9: Commit**

```bash
git add racr_v12_core.py tests/test_racr_v12.py
git commit -m "feat: add RACR v1.2 list action core"
```

When no Git repository is available, preserve the same task boundary in the delivery changelog instead of committing.

---

### Task 2: Candidate Features and User-list Dataset Builder

**Files:**
- Modify: `racr_v12_core.py`
- Create: `build_racr_v12_user_lists.py`
- Modify: `tests/test_racr_v12.py`

**Interfaces:**
- Consumes:
  - A0/A3 scores and masks
  - `candidate_items_a3_minus_a0`
  - train-only group information
- Produces:
  - `build_v12_candidate_features(...) -> np.ndarray`
  - `compute_action_utilities(...) -> np.ndarray`
  - `generate_user_record(...) -> ListRecord`
  - `save_user_list_dataset(path, records, metadata)`
  - `load_user_list_dataset(path)`

- [ ] **Step 1: Write failing tests for candidate-set and feature invariants**

```python
def test_candidate_set_is_top100_a3_minus_top20_a0():
    a0 = np.arange(120, dtype=float)
    a3 = np.arange(120, dtype=float)[::-1]
    candidates = candidate_items_a3_minus_a0(a0, a3, candidate_k=100, protected_topk=20)
    protected = set(topk_indices_1d(a0, 20))
    assert not protected.intersection(candidates.tolist())
    assert len(candidates) <= 100


def test_features_have_fixed_order_and_train_only_group_fields():
    features = build_v12_candidate_features(...)
    assert features.shape == (2, len(V12_FEATURE_NAMES))
    assert np.isfinite(features).all()
```

- [ ] **Step 2: Run and verify RED**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "candidate_set or features_have"
```

Expected: failure because V1.2 feature builder is missing.

- [ ] **Step 3: Implement feature generation**

Use a fixed ordered tuple of names. Include at minimum:

```python
(
    "a0_z", "a3_z", "score_diff", "abs_score_diff",
    "a0_rank_pct", "a3_rank_pct", "rank_diff_pct",
    "gap_to_top10", "gap_to_top20",
    "a3_top10", "a3_top20", "a3_top50",
    "user_activity_log", "item_popularity_log",
    "item_tail", "item_mid", "item_head",
    "candidate_set_size_log",
    "candidate_a3_z_mean", "candidate_a3_z_max",
    "candidate_score_diff_mean", "candidate_score_diff_max",
)
```

All group/activity/popularity inputs come from `build_group_info(train_edges, ...)`.

- [ ] **Step 4: Run feature tests and verify GREEN**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "candidate_set or features_have"
```

Expected: focused tests pass.

- [ ] **Step 5: Write failing tests for action utility and split isolation**

```python
def test_user_without_positive_utility_targets_noop():
    record = generate_user_record(...)
    assert record.target_action == 0


def test_user_with_positive_candidate_targets_best_action():
    record = generate_user_record(...)
    assert record.target_action == 1
    assert record.has_intervention_target


def test_route_train_and_route_dev_users_are_disjoint_and_test_is_not_saved():
    metadata = build_split_metadata(...)
    assert set(metadata["route_train_users"]).isdisjoint(metadata["route_dev_users"])
    assert "test_users" not in metadata["label_generation"]
```

- [ ] **Step 6: Run and verify RED**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "positive_utility or route_train"
```

Expected: failure because record generation and metadata functions are missing.

- [ ] **Step 7: Implement dataset construction**

`build_racr_v12_user_lists.py` must:

1. load the dataset through `MITRec.load_data.load_data`;
2. load A0/A3 embeddings;
3. deterministically split validation users with the same seed and 80/20 ratio;
4. generate route-train records from route-train validation targets/masks;
5. generate route-dev records from route-dev validation targets/masks;
6. never generate or serialize test action labels;
7. save:
   - `route_train_user_lists.npz`
   - `route_dev_user_lists.npz`
   - `racr_v12_metadata.json`

The NPZ representation uses flattened arrays plus offsets:

```text
user_ids
candidate_offsets
candidate_ids_flat
candidate_features_flat
candidate_utilities_flat
candidate_a3_ranks_flat
candidate_boundary_gaps_flat
target_actions
has_intervention_target
```

- [ ] **Step 8: Add round-trip serialization test**

```python
def test_user_list_dataset_round_trip(tmp_path):
    records = [...]
    save_user_list_dataset(tmp_path / "data.npz", records)
    loaded = load_user_list_dataset(tmp_path / "data.npz")
    assert_records_equal(records, loaded)
```

- [ ] **Step 9: Run Task 2 tests**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "candidate_set or features or utility or route_train or round_trip"
```

Expected: all Task 2 tests pass.

- [ ] **Step 10: Commit**

```bash
git add racr_v12_core.py build_racr_v12_user_lists.py tests/test_racr_v12.py
git commit -m "feat: build RACR v1.2 user action lists"
```

---

### Task 3: Listwise Model and Weighted Objective

**Files:**
- Modify: `racr_v12_core.py`
- Modify: `tests/test_racr_v12.py`

**Interfaces:**
- Produces:
  - `NoOpAwareListwiseRouter`
  - `masked_action_cross_entropy(...)`
  - `action_margin_loss(...)`
  - `compute_intervention_weight(target_actions) -> float`
  - `choose_action(action_logits, action_mask, no_op_bias) -> Tensor`

- [ ] **Step 1: Write failing shape/mask tests**

```python
def test_router_returns_noop_plus_candidate_logits():
    model = NoOpAwareListwiseRouter(input_dim=len(V12_FEATURE_NAMES))
    features = torch.randn(2, 4, len(V12_FEATURE_NAMES))
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    logits = model(features, mask)
    assert logits.shape == (2, 5)
    assert torch.isneginf(logits[0, 3:]).all()


def test_padding_cannot_be_selected_even_with_large_raw_value():
    logits = torch.tensor([[0.0, 1.0, 999.0]])
    action_mask = torch.tensor([[True, True, False]])
    selected = choose_action(logits, action_mask, no_op_bias=0.0)
    assert selected.item() == 1
```

- [ ] **Step 2: Run and verify RED**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "router_returns or padding_cannot"
```

Expected: failure because the model and action selector are missing.

- [ ] **Step 3: Implement the model**

Implement:

```python
class NoOpAwareListwiseRouter(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, embedding_dim=32, dropout=0.10):
        ...
    def forward(self, candidate_features, candidate_mask):
        ...
```

Candidate scorer consumes `[candidate_embedding, mean_context, max_context]`. NO_OP scorer consumes `[mean_context, max_context]`.

Before returning, prepend NO_OP and mask padded candidate logits with `torch.finfo(dtype).min` or `-inf`.

- [ ] **Step 4: Run shape/mask tests and verify GREEN**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "router_returns or padding_cannot"
```

Expected: both pass.

- [ ] **Step 5: Write failing objective tests**

```python
def test_intervention_weight_uses_square_root_ratio():
    targets = np.array([0, 0, 0, 1])
    assert compute_intervention_weight(targets) == pytest.approx(np.sqrt(3.0))


def test_weighted_listwise_loss_is_finite_and_backpropagates():
    ...
    loss.backward()
    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_margin_loss_rewards_correct_action_separation():
    good = action_margin_loss(torch.tensor([[2.0, 0.0]]), ...)
    bad = action_margin_loss(torch.tensor([[0.0, 2.0]]), ...)
    assert good < bad
```

- [ ] **Step 6: Run and verify RED**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "intervention_weight or listwise_loss or margin_loss"
```

Expected: failure because objective helpers are missing.

- [ ] **Step 7: Implement weighted choice and margin losses**

Requirements:

- cross entropy is computed per user;
- candidate-target users receive the square-root intervention weight;
- NO_OP users receive weight 1;
- margin loss compares target action with the strongest valid competing action;
- invalid actions never affect the maximum;
- total training objective is `choice + 0.2 * margin`.

- [ ] **Step 8: Run Task 3 tests**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "router or padding_cannot or intervention_weight or listwise_loss or margin_loss"
```

Expected: all Task 3 tests pass.

- [ ] **Step 9: Commit**

```bash
git add racr_v12_core.py tests/test_racr_v12.py
git commit -m "feat: add no-op-aware listwise router"
```

---

### Task 4: Training, Early Stopping, Bias Selection, and Test Evaluation

**Files:**
- Create: `formal_racr_v12.py`
- Modify: `tests/test_racr_v12.py`

**Interfaces:**
- Produces:
  - `train_one_epoch(...)`
  - `evaluate_list_loss(...)`
  - `predict_user_actions(...)`
  - `evaluate_recommendation_split(...)`
  - `compute_route_dev_diagnostics(...)`
  - `choose_best_bias(rows) -> dict`
  - model checkpoint and `racr_v12_results.json`

- [ ] **Step 1: Write failing tie-break and diagnostics tests**

```python
def test_bias_tie_break_prefers_fewer_interventions_then_larger_bias():
    rows = [
        {"balanced_score": 0.1, "intervention_rate": 0.2, "no_op_bias": 0.0},
        {"balanced_score": 0.1, "intervention_rate": 0.1, "no_op_bias": 0.5},
        {"balanced_score": 0.1, "intervention_rate": 0.1, "no_op_bias": 1.0},
    ]
    assert choose_best_bias(rows)["no_op_bias"] == 1.0


def test_route_dev_diagnostics_separate_user_detection_and_candidate_top1():
    diagnostics = compute_route_dev_diagnostics(...)
    assert diagnostics["intervention_user_precision"] == pytest.approx(...)
    assert diagnostics["positive_user_candidate_top1_accuracy"] == pytest.approx(...)
```

- [ ] **Step 2: Run and verify RED**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "bias_tie or route_dev_diagnostics"
```

Expected: failure because `formal_racr_v12.py` is missing.

- [ ] **Step 3: Implement training and selection**

Training requirements:

- DataLoader uses `pad_list_records`;
- AdamW, LR `1e-3`, weight decay `1e-4`;
- maximum `80` epochs;
- patience `8`;
- gradient clipping `5.0`;
- checkpoint criterion:
  1. higher route-dev balanced recommendation score;
  2. lower route-dev loss when balanced score ties;
  3. lower intervention rate when both tie;
- save training history and exact split protocol.

Bias selection requirements:

```python
NO_OP_BIASES = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
```

Route-dev selection only. Test evaluation occurs after selected checkpoint and bias are fixed.

- [ ] **Step 4: Implement recommendation evaluation**

For each user:

1. produce A0, A3, and 0.5 static-fusion rankings;
2. build the V1.2 candidate feature list without targets;
3. predict one action;
4. apply NO_OP or promote one candidate to K=10;
5. update Recall/NDCG accumulators.

Test output must include:

```text
A0
A3
StaticFusion
RACR_V12
SELECTED_NO_OP_BIAS
RACR_V12_AVG_PROMOTIONS_PER_USER
RACR_V12_INTERVENTION_USER_RATE
RESULT_SAVED
MODEL_SAVED
```

- [ ] **Step 5: Add tiny synthetic training test**

```python
def test_tiny_listwise_training_reduces_loss_and_saves_checkpoint(tmp_path):
    ...
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert checkpoint_path.exists()
```

- [ ] **Step 6: Run Task 4 tests**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "bias_tie or diagnostics or tiny_listwise"
```

Expected: all Task 4 tests pass.

- [ ] **Step 7: Commit**

```bash
git add formal_racr_v12.py tests/test_racr_v12.py
git commit -m "feat: train and evaluate RACR v1.2"
```

---

### Task 5: Closed-loop and Diagnostic Reports

**Files:**
- Create: `racr_v12_closed_loop_analysis.py`
- Create: `diagnose_racr_v12.py`
- Modify: `tests/test_racr_v12.py`

**Interfaces:**
- Closed loop consumes the saved model/result and test split.
- Diagnosis consumes route-dev lists, saved model, and selected bias.

- [ ] **Step 1: Write failing grouped-analysis tests**

```python
def test_closed_loop_box_reports_hit_and_intervention_counts():
    box = ClosedLoopBox()
    box.add(targets={5}, static_ranking=[5], racr_ranking=[1], intervened=True)
    result = box.result()
    assert result["target_count"] == 1
    assert result["Static_Hit@20_percent"] == 100.0
    assert result["RACR_Hit@20_percent"] == 0.0
    assert result["intervention_user_count"] == 1
```

- [ ] **Step 2: Run and verify RED**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "closed_loop_box"
```

Expected: failure because the analysis class is missing.

- [ ] **Step 3: Implement closed-loop analysis**

Groups:

- Tail;
- Mid;
- Head;
- A0-only hit;
- A3-only hit.

For each group, report:

- target count;
- Static Hit@20;
- RACR Hit@20;
- RACR minus Static percentage points;
- users/cases with intervention;
- selected target count where applicable.

Save:

```text
formal_racr_v12_closed_loop_results/{dataset}/seed{seed}/racr_v12_closed_loop.json
```

- [ ] **Step 4: Implement route-dev diagnosis**

Report:

- NO_OP and intervention-user label counts;
- model intervention-user precision/recall/F1;
- overall action accuracy;
- NO_OP accuracy;
- positive-user candidate Top-1 accuracy;
- mean candidate-list length;
- selected action distribution;
- diagnostics for all seven bias values;
- selected-bias confusion counts.

Save:

```text
formal_racr_v12_results/{dataset}/seed{seed}/racr_v12_diagnosis.json
```

- [ ] **Step 5: Run Task 5 tests**

Run:

```bash
pytest -q tests/test_racr_v12.py -k "closed_loop or diagnosis"
```

Expected: all Task 5 tests pass.

- [ ] **Step 6: Commit**

```bash
git add racr_v12_closed_loop_analysis.py diagnose_racr_v12.py tests/test_racr_v12.py
git commit -m "feat: add RACR v1.2 routing diagnostics"
```

---

### Task 6: AutoDL Runner and Documentation

**Files:**
- Create: `run_racr_v12_sports42.sh`
- Create: `RACR_V12_README.md`

**Interfaces:**
- Shell pipeline produces all expected data, result, model, diagnosis, and closed-loop files.

- [ ] **Step 1: Write the runner**

The script must:

```bash
set -euo pipefail
```

Then:

1. create all V1.2 log/output directories;
2. generate lists only if all expected data files are absent;
3. run `formal_racr_v12.py`;
4. run `diagnose_racr_v12.py`;
5. run `racr_v12_closed_loop_analysis.py`;
6. tee each stage to a separate log.

- [ ] **Step 2: Write README commands**

Include exact commands for:

- upload/unzip;
- `py_compile`;
- `bash -n`;
- pytest;
- Sports seed42 run;
- main-result `grep`;
- diagnosis `grep`;
- closed-loop `grep`;
- success criteria;
- explicit warning that Oracle is diagnostic only.

- [ ] **Step 3: Verify shell syntax**

Run:

```bash
bash -n run_racr_v12_sports42.sh
```

Expected: exit code `0`, no output.

- [ ] **Step 4: Commit**

```bash
git add run_racr_v12_sports42.sh RACR_V12_README.md
git commit -m "docs: add RACR v1.2 AutoDL workflow"
```

---

### Task 7: Full Verification and Delivery Package

**Files:**
- Verify all created files.
- Create: `RACR_V12_delivery.zip`

- [ ] **Step 1: Run the complete test suite**

```bash
pytest -q tests/test_racr_v12.py
```

Expected: all tests pass, zero failures.

- [ ] **Step 2: Compile every Python entry point**

```bash
python -m py_compile \
  racr_v12_core.py \
  build_racr_v12_user_lists.py \
  formal_racr_v12.py \
  racr_v12_closed_loop_analysis.py \
  diagnose_racr_v12.py
```

Expected: exit code `0`.

- [ ] **Step 3: Run shell syntax verification**

```bash
bash -n run_racr_v12_sports42.sh
```

Expected: exit code `0`.

- [ ] **Step 4: Run import smoke tests**

```bash
python build_racr_v12_user_lists.py --help
python formal_racr_v12.py --help
python diagnose_racr_v12.py --help
python racr_v12_closed_loop_analysis.py --help
```

Expected: all four print usage and exit code `0`.

- [ ] **Step 5: Verify no forbidden output prefixes**

```bash
grep -R "formal_racr_v11_results\|formal_racr_v1_results" \
  racr_v12_core.py \
  build_racr_v12_user_lists.py \
  formal_racr_v12.py \
  racr_v12_closed_loop_analysis.py \
  diagnose_racr_v12.py \
  run_racr_v12_sports42.sh
```

Expected: no matches except documented input references, never output assignments.

- [ ] **Step 6: Package the delivery**

```bash
zip -r RACR_V12_delivery.zip \
  racr_v12_core.py \
  build_racr_v12_user_lists.py \
  formal_racr_v12.py \
  racr_v12_closed_loop_analysis.py \
  diagnose_racr_v12.py \
  run_racr_v12_sports42.sh \
  RACR_V12_README.md \
  tests/conftest.py \
  tests/test_racr_v12.py \
  docs/superpowers/specs/2026-07-16-racr-v12-listwise-routing-design.md \
  docs/superpowers/plans/2026-07-16-racr-v12-implementation.md
```

- [ ] **Step 7: Inspect package contents**

```bash
unzip -l RACR_V12_delivery.zip
```

Expected: all listed files are present once, with no model/data/result artifacts embedded.

- [ ] **Step 8: Record verification evidence**

Save the exact pytest count, compile result, shell result, and package listing in the completion response. Do not claim the AutoDL full experiment passed because the local environment lacks the Sports dataset and formal embeddings.
