# RACR-V1.3 Joint Hierarchical Routing Design

**Date:** 2026-07-16  
**Project:** zy-MITREC / MITRec_v12_score_fusion  
**Status:** Approved design, pending written-spec review

## 1. Motivation

RACR-V1.2 used one unified action softmax:

\[
[\text{NO\_OP}, \text{candidate}_1, \ldots, \text{candidate}_n]
\]

This produced complete NO_OP collapse:

- route-dev intervention rate was effectively zero;
- the best candidate logit was about four units below the NO_OP logit;
- candidate-only Top-1 accuracy was only 2.45%, versus a 1.24% random baseline;
- widening NO_OP bias increased false interventions without solving candidate selection.

The failure is architectural rather than a simple threshold issue. RACR-V1.3 therefore separates:

1. whether the user should receive an intervention;
2. which complementary candidate should be promoted.

The two tasks share one candidate encoder but use different heads and losses.

## 2. Goal

For each user, RACR-V1.3 must decide:

- preserve the A0 ranking unchanged; or
- select exactly one candidate from `Top100(A3) - Top20(A0)` and promote it to the A0 Top-10 boundary.

The model should preserve A0-only items while recovering useful A3-only candidates.

## 3. Scope

RACR-V1.3 is a post-hoc mechanism-validation model.

It will:

- reuse frozen A0 and A3 embeddings;
- reuse `formal_racr_v12_data` user-list datasets;
- train on route-train users;
- use route-dev for early stopping and gate-threshold selection;
- evaluate the test split once;
- save outputs only under `formal_racr_v13_*`.

It will not:

- modify A0/A3 embeddings;
- overwrite V1, V1.1, V1.2, CAGate, or Oracle results;
- use test labels during training or threshold selection;
- search candidate size, promotion boundary, or budget;
- jointly retrain MITRec in this version.

## 4. Fixed Candidate and Promotion Policy

Candidate set:

\[
\mathcal{C}_u =
\operatorname{Top100}_{A3}(u)
\setminus
\operatorname{Top20}_{A0}(u)
\]

Fixed policy:

- `candidate_k = 100`
- `protected_topk = 20`
- `promote_k = 10`
- `budget = 1`

If gate prediction is negative, return A0 Top-20 unchanged.

If gate prediction is positive, select the rank head's top candidate and move it to position 10 while preserving the relative order of all other A0 items.

## 5. Input Dataset

Reuse:

```text
formal_racr_v12_data/{dataset}/seed{seed}/
├── route_train_user_lists.npz
├── route_dev_user_lists.npz
└── racr_v12_metadata.json
```

Each user record contains:

- candidate item IDs;
- candidate features;
- per-candidate counterfactual utilities;
- target action;
- candidate ranks and boundary distances;
- intervention target flag.

No new counterfactual label generation is required.

## 6. Shared Candidate Encoder

For each candidate feature vector \(x_{ui}\):

1. `Linear(input_dim, 64)`
2. `LayerNorm(64)`
3. `GELU`
4. `Dropout(0.10)`
5. `Linear(64, 32)`
6. `GELU`

Output:

\[
h_{ui}\in\mathbb{R}^{32}
\]

Candidate-set context:

\[
h_u^{mean}=\operatorname{MaskedMean}_i h_{ui}
\]

\[
h_u^{max}=\operatorname{MaskedMax}_i h_{ui}
\]

\[
c_u=[h_u^{mean};h_u^{max}]
\]

Padding positions must not contribute to either pooling operation.

## 7. User Gate Head

The gate head predicts whether at least one useful complementary candidate exists.

Input:

\[
c_u
\]

Output:

\[
g_u=f_{\text{gate}}(c_u)
\]

Gate target:

```text
1: user has at least one strictly positive-utility candidate
0: otherwise
```

Loss:

\[
L_{\text{gate}}
=
\operatorname{BCEWithLogits}(g_u,y_u)
\]

Positive-class weight:

\[
w_+
=
\frac{N_{\text{NOOP}}}{N_{\text{INTERVENE}}}
\]

The value is calculated from route-train and stored in checkpoint metadata.

## 8. Conditional Candidate Rank Head

Candidate score:

\[
r_{ui}=f_{\text{rank}}([h_{ui};c_u])
\]

The rank loss is computed only for intervention users.

### 8.1 Soft Utility Target

For utility \(v_{ui}\):

\[
q_{ui}
=
\frac{\max(v_{ui},0)}
{\sum_j\max(v_{uj},0)}
\]

Only strictly positive-utility candidates have nonzero target probability.

Listwise ranking loss:

\[
L_{\text{rank}}
=
-\sum_i q_{ui}
\log\operatorname{softmax}(r_{ui})
\]

### 8.2 Hard-negative Margin

For every intervention user:

- positive candidate: highest-utility candidate;
- hard negative: highest-scoring nonpositive candidate.

\[
L_{\text{hard}}
=
\operatorname{softplus}
\left(
m-r_{u,+}+\max r_{u,-}
\right)
\]

Defaults:

- `margin = 0.20`
- `hard_loss_weight = 0.20`

NO_OP users do not contribute to rank or hard-negative losses.

## 9. Total Training Objective

During joint training:

\[
L
=
L_{\text{gate}}
+
L_{\text{rank}}
+
0.2L_{\text{hard}}
\]

Gate and rank losses must be logged separately.

## 10. Two-stage Training

### Stage 1: Rank Warm-up

- train shared encoder and rank head;
- freeze gate head;
- use only intervention users for rank and hard-negative losses;
- epochs: 10;
- learning rate: 0.001.

Purpose: establish useful candidate ordering before gate learning begins.

### Stage 2: Joint Training

- unfreeze all modules;
- train gate, shared encoder, and rank head jointly;
- maximum epochs: 60;
- patience: 8;
- AdamW;
- learning rate: 0.001;
- weight decay: 0.0001;
- gradient clipping: 5.0.

## 11. Checkpoint Selection

Checkpoint selection must not use final recommendation score as the only criterion.

Route-dev task score:

\[
S_{\text{task}}
=
\sqrt{
\operatorname{GateAP}
\times
\operatorname{CandidateMRR}
}
\]

Select checkpoint by:

1. higher task score;
2. higher candidate Top-1 accuracy;
3. lower dev total loss;
4. earlier epoch.

This prevents an all-NO_OP model from winning solely because A0 is strong.

## 12. Gate Threshold Selection

Do not search a fixed logit bias.

Compute route-dev gate scores and evaluate intervention-rate targets:

```text
0%, 2%, 5%, 8%, 10%, 12%, 15%, 18%, 20%, 25%, 30%
```

For each target rate:

1. derive threshold from the route-dev gate-score quantile;
2. apply the rank head's Top-1 candidate when gate score exceeds threshold;
3. calculate Recall@10, Recall@20, NDCG@10, NDCG@20;
4. calculate balanced geometric score.

Selection order:

1. higher balanced score;
2. fewer interventions;
3. higher threshold;
4. deterministic numeric ordering.

Test users use the selected route-dev threshold once.

## 13. Evaluation Metrics

### 13.1 Main Recommendation Metrics

For:

- A0
- A3
- Static Fusion
- RACR-V1.3

Report:

- Recall@10
- Recall@20
- NDCG@10
- NDCG@20
- balanced geometric score

### 13.2 Gate Diagnostics

On route-dev:

- ROC-AUC
- Average Precision
- precision
- recall
- F1
- predicted intervention rate
- confusion counts

### 13.3 Candidate Ranking Diagnostics

Only on true intervention users:

- Top-1 accuracy
- Top-5 accuracy
- Top-10 accuracy
- MRR
- mean target rank
- median target rank
- random Top-1 baseline

### 13.4 Closed-loop Diagnostics

On test:

- Tail/Mid/Head Hit@20
- A0-only Hit@20
- A3-only Hit@20
- intervention count by group
- selected-target count by group

Test labels are used only in this final diagnostic script.

## 14. Initial Success Criteria

Continue to all nine dataset/seed combinations only if most of the following hold:

- Gate ROC-AUC > 0.65
- Gate AP materially exceeds the positive-rate baseline
- candidate Top-1 > 5%
- candidate Top-5 > 20%
- candidate Top-10 > 35%
- selected intervention rate between 5% and 25%
- balanced recommendation score is not lower than Static Fusion
- Recall@10 or NDCG@10 exceeds Static Fusion
- A0-only Hit@20 is not below Static Fusion
- A3-only Hit@20 is not below Static Fusion

These are research targets, not guaranteed outcomes.

## 15. Files

Create:

- `racr_v13_core.py`
- `formal_racr_v13.py`
- `diagnose_racr_v13.py`
- `racr_v13_closed_loop_analysis.py`
- `run_racr_v13_sports42.sh`
- `tests/test_racr_v13.py`
- `RACR_V13_README.md`

Reuse without modification:

- `racr_v12_core.py`
- `formal_racr_v12_data/`
- `MITRec/load_data.py`
- A0/A3 embedding files

Output directories:

- `formal_racr_v13_results/`
- `formal_racr_v13_logs/`
- `formal_racr_v13_diagnosis_logs/`
- `formal_racr_v13_closed_loop_results/`
- `formal_racr_v13_closed_loop_logs/`

## 16. Required Tests

The implementation must verify:

1. masked mean/max ignores padding;
2. gate output shape is one logit per user;
3. rank logits are one score per candidate;
4. padded candidates cannot be selected;
5. NO_OP users contribute zero rank loss;
6. intervention users contribute positive rank loss;
7. utility soft targets sum to one for intervention users;
8. hard-negative loss excludes positive candidates and padding;
9. gate class weight equals train NO_OP/intervention ratio;
10. rank warm-up freezes gate parameters;
11. joint stage updates gate and rank modules;
12. task-score checkpoint selection rejects all-NO_OP collapse when ranking ability is better elsewhere;
13. quantile thresholds produce the intended intervention-rate ordering;
14. selected intervention count never exceeds one per user;
15. test labels are not consumed during training or threshold selection;
16. V1.2 and earlier output directories are never used as V1.3 outputs.

## 17. Failure Interpretation

If V1.3 fails, diagnosis must separate:

- gate discrimination failure;
- candidate ranking failure;
- threshold selection failure;
- route-dev/test distribution shift.

No architecture modification should be made until those four components are reported independently.

## 18. Delivery Acceptance

Delivery is accepted when:

- all V1.3 tests pass;
- all Python files compile;
- the shell script passes `bash -n`;
- all `--help` entry points load successfully;
- the package contains no datasets, embeddings, model checkpoints, or experiment outputs;
- the Sports seed42 pipeline can run from the existing project root without modifying earlier results.
