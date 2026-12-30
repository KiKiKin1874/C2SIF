# RACR-V1.2 No-op-aware Listwise Counterfactual Routing Design

**Date:** 2026-07-16  
**Project:** zy-MITREC / MITRec_v12_score_fusion  
**Status:** Approved design, pending written-spec review

## 1. Purpose

RACR-V1.2 addresses the failure mode observed in RACR-V1 and RACR-V1.1:

- RACR-V1 protected A0 but could not recover A3-only candidates.
- RACR-V1.1 used candidate-wise benefit/harm classification, but the candidate-level positive rate was only 0.189%, causing extremely conservative intervention.
- Oracle analysis showed that the candidate space is valuable:
  - `Top100(A3) - Top20(A0)` covers 13.63% of target occurrences.
  - 14.91% of users contain at least one useful complementary candidate.
  - 97.51% of users requiring intervention need only one promoted candidate.
  - All useful Oracle interventions occur at `K=10`.
  - Oracle K10-B1 reaches nearly the same upper bound as K10-B3.

The research question is therefore:

> For each user, should the system preserve A0 unchanged, or promote exactly one complementary A3 candidate to the A0 Top-10 boundary?

The method must learn this as a user-level listwise action-selection problem rather than as independent candidate classification.

## 2. Scope

RACR-V1.2 is a post-hoc mechanism-validation model using frozen A0 and A3 embeddings.

It will:

- reuse existing A0/A3 embeddings;
- use route-train users for training;
- use route-dev users only for early stopping and `no_op_bias` selection;
- evaluate test users once after model/configuration selection;
- keep A0/A3, CAGate-V4B, RACR-V1, RACR-V1.1, and Oracle files unchanged.

It will not:

- jointly retrain MITRec;
- use test labels during training or parameter selection;
- search `candidate_k`, `protected_topk`, `promote_k`, or `budget`;
- report Oracle numbers as deployable model results.

## 3. Fixed Decision Space

For user \(u\), construct:

\[
\mathcal{C}_u = \operatorname{Top100}_{A3}(u) \setminus \operatorname{Top20}_{A0}(u)
\]

The action set is:

\[
\mathcal{A}_u =
\{\text{NO\_OP}\}
\cup
\{\text{PROMOTE}(i):i\in\mathcal{C}_u\}
\]

Fixed inference configuration:

- `candidate_k = 100`
- `protected_topk = 20`
- `promote_k = 10`
- `budget = 1`

`NO_OP` returns the A0 Top-20 ranking unchanged.

`PROMOTE(i)` moves candidate \(i\) to the A0 Top-10 boundary and preserves the relative order of all remaining A0 items.

## 4. User-list Dataset Construction

Each user is one training sample containing:

- user ID;
- candidate item IDs;
- candidate feature matrix;
- candidate validity mask;
- action target;
- per-candidate counterfactual utility;
- metadata for diagnostics.

### 4.1 Action Label

For every candidate, simulate promotion to the Top-10 boundary using only the current split's ground-truth target.

Compute:

- \(\Delta\text{Recall@10}\)
- \(\Delta\text{Recall@20}\)
- \(\Delta\text{NDCG@10}\)
- \(\Delta\text{NDCG@20}\)

The candidate utility is the change in the geometric mean of the four metrics.

The target action is:

- `NO_OP` when no candidate has strictly positive utility;
- otherwise, the positive-utility candidate selected by:
  1. larger counterfactual utility;
  2. better A3 rank;
  3. smaller distance to the A0 Top-10 boundary;
  4. smaller item ID.

Only route-train and route-dev labels are generated. Test labels are never used by model training or hyperparameter selection.

### 4.2 Candidate Features

The feature vector must be computable without evaluation labels and reuse the established RACR feature conventions.

Required features include:

- standardized A0 score;
- standardized A3 score;
- A3–A0 score difference;
- absolute score difference;
- A0 rank percentile;
- A3 rank percentile;
- rank difference;
- distance to A0 Top-10 boundary;
- distance to A0 Top-20 boundary;
- A3 Top-10/20/50 flags;
- user activity;
- item popularity;
- Tail/Mid/Head indicators;
- candidate-set size;
- candidate-set score/rank summary features where applicable.

Popularity and user activity are computed only from training interactions.

## 5. Model Architecture

### 5.1 Candidate Encoder

Each candidate feature vector \(x_{ui}\) is encoded by:

1. `Linear(input_dim, 64)`
2. `LayerNorm(64)`
3. `GELU`
4. `Dropout(0.10)`
5. `Linear(64, 32)`
6. `GELU`

The output is \(h_{ui}\in\mathbb{R}^{32}\).

### 5.2 Candidate-set Context

For each user:

\[
h_u^{mean}=\operatorname{mean}_i h_{ui}
\]

\[
h_u^{max}=\operatorname{max}_i h_{ui}
\]

The list context is:

\[
c_u=[h_u^{mean};h_u^{max}]
\]

Masks ensure padding does not contribute to mean or max pooling.

### 5.3 Action Scores

Candidate action score:

\[
s_{ui}=f_{candidate}([h_{ui};c_u])
\]

NO_OP score:

\[
s_{u0}=f_{noop}(c_u)
\]

The final action-logit vector is:

\[
[s_{u0},s_{u1},...,s_{un}]
\]

Invalid/padded candidate logits are masked with negative infinity before softmax or argmax.

## 6. Training Objective

### 6.1 Weighted Listwise Choice Loss

Use user-level weighted cross entropy over all actions.

Users whose target action is a candidate receive:

\[
w_+
=
\sqrt{\frac{N_{NO\_OP}}{N_{INTERVENE}}}
\]

The value is calculated from route-train and saved in metadata. NO_OP users use weight 1.0.

### 6.2 Action-margin Loss

For intervention users:

\[
L_{margin}^{+}
=
\operatorname{softplus}
\left(
m -
(s_{target}-\max_{a\neq target}s_a)
\right)
\]

For NO_OP users:

\[
L_{margin}^{-}
=
\operatorname{softplus}
\left(
m -
(s_{NO\_OP}-\max_i s_i)
\right)
\]

Use:

- `margin = 0.20`
- `margin_weight = 0.20`

Total objective:

\[
L=L_{choice}+0.2L_{margin}
\]

Optimizer weight decay provides the \(L_2\) regularization term:

- `weight_decay = 1e-4`

## 7. Training Protocol

Default training settings:

- hidden dimensions: 64 and 32;
- dropout: 0.10;
- optimizer: AdamW;
- learning rate: 0.001;
- weight decay: 0.0001;
- maximum epochs: 80;
- patience: 8;
- gradient clipping: 5.0;
- fixed random seed;
- variable-length user lists handled by padded mini-batches and masks.

Early stopping uses route-dev listwise loss and route-dev balanced recommendation score. The checkpoint must retain the best route-dev balanced score; ties prefer lower intervention rate.

## 8. Validation and Configuration Selection

Only one post-training scalar is selected:

\[
s'_{NO\_OP}=s_{NO\_OP}+b
\]

Search:

```text
no_op_bias ∈ {-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5}
```

Selection metric:

\[
\left(
R@10\times R@20\times NDCG@10\times NDCG@20
\right)^{1/4}
\]

Tie-breaking:

1. fewer promoted users;
2. larger NO_OP bias;
3. deterministic numeric ordering.

The test split is evaluated once using the selected checkpoint and `no_op_bias`.

## 9. Evaluation Outputs

### 9.1 Recommendation Metrics

Output for:

- A0;
- A3;
- Static Fusion;
- RACR-V1.2.

Metrics:

- Recall@10;
- Recall@20;
- NDCG@10;
- NDCG@20;
- four-metric balanced score.

### 9.2 Routing Diagnostics

On route-dev, where action labels are available:

- intervention-user precision;
- intervention-user recall;
- intervention-user F1;
- NO_OP accuracy;
- positive-user candidate Top-1 accuracy;
- overall action accuracy;
- average promotions per user;
- intervention-user rate;
- candidate selection precision.

On test, output only non-label-dependent routing behavior:

- average promotions per user;
- intervention-user rate;
- selected candidate rank/score statistics.

### 9.3 Closed-loop Analysis

Using test labels only for final diagnostic grouping:

- Tail/Mid/Head Hit@20;
- A0-only Hit@20;
- A3-only Hit@20;
- per-group intervention rate;
- per-group selected-candidate count.

This analysis is separate from training and model selection.

## 10. Success Criteria for Sports Seed42

Proceed to the remaining eight dataset/seed combinations only if most of the following hold:

- balanced score is not lower than Static Fusion;
- Recall@10 or NDCG@10 exceeds Static Fusion;
- A0-only Hit@20 is not below Static Fusion;
- A3-only Hit@20 is not below Static Fusion;
- average promotions per user is at most 0.25;
- intervention-user rate is broadly compatible with the approximately 15% Oracle opportunity rate;
- positive-user candidate Top-1 accuracy is materially above random selection.

If RACR-V1.2 does not meet the main recommendation target, perform a diagnostic decomposition before modifying the architecture:

1. user intervention error;
2. candidate ranking error;
3. route-dev/test shift;
4. candidate-feature insufficiency.

## 11. File Structure

Create:

- `racr_v12_core.py`  
  Core data structures, feature processing, padding, model, losses, metrics, and promotion utilities.

- `build_racr_v12_user_lists.py`  
  Generates route-train and route-dev user-list datasets and metadata.

- `formal_racr_v12.py`  
  Trains the model, performs early stopping, selects `no_op_bias`, evaluates baselines and RACR-V1.2, and saves results/checkpoint.

- `racr_v12_closed_loop_analysis.py`  
  Performs Tail/Mid/Head and A0-only/A3-only final analysis.

- `diagnose_racr_v12.py`  
  Reports label balance, intervention detection, candidate Top-1 accuracy, and action confusion.

- `run_racr_v12_sports42.sh`  
  Reproducible Sports seed42 execution pipeline.

- `tests/test_racr_v12.py`  
  Unit tests for action labels, masking, model shapes, weighted loss, NO_OP behavior, promotion behavior, split isolation, and deterministic selection.

Output directories:

- `formal_racr_v12_data/`
- `formal_racr_v12_results/`
- `formal_racr_v12_logs/`
- `formal_racr_v12_closed_loop_results/`
- `formal_racr_v12_closed_loop_logs/`
- `formal_racr_v12_diagnosis_logs/`

## 12. Required Invariants and Tests

The implementation must prove:

1. `NO_OP` reproduces A0 Top-20 exactly.
2. One promoted candidate enters the configured Top-10 boundary.
3. No user receives more than one promotion.
4. Padding never contributes to mean/max pooling.
5. Padded actions cannot be selected.
6. User-list target index is deterministic.
7. Users without positive utility target `NO_OP`.
8. Users with positive utility target the deterministic best candidate.
9. Route-train, route-dev, and test do not leak into each other.
10. Popularity/activity features use only training interactions.
11. Test labels are not consumed by training or bias selection.
12. Fixed seeds reproduce user splits and model initialization.
13. Output JSON contains model parameters, selected bias, split protocol, and all required metrics.
14. Existing V1/V1.1 and baseline files are never overwritten.

## 13. Risks and Mitigations

### Risk: NO_OP dominance

Mitigation:

- square-root intervention-user weighting;
- action-margin loss;
- report intervention precision/recall independently.

### Risk: Candidate list length causes unstable batching

Mitigation:

- candidate lists are capped by `candidate_k=100`;
- use masks and deterministic padding;
- validate max/mean pooling on empty or padded positions.

### Risk: Oracle target is too label-specific

Mitigation:

- treat V1.2 as mechanism validation only;
- use only non-label features at inference;
- proceed to an internal joint-training RACR-V2 only after consistent multi-seed gains.

### Risk: Route-dev overfitting

Mitigation:

- only one scalar bias is searched;
- seven fixed bias values;
- tie-breaking favors fewer interventions;
- no test-guided configuration changes.

## 14. Deliverable Acceptance

The delivery is accepted when:

- all unit tests pass;
- all Python files compile;
- the shell script passes `bash -n`;
- the Sports seed42 pipeline runs from existing project root without modifying baseline files;
- logs expose selected bias, all baseline/RACR metrics, and routing diagnostics;
- closed-loop and diagnosis scripts consume saved files without retraining.
