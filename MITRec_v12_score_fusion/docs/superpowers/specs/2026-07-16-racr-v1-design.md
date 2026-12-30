# RACR-V1 Design Specification

## Goal

Build a frozen-embedding validation prototype for Risk-Aware Asymmetric Complementary Routing (RACR-V1). A0 is the stable backbone. A3 may only add a bounded positive score residual on the union of A0/A3 Top-100 candidates. The router is trained on an 80/20 split of validation users and the test set is evaluated exactly once.

## Method

For each user, standardize A0 and A3 item scores to `z0` and `z3`. Define the routeable candidate set as `TopK(A0) ∪ TopK(A3)` with `K=100`. Define a bounded positive residual:

`positive_residual = clip(max(z3 - z0, 0), 0, tau)`.

The final score is:

`racr_score = z0 + gamma * route_probability * positive_residual`.

Outside the candidate union, `route_probability=0`, so the final score is exactly `z0`.

## Router

The router is a two-hidden-layer MLP: `input_dim -> 64 -> 32 -> 1`, with ReLU and dropout 0.10. Its sigmoid output is initialized to approximately 0.10 by zeroing the final-layer weight and setting its bias to `logit(0.10)`.

Features are computed only from inference-time information: standardized expert scores, positive residual, absolute score difference, rank percentiles and rank difference, Top-100 membership flags, A0-only/A3-only/both flags, A0 confidence, training-derived user activity, training-derived item popularity, and Tail/Mid/Head flags.

## Training objective

For validation route-train positive/negative pairs:

- Pairwise rank loss on RACR scores.
- Benefit supervision: open the route when A3 ranks the positive item better than A0 and close it when A0 ranks the positive item at least as well.
- Backbone protection: when A0 has a positive pairwise margin, penalize any RACR margin below the A0 margin.
- Sparse intervention: penalize mean route probability above 0.15.

Default weights: benefit `1.0`, protection `2.0`, sparse `1.0`.

## Selection protocol

- A0/A3 embeddings remain fixed.
- Validation users are split deterministically by experiment seed: 80% route-train, 20% route-dev.
- Early stopping uses route-dev training objective.
- `gamma ∈ {0.25, 0.50, 0.75, 1.00}` and `tau ∈ {0.25, 0.50, 0.75, 1.00}` are selected on route-dev using the geometric mean of Recall@10, Recall@20, NDCG@10, and NDCG@20.
- Exact ties prefer lower intervention rate, then smaller gamma, then smaller tau.
- Test is evaluated exactly once after selection.

## Deliverables

- `formal_racr_v1.py`: training, selection, test evaluation, persistence.
- `racr_v1_closed_loop_analysis.py`: Tail/Mid/Head, A0-only/A3-only behavior and intervention analysis.
- `run_racr_v1_sports42.sh`: first-stage AutoDL command.
- `tests/test_racr_v1.py`: deterministic unit tests for method invariants.

## Acceptance criteria for Sports seed42

- Balanced four-metric score is not lower than Static Fusion.
- Recall@20 or NDCG@20 exceeds Static Fusion.
- A3-only Hit@20 improvement remains positive.
- A0-only Hit@20 loss is no worse than -0.5 percentage points.
- Head Hit@20 loss is no worse than -0.1 percentage points.
- Tail or Mid Hit@20 improves.
- Mean route probability over routeable candidates is at most 0.20.
