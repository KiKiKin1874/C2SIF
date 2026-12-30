# RACR-V1.1 Design Specification

## Goal

Validate whether counterfactual intervention utility can recover A3-only candidates without broadly damaging the stable A0 Top-K ranking.

## Positioning

A0 is the protected backbone. A3 is only a supplementary candidate source. The primary contribution is not the existence of two experts, but the estimation and control of candidate-level intervention utility.

## Candidate space

For each user, RACR-V1.1 considers only:

`Top100(A3) - Top20(A0)`

A0 Top-20 items are never directly routed or rescored.

## Counterfactual labels

Validation users are deterministically split into route-train and route-dev before any labels are generated. For each candidate and promotion boundary K in {10, 20}, the label generator compares the A0 ranking metrics before and after inserting the candidate immediately before the K-th boundary. The arithmetic mean change over Recall@10, Recall@20, NDCG@10, and NDCG@20 defines utility.

- Positive utility: benefit label.
- Negative utility: harm label.
- Zero utility: neutral.

All non-neutral examples are retained. Neutral examples are bounded per user and K to control memory and class imbalance.

## Utility router

A shared MLP produces two logits:

- probability of benefit;
- probability of harm.

Training uses weighted binary cross entropy for both heads plus an exclusivity penalty that discourages both probabilities from being high simultaneously. Feature normalization is fitted only on route-train.

## Inference and selection

Net utility is:

`q = p_benefit - lambda * p_harm`

Candidates above a route-dev-selected threshold are sorted by q. At most B candidates are inserted immediately before the selected Top-K boundary. The grid searches K, B, threshold, and lambda only on route-dev. Test is evaluated once.

## Leakage controls

- A0/A3 are fixed before routing.
- Train-derived interaction degrees define popularity and activity.
- Route-train targets generate training labels.
- Route-dev targets select the routing configuration.
- Test targets are used only for final evaluation and post-hoc closed-loop analysis.

## Success criteria

The Sports seed42 pilot should retain or improve Static Fusion's balanced score, preserve A0-only performance, recover A3-only candidates, limit Head loss, and keep average promotions no greater than three per user.
