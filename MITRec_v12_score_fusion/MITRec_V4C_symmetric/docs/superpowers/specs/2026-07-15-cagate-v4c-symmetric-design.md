# CAGate-V4C Symmetric Direction Design

## Goal

Repair the asymmetric behavior found in V4B while retaining its A3-side complementary gains and its existing leakage-safe evaluation protocol.

## Architecture

V4C is implemented as a drop-in training wrapper around `formal_dynamic_gate_fusion_v4_complementary.py`. The wrapper monkey-patches only `train_residual_gate`; all feature construction, pair sampling, validation split, gamma selection, test evaluation, and checkpoint formats remain controlled by the existing V4B module.

## Loss

The total objective is:

`rank_loss + alpha_reg * anchor_loss + preference_beta * preference_loss + direction_beta * direction_loss`.

The new direction loss separately averages A0-side and A3-side positive samples:

- A0-side: `relu(alpha - 0.40)`;
- A3-side: `relu(0.60 - alpha)`;
- default side weights: `0.50 / 0.50`;
- default direction weight: `0.10`.

Neutral targets (`target == 0.5`) are ignored by the new term. Empty masks return differentiable zero values.

## Compatibility

The wrapper supports the current base filename and two likely V4B aliases. The generated checkpoint remains a state-dict checkpoint compatible with the existing closed-loop analysis loader.

## Execution

A runner recovers the exact A0/A3 embedding paths from prior V4B closed-loop logs, then executes one smoke run or all nine formal dataset-seed combinations. Results are written to V4C-specific directories to avoid overwriting V4B.

## Success criteria

- A0-only direction correctness at least 6/9;
- A3-only direction correctness at least 8/9;
- mean A0-only Hit@20 degradation no worse than -1 percentage point;
- preserve positive A3-only behavior where possible;
- reduce Head degradation.
