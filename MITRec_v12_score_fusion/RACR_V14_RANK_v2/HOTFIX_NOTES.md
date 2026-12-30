# RACR-V1.4-Rank NaN Hotfix

## Root cause

`_forward_rank_logits()` intentionally assigns `-inf` to padded candidates.
The candidate BCE originally evaluated all positions before applying the mask.
In PyTorch, `binary_cross_entropy_with_logits(-inf, 0)` can produce `NaN`, and
multiplying by a zero mask afterwards cannot remove that NaN.

## Fix

- Replace padded logits with finite zero values before BCE evaluation.
- Continue excluding padding through the existing candidate mask.
- Raise `FloatingPointError` immediately if any valid candidate logit or any
  train/dev loss component is non-finite.
- Add a regression test using `-inf` padding logits.

## Required rerun

Delete the previous smoke outputs and rerun from a fresh model. Results from the
NaN run are invalid for model comparison.
