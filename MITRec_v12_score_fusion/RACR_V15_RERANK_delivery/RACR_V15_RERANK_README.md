# RACR-V1.5 Top-10 Residual Reranker

This package keeps the validated RACR-V1.4R ranker frozen and learns only a
second-stage residual reranker inside its Top-10 shortlist.

## Fixed stage-one checkpoint

The default path is:

`formal_racr_v14_rank_pair05_list05_results/sports/seed42/racr_v14_rank_model.pt`

This must be the V1.4R run with:

- BCE weight: 1.0
- Pairwise weight: 0.5
- Listwise weight: 0.5
- Top-10 dev coverage: about 24.41%

## What this experiment does

- loads route-train and route-dev only;
- freezes the complete V1.4R model;
- extracts its Top-10 candidates;
- trains a zero-initialized residual reranker on covered positive users;
- evaluates conditional Top-10 reranking and end-to-end Rank metrics.

It does **not** train Gate, access test embeddings, select a Gate threshold, or
run closed-loop evaluation.

## Commands

```bash
python -m pytest -q tests/test_racr_v15_rerank.py
bash run_racr_v15_sports42.sh smoke
bash run_racr_v15_sports42.sh formal
```

Key output:

```bash
grep -E \
"V15_RERANK_EPOCH|V15_DEV_SHORTLIST_DIAGNOSTICS|V14_STAGE1_BASELINE|V15_RERANK_BEST_CHECKPOINT|V15_RERANK_FINAL|V15_MINUS_V14|V15_RERANK_ACCEPTANCE|RESULT_SAVED|MODEL_SAVED" \
smoke_racr_v15_rerank_logs/sports/seed42_racr_v15_rerank.log
```

## Acceptance targets

- end-to-end candidate Top-1 >= 5%
- end-to-end MRR >= 0.12
- conditional Top-1 among covered Top-10 users >= 20%
- Top-10 coverage exactly preserved
