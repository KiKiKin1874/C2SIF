# KD and Query-Transform Latency Implementation Plan

## Goal

Add a direct, same-dimension sampled score-distillation baseline and measure
C²SIF latency with the online query projection included.

## Deliverables

1. Validation-selected and pre-test-frozen KD checkpoints.
2. One untouched KD final-test artifact.
3. Query projection-only, projection+Faiss, and concat+projection+Faiss
   latency for FP32 and SQ8.
4. A dense Fixed Dual/Exact/C²SIF reference under one implementation.
5. Immutable JSON outputs with source and checkpoint hashes.

## Safety constraints

- KD training does not use recommendation labels.
- Validation targets select only between two locked KD objectives.
- Test targets remain untouched until a manifest is frozen.
- No overwrite is allowed in formal runs.
- Query latency uses no labels or recommendation targets.
- Search-only and projection-inclusive scopes remain separately labeled.
