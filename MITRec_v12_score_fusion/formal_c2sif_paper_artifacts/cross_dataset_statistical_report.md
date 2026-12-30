# C²SIF Cross-Dataset Statistical Report

## Frozen protocol audit

- Dimensions were selected on validation data only.
- Frozen dimensions: Sports 288/384D, Baby 320/512D, Clothing 384/512D.
- Final-test evaluation used no dimension scan, training, adapter, or hyperparameter search.
- Latency measurements used no labels or test targets and excluded factorization and transfer time.

## Main quality–efficiency result

All three datasets retained at least **99.5%** of the exact-fusion Balanced score on the frozen test evaluation. The minimum retention was **99.5032%**, the macro-average retention was **99.6381%**, and the macro-average item-index storage reduction was **29.17%**.

| dataset   |   selected_dimension |   exact_dimension |   test_balanced_retention |   storage_reduction |   score_error_reduction_vs_pca |   top20_overlap_gain_vs_pca |   cpu1024_speedup_vs_dual |   cpu1024_speedup_vs_exact |   cuda1024_speedup_vs_dual |   cuda1024_speedup_vs_exact |
|:----------|---------------------:|------------------:|--------------------------:|--------------------:|-------------------------------:|----------------------------:|--------------------------:|---------------------------:|---------------------------:|----------------------------:|
| Sports    |                  288 |               384 |                  0.995486 |            0.250000 |                       0.131694 |                    0.002897 |                  3.465668 |                   1.092167 |                   2.004110 |                    1.132176 |
| Baby      |                  320 |               512 |                  0.998625 |            0.375000 |                       0.287652 |                    0.006380 |                  1.646656 |                   1.344564 |                   1.817341 |                    1.247272 |
| Clothing  |                  384 |               512 |                  0.995032 |            0.250000 |                       0.157122 |                    0.003158 |                  3.076007 |                   1.131453 |                   1.795939 |                    1.125599 |

## Same-budget Score-Optimal vs Item-PCA

Balanced accuracy was statistically comparable rather than consistently higher: Score-Optimal won 4/9 paired dataset-seed blocks, with mean difference 0.0000038068, exact two-sided sign-test p=1.000000, and Wilcoxon p=1.000000.

Score fidelity was consistently better: Score-Optimal reduced row-centered score error in 9/9 paired blocks. The exact two-sided sign-test p-value was 0.003906; the bootstrap 95% CI for the mean absolute error reduction was [0.00534571, 0.00980173].

Top-20 ranking fidelity was also consistently better in 9/9 paired blocks, with exact two-sided sign-test p=0.003906 and mean overlap gain 0.4145 percentage points.

## Retrieval efficiency

At batch size 1024, C²SIF achieved **1.65×–3.47×** speedup over Fixed Dual and **1.09×–1.34×** over the exact single-index representation across the available CPU and CUDA measurements.

The Baby CPU batch-1 result is a deliberate caveat: 320D C²SIF was effectively tied with 512D Exact Single (0.9946×), so the paper should not claim universal wall-clock acceleration at every batch size.

## Interpretation for the paper

1. The exact concatenated single-index representation is mathematically equivalent to fixed 0.5/0.5 dual scoring.
2. Validation-selected Score-Optimal compression preserved the frozen test quality floor on all three datasets while reducing index size.
3. Item-PCA is the strongest quality baseline. Score-Optimal should be described as quality-comparable to Item-PCA, not universally more accurate.
4. The method's consistent advantage is fidelity to the original fusion score matrix and Top-20 ranking, matching its optimization objective.
5. Random projection score-error magnitudes are retained as reported but are not used for the strongest fidelity claim; the primary fidelity comparison is Score-Optimal versus Item-PCA.
6. The Sports user adapter is excluded from the core method because it did not improve final-test generalization.

## Artifact hashes

- `formal_c2sif_final_results/sports/c2sif_three_seed_final_test.json`: `40aa5634067cdacc12bed8df209a34c112b0015e0b438bd75de29621bb7cba50`
- `formal_c2sif_ablation_results/sports/c2sif_core_ablation_test_v2.json`: `2a17ec49baff66792801c34533b8179f6a6cd5e65a9229eb30e7ee8c0ac792d3`
- `formal_c2sif_pareto_results/sports/c2sif_dimension_quality_pareto_validation.json`: `f01ecf9c8a7b721d42dfae4f27967c89d39c3c320f60df24cb0126c2fd370cbf`
- `formal_c2sif_pareto_results/sports/c2sif_dimension_latency_pareto.json`: `09ff5b15c85fe9be829bc32d71c3046a5063693fd96c7574172a8befb1a61272`
- `formal_c2sif_efficiency_results/sports/c2sif_cpu_stability.json`: `adda750293a06440fe67904494f3cdf8e79ecd23bdbcdccad77fa90c995d2185`
- `formal_c2sif_cross_dataset_results/baby_clothing_frozen_final_test.json`: `fced3499340ef7f2b34e45161d24ad96c7516b3c3a7c5f78b751a10530e42c34`
- `formal_c2sif_cross_dataset_results/baby_clothing_same_budget_ablation.json`: `3517a3086b5919d4bd5434c79feda7d40d586b115996cf7ac5161ed4a79734ac`
- `formal_c2sif_pareto_results/baby/c2sif_dynamic_dimension_quality_pareto_validation.json`: `1eda95e17573d2d7e6d81b306e3ffc55d8ce7e61b4660be8d14f527c26505da5`
- `formal_c2sif_pareto_results/baby/c2sif_frozen_dimension_latency.json`: `2e3686600293297a6cf2b7f5b051693870ad5f0a04752e579bc3a2d7b2b16f8e`
- `formal_c2sif_pareto_results/clothing/c2sif_dynamic_dimension_quality_pareto_validation.json`: `35057ce37c513004553a441283837d9263db5966bb9fc94600550d0ff90ed5d6`
- `formal_c2sif_pareto_results/clothing/c2sif_frozen_dimension_latency.json`: `92e5a1710883783f31afe6b5984ac6b9793584af291d56f0af6885d4f56ca5f8`
- `formal_c2sif_cross_dataset_results/frozen_dimensions_before_final_test.json`: `c7e0f4a709aef6c4b29b3b0e8a73dbbaeb6d6d950fce19c59e3f9f1bfec49000`
