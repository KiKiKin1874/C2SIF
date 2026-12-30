# RACR-V1 Quick Start

Copy the following files into `/root/MITRec_v12_score_fusion/` while preserving the `tests/` directory:

- `formal_racr_v1.py`
- `racr_v1_closed_loop_analysis.py`
- `run_racr_v1_sports42.sh`
- `tests/conftest.py`
- `tests/test_racr_v1.py`

## 1. Verify

```bash
cd /root/MITRec_v12_score_fusion
python -m py_compile formal_racr_v1.py racr_v1_closed_loop_analysis.py
bash -n run_racr_v1_sports42.sh
pytest -q tests/test_racr_v1.py
```

## 2. Run Sports seed42

```bash
bash run_racr_v1_sports42.sh
```

## 3. Extract the main result

```bash
grep -E "SELECTED_GAMMA|SELECTED_TAU|A0 =|A3 =|StaticFusion =|RACR =|RACR_ROUTE_MEAN|RACR_INTERVENTION_MEAN|RESULT_SAVED|MODEL_SAVED" \
  formal_racr_v1_logs/sports/seed42_racr_v1.log
```

## 4. Run closed-loop analysis

```bash
mkdir -p formal_racr_v1_closed_loop_logs/sports
python racr_v1_closed_loop_analysis.py \
  --dataset sports \
  --seed 42 \
  --a0_path formal_results/sports/seed42/A0/best_embeddings.npz \
  --a3_path formal_results/sports/seed42/A3/best_embeddings.npz \
  --model_path formal_racr_v1_results/sports/seed42/racr_v1_model.pt \
  --result_json formal_racr_v1_results/sports/seed42/racr_v1_results.json \
  --output_dir formal_racr_v1_closed_loop_results \
  --eval_batch_size 8 \
  2>&1 | tee formal_racr_v1_closed_loop_logs/sports/seed42_closed_loop.log
```

## 5. Extract closed-loop results

```bash
grep -E "group_tail =|group_mid =|group_head =|hittype_a0_only_hit =|hittype_a3_only_hit =|RESULT_SAVED" \
  formal_racr_v1_closed_loop_logs/sports/seed42_closed_loop.log
```
