import json
import statistics
from pathlib import Path

datasets = ["sports", "clothing", "baby"]
seeds = [42, 2024, 999]

methods = ["A0", "A3", "Fixed_0.5", "CalibratedGateV3"]
metrics = ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]

records = []

for dataset in datasets:
    for seed in seeds:
        path = Path(
            f"formal_dynamic_gate_v3_results/"
            f"{dataset}/seed{seed}/calibrated_gate_v3_results.json"
        )

        if not path.exists():
            print(f"MISSING: {path}")
            continue

        data = json.loads(path.read_text(encoding="utf-8"))
        records.append((dataset, seed, data))

print("=" * 140)
print("CALIBRATED DYNAMIC GATE V3 RESULT SUMMARY")
print("=" * 140)
print(f"Loaded experiments: {len(records)}/9")

print("\n[1] PER-SEED RESULTS")
print("-" * 140)

for dataset, seed, data in records:
    print(f"\nDATASET = {dataset} | SEED = {seed}")
    print(f"SELECTED_GAMMA = {data.get('selected_gamma')}")

    for method in methods:
        r = data["test_results"][method]
        print(
            f"{method:<18}"
            f"R10={r['recall@10']:.6f}  "
            f"R20={r['recall@20']:.6f}  "
            f"N10={r['ndcg@10']:.6f}  "
            f"N20={r['ndcg@20']:.6f}"
        )

    print("\nCalibratedGateV3_vs_A0:")
    print(json.dumps(
        data["comparisons"]["CalibratedGateV3_vs_A0"],
        ensure_ascii=False,
        indent=2
    ))

    print("CalibratedGateV3_vs_Fixed_0.5:")
    print(json.dumps(
        data["comparisons"]["CalibratedGateV3_vs_Fixed_0.5"],
        ensure_ascii=False,
        indent=2
    ))

    print(
        "alpha_mean =",
        data["test_results"].get("calibrated_gate_v3_alpha_mean_all_scored_items")
    )
    print(
        "alpha_std =",
        data["test_results"].get("calibrated_gate_v3_alpha_std_all_scored_items")
    )

print("\n[2] DATASET MEAN ± STD")
print("-" * 140)

for dataset in datasets:
    subset = [
        data for d, s, data in records
        if d == dataset
    ]

    if not subset:
        continue

    print(f"\nDATASET = {dataset.upper()}")

    for method in methods:
        print(f"\n{method}")
        for metric in metrics:
            values = [
                data["test_results"][method][metric]
                for data in subset
            ]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            print(f"  {metric:<10} {mean:.6f} ± {std:.6f}")

    vs_a0 = [
        data["comparisons"]["CalibratedGateV3_vs_A0"]["average_percent"]
        for data in subset
    ]

    vs_fixed = [
        data["comparisons"]["CalibratedGateV3_vs_Fixed_0.5"]["average_percent"]
        for data in subset
    ]

    print(
        f"\nCalibratedGateV3_vs_A0 average: "
        f"{statistics.mean(vs_a0):.4f}% ± "
        f"{statistics.stdev(vs_a0) if len(vs_a0) > 1 else 0.0:.4f}%"
    )

    print(
        f"CalibratedGateV3_vs_Fixed average: "
        f"{statistics.mean(vs_fixed):.4f}% ± "
        f"{statistics.stdev(vs_fixed) if len(vs_fixed) > 1 else 0.0:.4f}%"
    )

print("\n[3] OVERALL IMPROVEMENT")
print("-" * 140)

all_vs_a0 = [
    data["comparisons"]["CalibratedGateV3_vs_A0"]["average_percent"]
    for d, s, data in records
]

all_vs_fixed = [
    data["comparisons"]["CalibratedGateV3_vs_Fixed_0.5"]["average_percent"]
    for d, s, data in records
]

if all_vs_a0:
    print(
        f"CalibratedGateV3_vs_A0 overall: "
        f"{statistics.mean(all_vs_a0):.4f}% ± "
        f"{statistics.stdev(all_vs_a0) if len(all_vs_a0) > 1 else 0.0:.4f}%"
    )

if all_vs_fixed:
    print(
        f"CalibratedGateV3_vs_Fixed overall: "
        f"{statistics.mean(all_vs_fixed):.4f}% ± "
        f"{statistics.stdev(all_vs_fixed) if len(all_vs_fixed) > 1 else 0.0:.4f}%"
    )

print("\n[4] WIN COUNT VS FIXED")
print("-" * 140)

win = 0
tie_or_win = 0
total = 0

for dataset, seed, data in records:
    comp = data["comparisons"]["CalibratedGateV3_vs_Fixed_0.5"]

    for metric, value in comp["changes_percent"].items():
        total += 1

        if value > 0:
            win += 1

        if value >= -0.05:
            tie_or_win += 1

print(f"Positive metrics vs Fixed: {win}/{total}")
print(f"Tie-or-win metrics vs Fixed, threshold -0.05%: {tie_or_win}/{total}")

print("\n[5] SELECTED GAMMA")
print("-" * 140)

for dataset, seed, data in records:
    print(
        f"{dataset:<10} seed{seed:<5} "
        f"gamma={data.get('selected_gamma')}"
    )

print("\n[6] PAPER TABLE: MEAN ± STD")
print("-" * 140)

for dataset in datasets:
    subset = [
        data for d, s, data in records
        if d == dataset
    ]

    if not subset:
        continue

    print(f"\n{dataset.upper()}")

    header = (
        f"{'Method':<18}"
        f"{'Recall@10':>20}"
        f"{'Recall@20':>20}"
        f"{'NDCG@10':>20}"
        f"{'NDCG@20':>20}"
    )
    print(header)

    for method in methods:
        row = f"{method:<18}"

        for metric in metrics:
            values = [
                data["test_results"][method][metric]
                for data in subset
            ]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            row += f"{mean:.6f}±{std:.6f}".rjust(20)

        print(row)
