import json
import statistics
from pathlib import Path

datasets = ["sports", "clothing", "baby"]
seeds = [42, 2024, 999]
metrics = ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]

records = []

for dataset in datasets:
    for seed in seeds:
        path = Path(
            f"formal_dynamic_gate_v3_results/"
            f"{dataset}/seed{seed}/calibrated_gate_v3_results.json"
        )

        if not path.exists():
            print("MISSING:", path)
            continue

        data = json.loads(path.read_text(encoding="utf-8"))
        records.append((dataset, seed, data))

print("=" * 120)
print("STATIC DUAL-EXPERT FUSION RESULT SUMMARY")
print("=" * 120)
print(f"Loaded experiments: {len(records)}/9")

print("\n[1] PER-SEED RESULTS")
print("-" * 120)

for dataset, seed, data in records:
    print(f"\nDATASET = {dataset} | SEED = {seed}")

    a0 = data["test_results"]["A0"]
    static = data["test_results"]["Fixed_0.5"]
    gate = data["test_results"]["CalibratedGateV3"]

    print(
        f"A0                  "
        f"R10={a0['recall@10']:.6f}  "
        f"R20={a0['recall@20']:.6f}  "
        f"N10={a0['ndcg@10']:.6f}  "
        f"N20={a0['ndcg@20']:.6f}"
    )

    print(
        f"Static Fusion       "
        f"R10={static['recall@10']:.6f}  "
        f"R20={static['recall@20']:.6f}  "
        f"N10={static['ndcg@10']:.6f}  "
        f"N20={static['ndcg@20']:.6f}"
    )

    print(
        f"CAGate              "
        f"R10={gate['recall@10']:.6f}  "
        f"R20={gate['recall@20']:.6f}  "
        f"N10={gate['ndcg@10']:.6f}  "
        f"N20={gate['ndcg@20']:.6f}"
    )

    print("CAGate_vs_Static:")
    print(json.dumps(
        data["comparisons"]["CalibratedGateV3_vs_Fixed_0.5"],
        ensure_ascii=False,
        indent=2
    ))

print("\n[2] DATASET MEAN ± STD")
print("-" * 120)

for dataset in datasets:
    subset = [
        data for d, s, data in records
        if d == dataset
    ]

    if not subset:
        continue

    print(f"\nDATASET = {dataset.upper()}")

    for method_key, method_name in [
        ("A0", "A0"),
        ("Fixed_0.5", "Static Fusion"),
        ("CalibratedGateV3", "CAGate"),
    ]:
        print(f"\n{method_name}")
        for metric in metrics:
            values = [
                data["test_results"][method_key][metric]
                for data in subset
            ]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            print(f"  {metric:<10} {mean:.6f} ± {std:.6f}")

    vs_static = [
        data["comparisons"]["CalibratedGateV3_vs_Fixed_0.5"]["average_percent"]
        for data in subset
    ]

    print(
        f"\nCAGate_vs_Static average: "
        f"{statistics.mean(vs_static):.4f}% ± "
        f"{statistics.stdev(vs_static) if len(vs_static) > 1 else 0.0:.4f}%"
    )

print("\n[3] OVERALL")
print("-" * 120)

all_vs_static = [
    data["comparisons"]["CalibratedGateV3_vs_Fixed_0.5"]["average_percent"]
    for d, s, data in records
]

print(
    f"CAGate_vs_Static overall: "
    f"{statistics.mean(all_vs_static):.4f}% ± "
    f"{statistics.stdev(all_vs_static) if len(all_vs_static) > 1 else 0.0:.4f}%"
)

win = 0
total = 0

for dataset, seed, data in records:
    comp = data["comparisons"]["CalibratedGateV3_vs_Fixed_0.5"]
    for metric, value in comp["changes_percent"].items():
        total += 1
        if value > 0:
            win += 1

print(f"Positive metrics vs Static Fusion: {win}/{total}")

print("\n[4] PAPER TABLE")
print("-" * 120)

for dataset in datasets:
    subset = [
        data for d, s, data in records
        if d == dataset
    ]

    if not subset:
        continue

    print(f"\n{dataset.upper()}")
    print(
        f"{'Method':<18}"
        f"{'Recall@10':>20}"
        f"{'Recall@20':>20}"
        f"{'NDCG@10':>20}"
        f"{'NDCG@20':>20}"
    )

    for method_key, method_name in [
        ("A0", "MITRec/A0"),
        ("Fixed_0.5", "Static Fusion"),
        ("CalibratedGateV3", "CAGate"),
    ]:
        row = f"{method_name:<18}"

        for metric in metrics:
            values = [
                data["test_results"][method_key][metric]
                for data in subset
            ]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            row += f"{mean:.6f}±{std:.6f}".rjust(20)

        print(row)
