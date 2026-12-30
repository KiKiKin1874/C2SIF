from pathlib import Path
import json
import math

import numpy as np

from MITRec.load_data import load_data
from MITRec.evaluation.ranking import evaluate_mean_global_metrics


DATASET = "clothing"

A0_PATH = Path(
    "results_fusion/clothing/A0/best_embeddings.npz"
)

A3_PATH = Path(
    "results_fusion/clothing/A3/best_embeddings.npz"
)

OUTPUT_PATH = Path(
    "results_fusion/clothing_score_fusion_search.json"
)

METRICS = [
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
]


def convert_results_to_python(results):
    """保证结果可以正常写入 JSON。"""
    return {
        key: float(value)
        for key, value in results.items()
    }


def evaluate_embeddings(
        user_h,
        item_h,
        user_items_dict,
        mask_user_items_dict):

    results = evaluate_mean_global_metrics(
        user_items_dict,
        mask_user_items_dict,
        user_h,
        item_h,
        k_list=[10, 20],
        metrics=[
            "precision",
            "recall",
            "ndcg",
        ]
    )

    return convert_results_to_python(results)


def fuse_embeddings(
        a0_user,
        a0_item,
        a3_user,
        a3_item,
        alpha):
    """
    拼接后使用普通点积，等价于：

    score =
        (1-alpha) * score_A0
        + alpha * score_A3
    """

    base_scale = math.sqrt(
        1.0 - alpha
    )

    enhanced_scale = math.sqrt(
        alpha
    )

    fused_user = np.concatenate(
        [
            base_scale * a0_user,
            enhanced_scale * a3_user,
        ],
        axis=1
    ).astype(
        np.float32,
        copy=False
    )

    fused_item = np.concatenate(
        [
            base_scale * a0_item,
            enhanced_scale * a3_item,
        ],
        axis=1
    ).astype(
        np.float32,
        copy=False
    )

    return fused_user, fused_item


def relative_changes(
        baseline_results,
        current_results):

    changes = {}

    for metric in METRICS:
        baseline_value = float(
            baseline_results[metric]
        )

        current_value = float(
            current_results[metric]
        )

        changes[metric] = (
            (
                current_value
                - baseline_value
            )
            / baseline_value
            * 100.0
        )

    return changes


# ============================================================
# 文件检查
# ============================================================
for path in [A0_PATH, A3_PATH]:
    if not path.exists():
        raise FileNotFoundError(
            f"缺少表示文件：{path}"
        )


# ============================================================
# 读取数据集划分
# ============================================================
loaded_data = load_data(DATASET)

valid_user_items_dict = loaded_data[5]
valid_mask_user_items_dict = loaded_data[6]

test_user_items_dict = loaded_data[7]
test_mask_user_items_dict = loaded_data[8]


# ============================================================
# 读取 A0 与 A3 表示
# ============================================================
with np.load(A0_PATH) as a0_data:
    a0_user = a0_data["user_h"].astype(
        np.float32,
        copy=False
    )

    a0_item = a0_data["item_h"].astype(
        np.float32,
        copy=False
    )

with np.load(A3_PATH) as a3_data:
    a3_user = a3_data["user_h"].astype(
        np.float32,
        copy=False
    )

    a3_item = a3_data["item_h"].astype(
        np.float32,
        copy=False
    )


print("=" * 108)
print("表示形状检查")
print("=" * 108)
print(
    "A0 user/item:",
    a0_user.shape,
    a0_item.shape
)
print(
    "A3 user/item:",
    a3_user.shape,
    a3_item.shape
)


if a0_user.shape != a3_user.shape:
    raise RuntimeError(
        "A0与A3用户表示形状不一致："
        f"{a0_user.shape} vs {a3_user.shape}"
    )

if a0_item.shape != a3_item.shape:
    raise RuntimeError(
        "A0与A3物品表示形状不一致："
        f"{a0_item.shape} vs {a3_item.shape}"
    )


# ============================================================
# alpha=0 即纯 A0，作为内部公平基准
# ============================================================
baseline_valid_results = evaluate_embeddings(
    a0_user,
    a0_item,
    valid_user_items_dict,
    valid_mask_user_items_dict
)

print("\n" + "=" * 108)
print("Clothing：仅使用验证集搜索 A0/A3 评分融合权重")
print("=" * 108)
print(
    "A0验证集基准：",
    baseline_valid_results
)
print()


# 先以 0.05 为步长搜索。
alpha_values = np.round(
    np.arange(
        0.0,
        1.0001,
        0.05
    ),
    2
)

all_results = []
feasible_results = []


for alpha_value in alpha_values:
    alpha = float(alpha_value)

    fused_user, fused_item = (
        fuse_embeddings(
            a0_user,
            a0_item,
            a3_user,
            a3_item,
            alpha
        )
    )

    valid_results = evaluate_embeddings(
        fused_user,
        fused_item,
        valid_user_items_dict,
        valid_mask_user_items_dict
    )

    changes = relative_changes(
        baseline_valid_results,
        valid_results
    )

    change_values = [
        changes[metric]
        for metric in METRICS
    ]

    average_change = float(
        np.mean(change_values)
    )

    minimum_change = float(
        np.min(change_values)
    )

    positive_count = int(
        sum(
            value > 0
            for value in change_values
        )
    )

    # 验证集最低约束：
    # 至少3项上涨，且任一指标下降不超过0.5%。
    is_feasible = (
        alpha > 0.0
        and positive_count >= 3
        and minimum_change >= -0.5
    )

    record = {
        "alpha": alpha,
        "valid_results": valid_results,
        "relative_changes_percent": changes,
        "average_relative_change_percent": (
            average_change
        ),
        "minimum_relative_change_percent": (
            minimum_change
        ),
        "positive_metric_count": (
            positive_count
        ),
        "is_feasible": bool(
            is_feasible
        ),
    }

    all_results.append(record)

    if is_feasible:
        feasible_results.append(
            record
        )

    print(
        f"alpha={alpha:.2f} | "
        f"avg={average_change:+.3f}% | "
        f"worst={minimum_change:+.3f}% | "
        f"positive={positive_count}/4 | "
        f"R10={valid_results['recall@10']:.8f} | "
        f"R20={valid_results['recall@20']:.8f} | "
        f"N10={valid_results['ndcg@10']:.8f} | "
        f"N20={valid_results['ndcg@20']:.8f}"
    )


output = {
    "dataset": DATASET,
    "baseline_valid_results": (
        baseline_valid_results
    ),
    "all_validation_results": (
        all_results
    ),
}


# ============================================================
# 根据验证集选择 alpha
# ============================================================
if not feasible_results:
    print("\n" + "=" * 108)
    print(
        "没有任何非零 alpha 同时满足："
    )
    print(
        "1. 四个指标中至少3项提升；"
    )
    print(
        "2. 最差指标下降不超过0.5%。"
    )
    print(
        "结论：A0与A3没有表现出足够的有效互补性。"
    )
    print("=" * 108)

    output["status"] = "rejected"
    output["reason"] = (
        "No non-zero alpha satisfies "
        "the validation constraints."
    )

else:
    best_record = max(
        feasible_results,
        key=lambda row: (
            row[
                "average_relative_change_percent"
            ],
            row[
                "positive_metric_count"
            ],
            row[
                "minimum_relative_change_percent"
            ],
        )
    )

    best_alpha = float(
        best_record["alpha"]
    )

    print("\n" + "=" * 108)
    print("验证集约束通过")
    print(
        "最佳 alpha =",
        best_alpha
    )
    print(
        "四指标平均相对提升 =",
        f"{best_record['average_relative_change_percent']:+.3f}%"
    )
    print(
        "最差单项变化 =",
        f"{best_record['minimum_relative_change_percent']:+.3f}%"
    )
    print(
        "提升指标数量 =",
        f"{best_record['positive_metric_count']}/4"
    )
    print(
        "最佳验证结果 =",
        best_record["valid_results"]
    )
    print("=" * 108)

    # alpha完全由验证集确定，之后测试集只评价一次。
    fused_user, fused_item = (
        fuse_embeddings(
            a0_user,
            a0_item,
            a3_user,
            a3_item,
            best_alpha
        )
    )

    test_results = evaluate_embeddings(
        fused_user,
        fused_item,
        test_user_items_dict,
        test_mask_user_items_dict
    )

    print(
        "冻结 alpha 后的测试结果 =",
        test_results
    )

    output["status"] = "accepted"
    output["selected_alpha"] = (
        best_alpha
    )
    output[
        "selected_validation_record"
    ] = best_record
    output[
        "test_results_at_selected_alpha"
    ] = test_results


OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_PATH.write_text(
    json.dumps(
        output,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print(
    "\n搜索结果保存至：",
    OUTPUT_PATH
)
