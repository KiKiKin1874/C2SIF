#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Build an independent long-tail-aware training entrypoint from main.py.
# The original main.py is never modified.

from pathlib import Path
import py_compile
import shutil
import re


SOURCE = Path("main.py")
TARGET = Path("main_tail.py")


def fail(message: str) -> None:
    raise RuntimeError(message)


def main() -> None:
    if not SOURCE.exists():
        fail(f"Cannot find {SOURCE.resolve()}")

    source_text = SOURCE.read_text(encoding="utf-8")

    if TARGET.exists():
        backup = TARGET.with_suffix(".py.bak")
        shutil.copy2(TARGET, backup)
        print(f"Existing {TARGET} backed up to {backup}")

    setup_anchor = "train_edges_data_loader = create_tensors_dataloader(\n"

    if setup_anchor not in source_text:
        fail(
            "Could not find the dataloader anchor in main.py. "
            "No file was modified."
        )

    setup_code = """
# =============================================================================
# Long-tail-aware positive weighting (A4 expert)
# Controlled by environment variables so the original argparse interface
# remains unchanged.
# =============================================================================
TAIL_GAMMA = float(os.environ.get("TAIL_GAMMA", "0.5"))
TAIL_MAX_WEIGHT = float(os.environ.get("TAIL_MAX_WEIGHT", "3.0"))

if TAIL_GAMMA < 0.0:
    raise ValueError("TAIL_GAMMA must be non-negative.")

if TAIL_MAX_WEIGHT < 1.0:
    raise ValueError("TAIL_MAX_WEIGHT must be at least 1.0.")

_tail_train_edges_np = np.asarray(
    train_user_item_edges,
    dtype=np.int64
)

if (
    _tail_train_edges_np.ndim != 2
    or _tail_train_edges_np.shape[1] != 2
):
    raise RuntimeError(
        "Unexpected train_user_item_edges shape: "
        + str(_tail_train_edges_np.shape)
    )

_tail_item_degree_np = np.bincount(
    _tail_train_edges_np[:, 1],
    minlength=num_items
).astype(np.float32)

_tail_active_degree_np = _tail_item_degree_np[
    _tail_item_degree_np > 0
]

if _tail_active_degree_np.size == 0:
    raise RuntimeError("No active training items were found.")

TAIL_REFERENCE_DEGREE = float(
    np.median(_tail_active_degree_np)
)

_tail_raw_weight_np = (
    (TAIL_REFERENCE_DEGREE + 1.0)
    / (_tail_item_degree_np + 1.0)
) ** TAIL_GAMMA

_tail_item_weight_np = np.clip(
    _tail_raw_weight_np,
    1.0,
    TAIL_MAX_WEIGHT
).astype(np.float32)

tail_item_weights = torch.from_numpy(
    _tail_item_weight_np
).to(device)

_tail_edge_weight_np = _tail_item_weight_np[
    _tail_train_edges_np[:, 1]
]

print("=" * 100)
print("A4 long-tail-aware expert")
print("=" * 100)
print("TAIL_GAMMA =", TAIL_GAMMA)
print("TAIL_MAX_WEIGHT =", TAIL_MAX_WEIGHT)
print("TAIL_REFERENCE_DEGREE =", TAIL_REFERENCE_DEGREE)
print(
    "positive-edge weight stats =",
    {
        "min": float(_tail_edge_weight_np.min()),
        "mean": float(_tail_edge_weight_np.mean()),
        "max": float(_tail_edge_weight_np.max()),
        "p50": float(np.percentile(_tail_edge_weight_np, 50)),
        "p90": float(np.percentile(_tail_edge_weight_np, 90)),
        "p99": float(np.percentile(_tail_edge_weight_np, 99)),
    }
)

"""

    patched = source_text.replace(
        setup_anchor,
        setup_code + setup_anchor,
        1,
    )

    loss_pattern = re.compile(
        r'''
            mf_losses\s*=\s*compute_info_bpr_loss\(
                user_h,\s*item_h,\s*batch_edges,\s*
                num_negs=config\.num_negs,\s*
                reduction="none"
            \)\s*
            l2_loss\s*=\s*compute_l2_loss\(\[user_h,\s*item_h\]\)\s*
            loss\s*=\s*mf_losses\.sum\(\)\s*\+\s*
            l2_loss\s*\*\s*config\.l2_coef
        ''',
        re.VERBOSE,
    )

    new_loss_block = (
        '            mf_losses = compute_info_bpr_loss(user_h, item_h, '
        'batch_edges, num_negs=config.num_negs, reduction="none")  \n'
        '\n'
        '            batch_positive_items = batch_edges[:, 1].to(\n'
        '                device=device,\n'
        '                dtype=torch.long\n'
        '            )\n'
        '            batch_tail_weights = tail_item_weights[\n'
        '                batch_positive_items\n'
        '            ]\n'
        '\n'
        '            # Preserve approximately the same total MF-loss scale as\n'
        '            # the original sum while emphasizing tail positives.\n'
        '            weighted_mf_loss = (\n'
        '                mf_losses * batch_tail_weights\n'
        '            ).sum() / batch_tail_weights.mean().detach()\n'
        '\n'
        '            l2_loss = compute_l2_loss([user_h, item_h])  \n'
        '\n'
        '            loss = weighted_mf_loss + l2_loss * config.l2_coef'
    )

    patched, replacement_count = loss_pattern.subn(
        new_loss_block,
        patched,
        count=1,
    )

    if replacement_count != 1:
        fail(
            "Could not uniquely locate the MF-loss block in main.py. "
            "No file was written."
        )

    config_anchor = "combined_config_dict = vars(args)\n"

    if config_anchor not in patched:
        fail(
            "Could not find combined_config_dict anchor in main.py. "
            "No file was written."
        )

    config_code = (
        'combined_config_dict = vars(args)\n'
        'combined_config_dict["tail_gamma"] = TAIL_GAMMA\n'
        'combined_config_dict["tail_max_weight"] = TAIL_MAX_WEIGHT\n'
        'combined_config_dict["tail_reference_degree"] = '
        'TAIL_REFERENCE_DEGREE\n'
    )

    patched = patched.replace(
        config_anchor,
        config_code,
        1,
    )

    TARGET.write_text(patched, encoding="utf-8")
    py_compile.compile(str(TARGET), doraise=True)

    print(f"Created and syntax-checked: {TARGET.resolve()}")
    print(f"Original file kept unchanged: {SOURCE.resolve()}")
    print(
        "Run example:\n"
        "TAIL_GAMMA=0.5 TAIL_MAX_WEIGHT=3.0 "
        "python main_tail.py <the same arguments used for A3>"
    )


if __name__ == "__main__":
    main()
