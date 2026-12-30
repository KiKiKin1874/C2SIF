#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Safely create main_tail.py from the current main.py.

The original main.py is never modified. The script:
1. Inserts training-set item-frequency weights.
2. Replaces only the original unweighted MF-loss block.
3. Adds tail hyperparameters to the saved configuration.
4. Compiles a temporary file before replacing main_tail.py.
"""

from pathlib import Path
import py_compile
import shutil


SOURCE = Path("main.py")
TARGET = Path("main_tail.py")
TEMP_TARGET = Path("main_tail.__tmp__.py")


def fail(message: str) -> None:
    raise RuntimeError(message)


def leading_whitespace(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def find_unique_line(lines, text: str) -> int:
    matches = [
        index
        for index, line in enumerate(lines)
        if text in line
    ]

    if len(matches) != 1:
        fail(
            "Expected exactly one line containing {!r}, but found {}."
            .format(text, len(matches))
        )

    return matches[0]


def build_patched_text(source_text: str) -> str:
    # -------------------------------------------------------------------------
    # 1. Insert long-tail statistics immediately before the train dataloader.
    # -------------------------------------------------------------------------
    setup_anchor = "train_edges_data_loader = create_tensors_dataloader(\n"

    if source_text.count(setup_anchor) != 1:
        fail(
            "Could not uniquely locate train_edges_data_loader in main.py. "
            "No file was changed."
        )

    setup_code = """
# =============================================================================
# Long-tail-aware positive weighting (A4 expert)
# Environment variables:
#   TAIL_GAMMA       default 0.5
#   TAIL_MAX_WEIGHT  default 3.0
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

    patched_text = source_text.replace(
        setup_anchor,
        setup_code + setup_anchor,
        1,
    )

    # -------------------------------------------------------------------------
    # 2. Replace the original MF-loss block line by line.
    # -------------------------------------------------------------------------
    lines = patched_text.splitlines(keepends=True)

    mf_index = find_unique_line(
        lines,
        'mf_losses = compute_info_bpr_loss(',
    )

    l2_candidates = [
        index
        for index in range(mf_index + 1, min(mf_index + 12, len(lines)))
        if "l2_loss = compute_l2_loss([user_h, item_h])" in lines[index]
    ]

    loss_candidates = [
        index
        for index in range(mf_index + 1, min(mf_index + 16, len(lines)))
        if "loss = mf_losses.sum() + l2_loss * config.l2_coef" in lines[index]
    ]

    if len(l2_candidates) != 1 or len(loss_candidates) != 1:
        fail(
            "Could not uniquely locate the original l2/loss lines near "
            "compute_info_bpr_loss. No file was changed."
        )

    l2_index = l2_candidates[0]
    loss_index = loss_candidates[0]

    if not (mf_index < l2_index < loss_index):
        fail("Unexpected MF-loss line order. No file was changed.")

    indent = leading_whitespace(lines[mf_index])
    inner = indent + "    "

    replacement_lines = [
        indent
        + 'mf_losses = compute_info_bpr_loss('
        + 'user_h, item_h, batch_edges, '
        + 'num_negs=config.num_negs, reduction="none")\n',
        "\n",
        indent + "batch_positive_items = batch_edges[:, 1].to(\n",
        inner + "device=device,\n",
        inner + "dtype=torch.long\n",
        indent + ")\n",
        indent + "batch_tail_weights = tail_item_weights[\n",
        inner + "batch_positive_items\n",
        indent + "]\n",
        "\n",
        indent + "# Preserve the original total MF-loss scale while\n",
        indent + "# emphasizing positive interactions with tail items.\n",
        indent + "weighted_mf_loss = (\n",
        inner + "mf_losses * batch_tail_weights\n",
        indent + ").sum() / batch_tail_weights.mean().detach()\n",
        "\n",
        indent + "l2_loss = compute_l2_loss([user_h, item_h])\n",
        "\n",
        indent
        + "loss = weighted_mf_loss + l2_loss * config.l2_coef\n",
    ]

    lines[mf_index : loss_index + 1] = replacement_lines
    patched_text = "".join(lines)

    # -------------------------------------------------------------------------
    # 3. Save tail settings alongside the normal run configuration.
    # -------------------------------------------------------------------------
    config_lines = patched_text.splitlines(keepends=True)
    config_index = find_unique_line(
        config_lines,
        "combined_config_dict = vars(args)",
    )
    config_indent = leading_whitespace(config_lines[config_index])

    config_lines[config_index : config_index + 1] = [
        config_indent + "combined_config_dict = vars(args)\n",
        config_indent
        + 'combined_config_dict["tail_gamma"] = TAIL_GAMMA\n',
        config_indent
        + 'combined_config_dict["tail_max_weight"] = TAIL_MAX_WEIGHT\n',
        config_indent
        + 'combined_config_dict["tail_reference_degree"] = '
        + "TAIL_REFERENCE_DEGREE\n",
    ]

    return "".join(config_lines)


def main() -> None:
    if not SOURCE.exists():
        fail("Cannot find {}".format(SOURCE.resolve()))

    source_text = SOURCE.read_text(encoding="utf-8")
    patched_text = build_patched_text(source_text)

    TEMP_TARGET.write_text(patched_text, encoding="utf-8")

    try:
        py_compile.compile(str(TEMP_TARGET), doraise=True)
    except Exception:
        if TEMP_TARGET.exists():
            TEMP_TARGET.unlink()
        raise

    if TARGET.exists():
        backup = Path("main_tail.py.bak")
        shutil.copy2(TARGET, backup)
        print("Existing {} backed up to {}".format(TARGET, backup))

    TEMP_TARGET.replace(TARGET)
    py_compile.compile(str(TARGET), doraise=True)

    print("Created and syntax-checked: {}".format(TARGET.resolve()))
    print("Original file kept unchanged: {}".format(SOURCE.resolve()))
    print("TAIL patch status: OK")


if __name__ == "__main__":
    main()
