#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Create main_formal.py from main.py.
# The original main.py is never modified.

from pathlib import Path
import py_compile
import shutil


SOURCE = Path("main.py")
TARGET = Path("main_formal.py")
TEMP = Path("main_formal.__tmp__.py")


def fail(message):
    raise RuntimeError(message)


def main():
    if not SOURCE.exists():
        fail("Cannot find {}".format(SOURCE.resolve()))

    source_text = SOURCE.read_text(encoding="utf-8")

    start_anchor = "        if current_score > best_valid_score:"
    final_anchor = 'print(\n    "FINAL_BEST_VALID = ",'
    close_anchor = "log_file.close()"

    if source_text.count(start_anchor) != 1:
        fail(
            "Expected exactly one best-validation block, found {}."
            .format(source_text.count(start_anchor))
        )

    if source_text.count(final_anchor) != 1:
        fail(
            "Expected exactly one final-results block, found {}."
            .format(source_text.count(final_anchor))
        )

    if source_text.count(close_anchor) != 1:
        fail(
            "Expected exactly one log_file.close(), found {}."
            .format(source_text.count(close_anchor))
        )

    start_index = source_text.index(start_anchor)
    final_index = source_text.index(final_anchor)

    if final_index <= start_index:
        fail("Unexpected block order in main.py.")

    validation_only_block = r'''        if current_score > best_valid_score:
            best_valid_score = current_score
            best_epoch = epoch
            early_stop_valid_results_dict = valid_results_dict

            # Save deterministic embeddings from the best validation epoch.
            best_embedding_path = os.path.join(
                result_dir,
                "best_embeddings.npz"
            )

            np.savez_compressed(
                best_embedding_path,
                user_h=valid_user_h,
                item_h=valid_item_h
            )

            best_embedding_meta = {
                "dataset": args.dataset,
                "seed": int(args.seed),
                "method": args.method,
                "best_epoch": int(best_epoch),
                "balanced_valid_score": float(
                    current_score
                ),
                "tucker_scale": float(
                    args.tucker_scale
                ),
                "memory_mode": str(
                    args.memory_mode
                ),
                "valid_results": valid_results_dict,
                "test_results": None,
                "evaluation_protocol": (
                    "validation_only_selection_"
                    "test_once_after_training"
                ),
                "embedding_path": best_embedding_path
            }

            with open(
                os.path.join(
                    result_dir,
                    "best_embeddings_meta.json"
                ),
                "w",
                encoding="utf-8"
            ) as meta_file:
                json.dump(
                    best_embedding_meta,
                    meta_file,
                    ensure_ascii=False,
                    indent=2
                )

            print(
                "BEST_EMBEDDINGS_SAVED =",
                best_embedding_path
            )
            print(
                "UPDATED_BEST_VALID =",
                early_stop_valid_results_dict
            )

            log_file.write(
                f"[Epoch {epoch}] New best validation checkpoint saved.\n"
            )
            log_file.flush()
            patience_count = 0

        else:
            print(
                "UNCHANGED_BEST_VALID =",
                early_stop_valid_results_dict
            )

            log_file.write(
                f"[Epoch {epoch}] Validation did not improve.\n"
            )
            log_file.flush()

            patience_count += config.validation_freq

            if patience_count >= config.patience:
                print(
                    "Early stopping at epoch {} ......"
                    .format(epoch)
                )
                break

'''

    patched = (
        source_text[:start_index]
        + validation_only_block
        + source_text[final_index:]
    )

    final_start = patched.index(final_anchor)
    close_index = patched.index(close_anchor, final_start)
    close_end = close_index + len(close_anchor)

    final_once_block = r'''if best_epoch is None:
    log_file.write(
        "\nTraining finished without a valid checkpoint.\n"
    )
    log_file.close()
    raise RuntimeError(
        "No best validation checkpoint was saved."
    )

best_embedding_path = os.path.join(
    result_dir,
    "best_embeddings.npz"
)

if not os.path.exists(best_embedding_path):
    log_file.close()
    raise FileNotFoundError(
        "Missing best embedding file: "
        + best_embedding_path
    )

with np.load(best_embedding_path) as best_data:
    best_user_h = (
        best_data["user_h"]
        .astype(np.float32, copy=False)
    )
    best_item_h = (
        best_data["item_h"]
        .astype(np.float32, copy=False)
    )

# Formal protocol: test is evaluated exactly once after
# validation-only model selection.
early_stop_test_results_dict = evaluate_mean_global_metrics(
    test_user_items_dict,
    test_mask_user_items_dict,
    best_user_h,
    best_item_h,
    k_list=[10, 20],
    metrics=[
        "precision",
        "recall",
        "ndcg"
    ]
)

print(
    "FINAL_BEST_EPOCH =",
    best_epoch
)
print(
    "FINAL_BEST_VALID =",
    early_stop_valid_results_dict
)
print(
    "FINAL_TEST_ONCE =",
    early_stop_test_results_dict
)

meta_path = os.path.join(
    result_dir,
    "best_embeddings_meta.json"
)

if os.path.exists(meta_path):
    with open(
        meta_path,
        "r",
        encoding="utf-8"
    ) as meta_file:
        best_embedding_meta = json.load(meta_file)
else:
    best_embedding_meta = {}

best_embedding_meta.update(
    {
        "best_epoch": int(best_epoch),
        "balanced_valid_score": float(
            best_valid_score
        ),
        "valid_results": (
            early_stop_valid_results_dict
        ),
        "test_results": (
            early_stop_test_results_dict
        ),
        "test_evaluation_count": 1,
        "evaluation_protocol": (
            "validation_only_selection_"
            "test_once_after_training"
        )
    }
)

with open(
    meta_path,
    "w",
    encoding="utf-8"
) as meta_file:
    json.dump(
        best_embedding_meta,
        meta_file,
        ensure_ascii=False,
        indent=2
    )

log_file.write(
    f"\nTraining finished. Best epoch: {best_epoch}\n"
)
log_file.write(
    "Best validation result: "
    f"{early_stop_valid_results_dict}\n"
)
log_file.write(
    "Final test result (evaluated once): "
    f"{early_stop_test_results_dict}\n"
)
log_file.write(
    f"Total training time: {total_train_time:.2f}s\n"
)
log_file.close()
'''

    patched = (
        patched[:final_start]
        + final_once_block
        + patched[close_end:]
    )

    TEMP.write_text(patched, encoding="utf-8")

    try:
        py_compile.compile(str(TEMP), doraise=True)
    except Exception:
        if TEMP.exists():
            TEMP.unlink()
        raise

    if TARGET.exists():
        backup = Path("main_formal.py.bak")
        shutil.copy2(TARGET, backup)
        print(
            "Existing {} backed up to {}"
            .format(TARGET, backup)
        )

    TEMP.replace(TARGET)
    py_compile.compile(str(TARGET), doraise=True)

    print(
        "Created and syntax-checked:",
        TARGET.resolve()
    )
    print(
        "Original file kept unchanged:",
        SOURCE.resolve()
    )
    print("Formal evaluation patch status: OK")


if __name__ == "__main__":
    main()
