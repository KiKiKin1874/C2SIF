#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Build an independent A5 semantic-prototype expert.
#
# Generated files:
#   MITRec/layers/MITRec_tail_prototype.py
#   main_tail_prototype.py
#
# The original files are never modified.

from pathlib import Path
import py_compile
import shutil


MAIN_SOURCE = Path("main.py")
MODEL_SOURCE = Path("MITRec/layers/MITRec.py")

MAIN_TARGET = Path("main_tail_prototype.py")
MODEL_TARGET = Path("MITRec/layers/MITRec_tail_prototype.py")

MAIN_TEMP = Path("main_tail_prototype.__tmp__.py")
MODEL_TEMP = Path("MITRec/layers/MITRec_tail_prototype.__tmp__.py")


def fail(message):
    raise RuntimeError(message)


def replace_once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        fail(
            "Expected one {} anchor, but found {}. "
            "No target file was replaced.".format(label, count)
        )
    return text.replace(old, new, 1)


def patch_model(source_text):
    init_anchor = (
        '        self.ablation_tucker_scale = 0.8\n'
        '        self.ablation_memory_mode = "ztrg"\n'
    )

    init_replacement = init_anchor + r'''

        # ============================================================
        # A5: semantic prototype enhancement
        # ============================================================
        self.tail_prototype_enabled = False
        self.tail_prototype_strength = 0.0

        self.register_buffer(
            "tail_proto_gate",
            torch.empty(0, dtype=torch.float32)
        )
        self.register_buffer(
            "tail_proto_t_indices",
            torch.empty(0, 0, dtype=torch.long)
        )
        self.register_buffer(
            "tail_proto_t_weights",
            torch.empty(0, 0, dtype=torch.float32)
        )
        self.register_buffer(
            "tail_proto_v_indices",
            torch.empty(0, 0, dtype=torch.long)
        )
        self.register_buffer(
            "tail_proto_v_weights",
            torch.empty(0, 0, dtype=torch.float32)
        )
'''

    patched = replace_once(
        source_text,
        init_anchor,
        init_replacement,
        "model initialization",
    )

    forward_anchor = (
        '    def forward(self, g, user_embeddings, item_v_feat, '
        'item_t_feat, item_embeddings=None, return_all=False):\n'
    )

    helper_code = r'''
    def configure_tail_prototype(
            self,
            tail_gate,
            t_neighbor_indices,
            t_neighbor_weights,
            v_neighbor_indices,
            v_neighbor_weights,
            strength=0.10):
        if tail_gate.dim() != 1:
            raise ValueError("tail_gate must have shape [num_items].")

        expected_items = tail_gate.size(0)

        tensors = [
            t_neighbor_indices,
            t_neighbor_weights,
            v_neighbor_indices,
            v_neighbor_weights,
        ]

        for tensor in tensors:
            if tensor.size(0) != expected_items:
                raise ValueError(
                    "All prototype tensors must share num_items."
                )

        if t_neighbor_indices.shape != t_neighbor_weights.shape:
            raise ValueError(
                "Text neighbor indices/weights shape mismatch."
            )

        if v_neighbor_indices.shape != v_neighbor_weights.shape:
            raise ValueError(
                "Visual neighbor indices/weights shape mismatch."
            )

        self.tail_proto_gate = tail_gate.to(
            dtype=torch.float32
        )
        self.tail_proto_t_indices = t_neighbor_indices.to(
            dtype=torch.long
        )
        self.tail_proto_t_weights = t_neighbor_weights.to(
            dtype=torch.float32
        )
        self.tail_proto_v_indices = v_neighbor_indices.to(
            dtype=torch.long
        )
        self.tail_proto_v_weights = v_neighbor_weights.to(
            dtype=torch.float32
        )

        self.tail_prototype_strength = float(strength)
        self.tail_prototype_enabled = (
            self.tail_prototype_strength > 0.0
            and bool((self.tail_proto_gate > 0).any().item())
        )

        print(
            "TAIL_PROTOTYPE_CONFIG:",
            "enabled =",
            self.tail_prototype_enabled,
            "strength =",
            self.tail_prototype_strength,
            "tail_items =",
            int((self.tail_proto_gate > 0).sum().item()),
            "text_k =",
            int(self.tail_proto_t_indices.size(1)),
            "visual_k =",
            int(self.tail_proto_v_indices.size(1))
        )

    def _apply_tail_prototype(
            self,
            branch_h,
            num_users,
            neighbor_indices,
            neighbor_weights):
        if (
            not self.tail_prototype_enabled
            or branch_h is None
        ):
            return branch_h

        item_branch_h = branch_h[num_users:]

        if item_branch_h.size(0) != self.tail_proto_gate.size(0):
            raise RuntimeError(
                "Prototype item count does not match branch item count."
            )

        neighbor_h = item_branch_h[neighbor_indices]
        prototype_h = (
            neighbor_h
            * neighbor_weights.unsqueeze(-1)
        ).sum(dim=1)

        prototype_delta = (
            prototype_h
            - item_branch_h
        )

        base_norm = torch.norm(
            item_branch_h,
            p=2,
            dim=-1,
            keepdim=True
        ).clamp_min(1e-6)

        delta_norm = torch.norm(
            prototype_delta,
            p=2,
            dim=-1,
            keepdim=True
        ).clamp_min(1e-6)

        delta_scale = torch.clamp(
            base_norm / delta_norm,
            max=1.0
        )

        stable_delta = (
            prototype_delta
            * delta_scale
        )

        item_gate = (
            self.tail_proto_gate.unsqueeze(-1)
            * self.tail_prototype_strength
        )

        enhanced_item_h = (
            item_branch_h
            + item_gate * stable_delta
        )

        return torch.cat(
            [
                branch_h[:num_users],
                enhanced_item_h
            ],
            dim=0
        )

'''

    patched = replace_once(
        patched,
        forward_anchor,
        helper_code + forward_anchor,
        "model forward",
    )

    injection_anchor = r'''        if self.v_mgdcf is not None:
            v_h = self.v_mgdcf(
                g,
                torch.cat([
                    torch.zeros_like(user_h),
                    self.item_gnn_input_dropout(encoded_v),
                ], dim=0)
            )
        else:
            v_h = None

        tucker_fused_padded = torch.cat([
'''

    injection_replacement = r'''        if self.v_mgdcf is not None:
            v_h = self.v_mgdcf(
                g,
                torch.cat([
                    torch.zeros_like(user_h),
                    self.item_gnn_input_dropout(encoded_v),
                ], dim=0)
            )
        else:
            v_h = None

        # A5 injects semantic prototypes after graph propagation.
        if self.tail_prototype_enabled:
            t_h = self._apply_tail_prototype(
                t_h,
                num_users,
                self.tail_proto_t_indices,
                self.tail_proto_t_weights
            )

            v_h = self._apply_tail_prototype(
                v_h,
                num_users,
                self.tail_proto_v_indices,
                self.tail_proto_v_weights
            )

        tucker_fused_padded = torch.cat([
'''

    patched = replace_once(
        patched,
        injection_anchor,
        injection_replacement,
        "prototype injection",
    )

    return patched


def patch_main(source_text):
    import_anchor = "from MITRec.layers.MITRec import MITRec\n"

    patched = replace_once(
        source_text,
        import_anchor,
        (
            "from MITRec.layers.MITRec_tail_prototype "
            "import MITRec\n"
        ),
        "MITRec import",
    )

    memory_arg_anchor = r'''parser.add_argument(
    '--memory_mode',
    type=str,
    choices=['replace', 'ztrg'],
    default='ztrg',
    help='final memory fusion mode'
)
'''

    prototype_args = memory_arg_anchor + r'''

parser.add_argument(
    '--proto_k',
    type=int,
    default=5,
    help='semantic neighbors per modality'
)

parser.add_argument(
    '--proto_strength',
    type=float,
    default=0.10,
    help='maximum residual prototype strength'
)

parser.add_argument(
    '--proto_temperature',
    type=float,
    default=0.10,
    help='softmax temperature for cosine neighbors'
)

parser.add_argument(
    '--proto_pool_quantile',
    type=float,
    default=0.50,
    help='items above this degree quantile form donor pool'
)
'''

    patched = replace_once(
        patched,
        memory_arg_anchor,
        prototype_args,
        "prototype CLI arguments",
    )

    load_anchor = r'''train_user_item_edges, valid_user_item_edges, test_user_item_edges, train_user_items_dict, train_mask_user_items_dict, valid_user_items_dict, valid_mask_user_items_dict, test_user_items_dict, test_mask_user_items_dict, num_users, num_items, v_feat, t_feat = load_data(
    args.dataset)

'''

    prototype_setup = load_anchor + r'''
def build_semantic_neighbors(
        item_features,
        candidate_mask,
        query_mask,
        k,
        temperature,
        modality_name):
    import faiss

    features_np = (
        item_features.detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if features_np.ndim != 2:
        raise RuntimeError(
            "{} features must be 2-D.".format(
                modality_name
            )
        )

    features_np = np.ascontiguousarray(features_np)
    faiss.normalize_L2(features_np)

    candidate_ids = np.flatnonzero(candidate_mask).astype(
        np.int64
    )
    query_ids = np.flatnonzero(query_mask).astype(
        np.int64
    )

    if candidate_ids.size == 0:
        raise RuntimeError(
            "No semantic prototype donor items were found."
        )

    actual_k = min(int(k), int(candidate_ids.size))

    if actual_k <= 0:
        raise ValueError("proto_k must be positive.")

    index = faiss.IndexFlatIP(features_np.shape[1])
    index.add(
        np.ascontiguousarray(features_np[candidate_ids])
    )

    similarity, local_indices = index.search(
        np.ascontiguousarray(features_np[query_ids]),
        actual_k
    )

    global_indices = candidate_ids[local_indices]

    if float(temperature) > 0.0:
        scaled = similarity / float(temperature)
        scaled = scaled - scaled.max(
            axis=1,
            keepdims=True
        )
        weights = np.exp(scaled)
        weights = weights / np.maximum(
            weights.sum(axis=1, keepdims=True),
            1e-12
        )
    else:
        weights = np.full_like(
            similarity,
            1.0 / float(actual_k),
            dtype=np.float32
        )

    all_indices = np.zeros(
        (num_items, actual_k),
        dtype=np.int64
    )
    all_weights = np.zeros(
        (num_items, actual_k),
        dtype=np.float32
    )

    all_indices[query_ids] = global_indices
    all_weights[query_ids] = weights.astype(
        np.float32
    )

    print(
        "SEMANTIC_NEIGHBORS:",
        "modality =",
        modality_name,
        "queries =",
        int(query_ids.size),
        "donors =",
        int(candidate_ids.size),
        "k =",
        int(actual_k),
        "mean_similarity =",
        float(similarity.mean())
    )

    return all_indices, all_weights


_proto_train_edges_np = np.asarray(
    train_user_item_edges,
    dtype=np.int64
)

_proto_item_degree = np.bincount(
    _proto_train_edges_np[:, 1],
    minlength=num_items
)

_proto_active_degree = _proto_item_degree[
    _proto_item_degree > 0
]

if _proto_active_degree.size == 0:
    raise RuntimeError("No active training items were found.")

if not (0.0 < float(args.proto_pool_quantile) < 1.0):
    raise ValueError(
        "proto_pool_quantile must be between 0 and 1."
    )

_proto_degree_threshold = float(
    np.quantile(
        _proto_active_degree,
        float(args.proto_pool_quantile)
    )
)

_proto_query_mask = (
    _proto_item_degree
    <= _proto_degree_threshold
)
_proto_candidate_mask = (
    _proto_item_degree
    > _proto_degree_threshold
)

_proto_tail_gate_np = (
    _proto_query_mask.astype(np.float32)
)

_proto_t_indices_np, _proto_t_weights_np = (
    build_semantic_neighbors(
        t_feat,
        _proto_candidate_mask,
        _proto_query_mask,
        args.proto_k,
        args.proto_temperature,
        "text"
    )
)

_proto_v_indices_np, _proto_v_weights_np = (
    build_semantic_neighbors(
        v_feat,
        _proto_candidate_mask,
        _proto_query_mask,
        args.proto_k,
        args.proto_temperature,
        "visual"
    )
)

print(
    "TAIL_PROTOTYPE_DATA:",
    "degree_threshold =",
    _proto_degree_threshold,
    "tail_items =",
    int(_proto_query_mask.sum()),
    "donor_items =",
    int(_proto_candidate_mask.sum())
)

'''

    patched = replace_once(
        patched,
        load_anchor,
        prototype_setup,
        "data loading",
    )

    configure_anchor = r'''    model.ablation_memory_mode = str(
        args.memory_mode
    )

    print(
'''

    configure_replacement = r'''    model.ablation_memory_mode = str(
        args.memory_mode
    )

    model.configure_tail_prototype(
        tail_gate=torch.tensor(
            _proto_tail_gate_np,
            dtype=torch.float32,
            device=device
        ),
        t_neighbor_indices=torch.tensor(
            _proto_t_indices_np,
            dtype=torch.long,
            device=device
        ),
        t_neighbor_weights=torch.tensor(
            _proto_t_weights_np,
            dtype=torch.float32,
            device=device
        ),
        v_neighbor_indices=torch.tensor(
            _proto_v_indices_np,
            dtype=torch.long,
            device=device
        ),
        v_neighbor_weights=torch.tensor(
            _proto_v_weights_np,
            dtype=torch.float32,
            device=device
        ),
        strength=float(args.proto_strength)
    )

    print(
'''

    patched = replace_once(
        patched,
        configure_anchor,
        configure_replacement,
        "model prototype configuration",
    )

    return patched


def compile_temp(path, text):
    path.write_text(text, encoding="utf-8")
    try:
        py_compile.compile(str(path), doraise=True)
    except Exception:
        if path.exists():
            path.unlink()
        raise


def backup_if_exists(path):
    if path.exists():
        backup = Path(str(path) + ".bak")
        shutil.copy2(path, backup)
        print(
            "Existing {} backed up to {}".format(
                path,
                backup
            )
        )


def main():
    if not MAIN_SOURCE.exists():
        fail("Cannot find {}".format(MAIN_SOURCE.resolve()))

    if not MODEL_SOURCE.exists():
        fail("Cannot find {}".format(MODEL_SOURCE.resolve()))

    main_text = MAIN_SOURCE.read_text(encoding="utf-8")
    model_text = MODEL_SOURCE.read_text(encoding="utf-8")

    patched_model = patch_model(model_text)
    patched_main = patch_main(main_text)

    compile_temp(MODEL_TEMP, patched_model)
    compile_temp(MAIN_TEMP, patched_main)

    backup_if_exists(MODEL_TARGET)
    backup_if_exists(MAIN_TARGET)

    MODEL_TEMP.replace(MODEL_TARGET)
    MAIN_TEMP.replace(MAIN_TARGET)

    py_compile.compile(str(MODEL_TARGET), doraise=True)
    py_compile.compile(str(MAIN_TARGET), doraise=True)

    print(
        "Created and syntax-checked:",
        MODEL_TARGET.resolve()
    )
    print(
        "Created and syntax-checked:",
        MAIN_TARGET.resolve()
    )
    print("Original files kept unchanged.")
    print("A5 build status: OK")


if __name__ == "__main__":
    main()
