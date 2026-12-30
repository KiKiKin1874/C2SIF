

import os  
import json  

from MITRec.configs.default_config import add_arguments_by_config_class, combine_args_into_config
from MITRec.configs.mm_mgdcf_default_config import MMMGDCFConfig
from MITRec.configs.masked_mm_mgdcf_default_config import load_masked_mm_mgdcf_default_config
import sys  
import argparse  
import time 
import torch.nn.functional as F  

from MITRec.layers.MITRec_tail_prototype import MITRec
from MITRec.vector_search.vector_search import VectorSearchEngine
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='baby', help='name of datasets')  
parser.add_argument('--method', type=str) 
parser.add_argument('--result_dir', type=str) 
parser.add_argument('--seed', type=int)
parser.add_argument('--gpu', type=str)  

parser.add_argument(
    '--tucker_scale',
    type=float,
    default=0.8,
    help='TuckerFusion branch scale'
)

parser.add_argument(
    '--memory_mode',
    type=str,
    choices=['replace', 'ztrg'],
    default='ztrg',
    help='final memory fusion mode'
)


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

config_class = MMMGDCFConfig
parser = add_arguments_by_config_class(parser, config_class) 
args = parser.parse_args()  

config = load_masked_mm_mgdcf_default_config(args.dataset)
config = combine_args_into_config(config, args) 

print(config) 

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu 

from MITRec.utils.random_utils import reset_seed 

reset_seed(args.seed) 

from MITRec.layers.mm_mgdcf import MMMGDCF 
import shortuuid  
from MITRec.layers.sign import random_project, sign_pre_compute 
from MITRec.losses import compute_info_bpr_loss, compute_l2_loss  
from MITRec.utils.data_loader_utils import create_tensors_dataloader  
from MITRec.evaluation.ranking import evaluate_mean_global_metrics 
from MITRec.layers.mgdcf import MGDCF 
from MITRec.load_data import load_data 
import torch  
import numpy as np  
import dgl  
import dgl.function as fn  
import time 
import torch.nn as nn 
from dataclasses import asdict  
embedding_size = config.embedding_size  

device = "cuda" 


train_user_item_edges, valid_user_item_edges, test_user_item_edges, train_user_items_dict, train_mask_user_items_dict, valid_user_items_dict, valid_mask_user_items_dict, test_user_items_dict, test_mask_user_items_dict, num_users, num_items, v_feat, t_feat = load_data(
    args.dataset)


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

start_time = time.time()  

run_id = shortuuid.uuid()  

result_dir = args.result_dir  

if not os.path.exists(result_dir):
    os.makedirs(result_dir)

result_path = os.path.join(result_dir, "{}.json".format(run_id))
tmp_result_path = os.path.join(result_dir, "{}.json.tmp".format(run_id))

if config.use_rp:
    v_feat = random_project(v_feat, t_feat.size(-1))

num_train_user_item_edges = len(train_user_item_edges)  
g = MGDCF.build_sorted_homo_graph(train_user_item_edges, num_users=num_users, num_items=num_items).to(device)  
assert g.num_edges() == num_train_user_item_edges * 2 + num_users + num_items

num_nodes = g.num_nodes()  

degs = g.in_degrees().to(device)  

item_item_g = None 

v_feat = v_feat.to(device)  
t_feat = t_feat.to(device) 

user_embeddings = np.random.randn(num_users, embedding_size) / np.sqrt(embedding_size) 
user_embeddings = torch.tensor(user_embeddings, dtype=torch.float32, requires_grad=True, device=device)  

item_embeddings = np.random.randn(num_items, embedding_size) / np.sqrt(embedding_size) 
item_embeddings = torch.tensor(item_embeddings, dtype=torch.float32, requires_grad=True, device=device)  

method = args.method  

if method == "MIT":
    model = MMMGDCF(
        k_e=config.k_e,
        k_t=config.k_t,
        k_v=config.k_v,

        alpha=config.alpha,
        beta=config.beta,

        input_feat_drop_rate=config.input_feat_drop_rate,
        feat_drop_rate=config.feat_drop_rate,
        user_x_drop_rate=config.user_x_drop_rate,
        item_x_drop_rate=config.item_x_drop_rate,
        edge_drop_rate=config.edge_drop_rate,
        z_drop_rate=config.z_drop_rate,
        item_v_in_channels=v_feat.size(-1),
        item_v_hidden_channels_list=[config.feat_hidden_units, embedding_size],
        item_t_in_channels=t_feat.size(-1),
        item_t_hidden_channels_list=[config.feat_hidden_units, embedding_size],
        bn=config.bn,
    ).to(device)

elif method == "MITRec":
    model =MITRec(
        # k=config.k,

        k_e=config.k_e,
        k_t=config.k_t,
        k_v=config.k_v,

        alpha=config.alpha,
        beta=config.beta,

        input_feat_drop_rate=config.input_feat_drop_rate,
        feat_drop_rate=config.feat_drop_rate,
        user_x_drop_rate=config.user_x_drop_rate,
        item_x_drop_rate=config.item_x_drop_rate,
        edge_drop_rate=config.edge_drop_rate,
        z_drop_rate=config.z_drop_rate,
        user_in_channels=config.embedding_size,
        item_v_in_channels=v_feat.size(-1),
        item_v_hidden_channels_list=[config.feat_hidden_units, embedding_size],
        item_t_in_channels=t_feat.size(-1),
        item_t_hidden_channels_list=[config.feat_hidden_units, embedding_size],

        bn=config.bn,
        num_clusters=config.num_clusters,
        num_samples=config.num_samples,
        memory_seed=args.seed
    ).to(device)

    model.ablation_tucker_scale = float(
        args.tucker_scale
    )

    model.ablation_memory_mode = str(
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
        "CONTROLLED_ABLATION:",
        "tucker_scale =",
        model.ablation_tucker_scale,
        "memory_mode =",
        model.ablation_memory_mode
    )

use_clip_loss = False 
use_mm_mf_loss = False 

def forward(g, return_all=False):
    if return_all:
        virtual_h, emb_h, t_h, v_h, encoded_t, encoded_v, z_memory_h = model(g, user_embeddings, v_feat, t_feat,
                                                                             item_embeddings=item_embeddings if config.use_item_emb else None,
                                                                             return_all=return_all) 
    else:
        virtual_h = model(g, user_embeddings, v_feat, t_feat,
                          item_embeddings=item_embeddings if config.use_item_emb else None,
                          return_all=return_all) 

    user_h = virtual_h[:num_users]  
    item_h = virtual_h[num_users:]  
    if return_all:
        user_emb_h = emb_h[:num_users] 
        item_emb_h = emb_h[num_users:]  

        user_t_h = t_h[:num_users]  
        item_t_h = t_h[num_users:] 
        if v_h is not None:
            user_v_h = v_h[:num_users]  
            item_v_h = v_h[num_users:]  
        else:
            user_v_h = None  
            item_v_h = None  

        return user_h, item_h, user_emb_h, item_emb_h, user_t_h, item_t_h, user_v_h, item_v_h, encoded_t, encoded_v, z_memory_h  # 返回所有嵌入
    else:
        return user_h, item_h 

def get_eval_embeddings():
    """
    获取确定性的用户和物品表示。

    评价时使用固定 memory 随机种子，
    同时不改变训练阶段 memory generator 的状态。
    """
    model.eval()

    original_memory_generator = None
    has_memory_generator = (
        method == "MITRec"
        and hasattr(
            model,
            "_memory_generator"
        )
    )

    if has_memory_generator:
        original_memory_generator = (
            model._memory_generator
        )

        eval_memory_generator = torch.Generator(
            device=device
        )

        eval_memory_generator.manual_seed(
            int(args.seed) + 1000003
        )

        model._memory_generator = (
            eval_memory_generator
        )

    try:
        with torch.no_grad():
            user_h, item_h = forward(g)

        user_h = (
            user_h.detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        item_h = (
            item_h.detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    finally:
        if has_memory_generator:
            model._memory_generator = (
                original_memory_generator
            )

    return user_h, item_h


def evaluate(
        user_items_dict,
        mask_user_items_dict,
        return_embeddings=False):

    user_h, item_h = get_eval_embeddings()

    mean_results_dict = evaluate_mean_global_metrics(
        user_items_dict,
        mask_user_items_dict,
        user_h,
        item_h,
        k_list=[10, 20],
        metrics=[
            "precision",
            "recall",
            "ndcg"
        ]
    )

    if return_embeddings:
        return (
            mean_results_dict,
            user_h,
            item_h
        )

    return mean_results_dict



def compute_balanced_validation_score(results):
    """
    使用 Recall@10、Recall@20、NDCG@10、NDCG@20
    的几何平均选择最佳训练轮次。
    """
    metric_keys = [
        "recall@10",
        "recall@20",
        "ndcg@10",
        "ndcg@20",
    ]

    values = np.asarray(
        [
            max(float(results[key]), 1e-12)
            for key in metric_keys
        ],
        dtype=np.float64
    )

    return float(
        np.exp(
            np.mean(
                np.log(values)
            )
        )
    )


def update_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        new_lr = param_group['lr'] * config.lr_decay 
        if new_lr >= config.lr_decay_min:  
            param_group['lr'] = new_lr  

train_edges_data_loader = create_tensors_dataloader(
    torch.arange(len(train_user_item_edges)),
    torch.tensor(train_user_item_edges), batch_size=config.batch_size, shuffle=True
)

optimizer = torch.optim.Adam([user_embeddings, item_embeddings] + list(model.parameters()), lr=config.lr)

early_stop_metric = "balanced@4"  
best_valid_score = 0.0 
early_stop_valid_results_dict = None 
early_stop_test_results_dict = None 
best_epoch = None 

combined_config_dict = vars(args)
for k, v in asdict(config).items():
    combined_config_dict[k] = v

patience_count = 0  
total_train_time = 0.0  

run_log_dir = "run_logs"
if not os.path.exists(run_log_dir):
    os.makedirs(run_log_dir)

now = datetime.now().strftime("%Y%m%d_%H%M%S")
run_log_fname = f"{args.dataset}_{now}.log"
run_log_fpath = os.path.join(run_log_dir, run_log_fname)

log_file = open(run_log_fpath, "w", encoding="utf-8")

for epoch in range(1, config.num_epochs + 1):

    epoch_start_time = time.time()  

    for step, (batch_edge_indices, batch_edges) in enumerate(train_edges_data_loader):
        step_start_time = time.time()  
        model.train()  

        with g.local_scope(): 
            new_g = g  

            if method == "MIT":
                user_h, item_h = forward(new_g)
            else:
                user_h, item_h, user_emb_h, item_emb_h, user_t_h, item_t_h, user_v_h, item_v_h, encoded_t, encoded_v, z_memory_h = forward(
                    new_g, return_all=True)  


            mf_losses = compute_info_bpr_loss(user_h, item_h, batch_edges, num_negs=config.num_negs, reduction="none")  

            l2_loss = compute_l2_loss([user_h, item_h])  

            loss = mf_losses.sum() + l2_loss * config.l2_coef 

            if method != "MIT":  
                pos_user_h = user_h[batch_edges[:, 0]]  
                pos_z_memory_h = z_memory_h[batch_edges[:, 1] + num_users]  
                unsmooth_logits = (pos_user_h.unsqueeze(1) @ pos_z_memory_h.permute(0, 2, 1)).squeeze(1)  
                unsmooth_loss = F.cross_entropy(unsmooth_logits,
                                                torch.zeros([batch_edges.size(0)], dtype=torch.long, device=device),
                                                reduction="none").sum()  
                loss = loss + unsmooth_loss 

            optimizer.zero_grad()  
            loss.backward()  
            optimizer.step() 

            step_end_time = time.time()  

    update_learning_rate(optimizer)  

    epoch_end_time = time.time()  
    total_train_time += epoch_end_time - epoch_start_time  

    print(
        "epoch = {}\tloss = {:.4f}\tmf_loss = {:.4f}\tl2_loss = {:.4f}\tupdated_lr = {:.4f}\tepoch_time = {:.4f}s\tpcount = {}"
        .format(epoch, loss.item(), mf_losses.mean().item(), l2_loss.item(), optimizer.param_groups[0]['lr'],
                epoch_end_time - epoch_start_time, patience_count))
    log_file.write(
        "epoch = {}\tloss = {:.4f}\tmf_loss = {:.4f}\tl2_loss = {:.4f}\tupdated_lr = {:.6f}\tepoch_time = {:.4f}s\tpcount = {}\n"
        .format(epoch, loss.item(), mf_losses.mean().item(), l2_loss.item(),
                optimizer.param_groups[0]['lr'],
                epoch_end_time - epoch_start_time, patience_count)
    )
    log_file.flush()
    if epoch % config.validation_freq == 0: 
        print("\nEvaluation before epoch {} ......".format(epoch))

        (
            valid_results_dict,
            valid_user_h,
            valid_item_h
        ) = evaluate(
            valid_user_items_dict,
            valid_mask_user_items_dict,
            return_embeddings=True
        ) 
        print("valid_results_dict = ", valid_results_dict)
        log_file.write(f"\n[Epoch {epoch}] Validation Results: {valid_results_dict}\n")
        log_file.flush()
        current_score = compute_balanced_validation_score(
            valid_results_dict
        )

        print(
            "balanced_valid_score = ",
            current_score
        )

        log_file.write(
            f"[Epoch {epoch}] Balanced Validation Score: "
            f"{current_score}\n"
        )
        log_file.flush()  
        if current_score > best_valid_score: 
            test_results_dict = evaluate(test_user_items_dict, test_mask_user_items_dict)  
            print("test_results_dict = ", test_results_dict)

            best_valid_score = current_score 
            best_epoch = epoch  
            early_stop_valid_results_dict = valid_results_dict 
            early_stop_test_results_dict = test_results_dict  

            # 保存当前最佳验证轮次的全量用户和物品表示。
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
                "test_results": test_results_dict,
                "embedding_path": (
                    best_embedding_path
                )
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

            print("updated early_stop_test_results_dict = ", early_stop_test_results_dict)
            log_file.write(f"[Epoch {epoch}] Test Results: {test_results_dict}\n")
            log_file.flush()
            patience_count = 0 
        else:
            print("old early_stop_test_results_dict = ", early_stop_test_results_dict)
            log_file.write(f"[Epoch {epoch}] Test Results: {test_results_dict}\n")
            log_file.flush()
            patience_count += config.validation_freq  

            if patience_count >= config.patience:  
                print("Early stopping at epoch {} ......".format(epoch)) 
                break 
print(
    "FINAL_BEST_VALID = ",
    early_stop_valid_results_dict
)
print(
    "FINAL_BEST_TEST = ",
    early_stop_test_results_dict
)

log_file.write(f"\nTraining finished. Best epoch: {best_epoch}\n")
log_file.write(f"Best validation result: {early_stop_valid_results_dict}\n")
log_file.write(f"Best test result: {early_stop_test_results_dict}\n")
log_file.write(f"Total training time: {total_train_time:.2f}s\n")
log_file.close()
