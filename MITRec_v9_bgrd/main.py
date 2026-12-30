

import os  
import json  

from MITRec.configs.default_config import add_arguments_by_config_class, combine_args_into_config
from MITRec.configs.mm_mgdcf_default_config import MMMGDCFConfig
from MITRec.configs.masked_mm_mgdcf_default_config import load_masked_mm_mgdcf_default_config
import sys  
import argparse  
import time 
import torch.nn.functional as F  

from MITRec.layers.MITRec import MITRec
from MITRec.vector_search.vector_search import VectorSearchEngine
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='baby', help='name of datasets')  
parser.add_argument('--method', type=str) 
parser.add_argument('--result_dir', type=str) 
parser.add_argument('--seed', type=int)
parser.add_argument('--gpu', type=str)  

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
from MITRec.losses import (
    compute_info_bpr_loss,
    compute_behavior_guided_relational_distill_loss,
    compute_l2_loss
)  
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

def evaluate(user_items_dict, mask_user_items_dict):
    model.eval() 
    user_h, item_h = forward(g) 
    user_h = user_h.detach().cpu().numpy()  
    item_h = item_h.detach().cpu().numpy()  

    mean_results_dict = evaluate_mean_global_metrics(user_items_dict, mask_user_items_dict,
                                                     user_h, item_h, k_list=[10, 20],
                                                     metrics=["precision", "recall", "ndcg"])
    return mean_results_dict  


def compute_balanced_validation_score(results):
    """
    四指标平衡选模分数：
    Recall@10、Recall@20、NDCG@10、NDCG@20 的几何平均。

    几何平均可以避免某一个数值较大的指标主导模型选择。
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



# ============================================================
# BGRD: Behavior-Guided Relational Distillation
# ============================================================
BGRD_MAX_WEIGHT = 0.05
BGRD_TEMPERATURE = 2.0
BGRD_NUM_NEGS = 8

# 前20%训练保持原模型；
# 接下来20%线性增加蒸馏强度。
BGRD_WARMUP_RATIO = 0.20
BGRD_RAMP_RATIO = 0.20


def get_bgrd_weight(epoch, num_epochs):
    warmup_epochs = max(
        1,
        int(
            num_epochs
            * BGRD_WARMUP_RATIO
        )
    )

    ramp_epochs = max(
        1,
        int(
            num_epochs
            * BGRD_RAMP_RATIO
        )
    )

    if epoch <= warmup_epochs:
        return 0.0

    progress = (
        epoch
        - warmup_epochs
    ) / float(ramp_epochs)

    progress = min(
        max(progress, 0.0),
        1.0
    )

    return (
        BGRD_MAX_WEIGHT
        * progress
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

    bgrd_weight = get_bgrd_weight(
        epoch,
        config.num_epochs
    )

    bgrd_loss = torch.zeros(
        (),
        device=device
    )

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

                # ====================================================
                # BGRD：行为分支引导文本与视觉关系学习
                # ====================================================
                if bgrd_weight > 0.0:
                    student_embedding_pairs = [
                        (
                            user_t_h,
                            item_t_h
                        )
                    ]

                    if (
                        user_v_h is not None
                        and item_v_h is not None
                    ):
                        student_embedding_pairs.append(
                            (
                                user_v_h,
                                item_v_h
                            )
                        )

                    bgrd_loss = (
                        compute_behavior_guided_relational_distill_loss(
                            teacher_user_embeddings=user_emb_h,
                            teacher_item_embeddings=item_emb_h,
                            student_embedding_pairs=student_embedding_pairs,
                            pos_edges=batch_edges,
                            num_negs=BGRD_NUM_NEGS,
                            temperature=BGRD_TEMPERATURE,
                            reduction="sum"
                        )
                    )

                    loss = (
                        loss
                        + bgrd_weight
                        * bgrd_loss
                    )
                else:
                    bgrd_loss = torch.zeros(
                        (),
                        device=device
                    )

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

    if method != "MIT":
        print(
            "bgrd_weight = {:.6f}\t"
            "bgrd_loss = {:.4f}".format(
                bgrd_weight,
                bgrd_loss.item()
            )
        )

        log_file.write(
            "bgrd_weight = {:.6f}\t"
            "bgrd_loss = {:.4f}\n".format(
                bgrd_weight,
                bgrd_loss.item()
            )
        )
        log_file.flush()

    if epoch % config.validation_freq == 0: 
        print("\nEvaluation before epoch {} ......".format(epoch))

        valid_results_dict = evaluate(valid_user_items_dict, valid_mask_user_items_dict) 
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
