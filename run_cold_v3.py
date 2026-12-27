"""v2 冷启动实验（cold-disease / cold-miRNA）。
"""


import argparse
import os
import warnings

warnings.filterwarnings("ignore", message="CUDA initialization")

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from gpu_utils import get_device
from kan_model_ablation_v2 import KANMDPredictorAblation
from kan_train_v2 import train_kan_model

SEED = 42
N_SPLITS = 5

# 与 run_ablation_v3.py 的主模型保持一致（2026-10-12 三次剪枝后定稿）：
#   高阶矩 K>=2   Δ=+0.00015 / t=+0.258   → 噪声
#   自适应融合     Δ=-0.00106 / t=-2.558   → 有害
#   全局上下文     Δ=-0.00131 / t=-2.133   → 方向反，去掉后 AUC +0.0014、参数 -5.1%
# ⚠️ 2026-10-12：本表**不含** "w/o Image Feature"。它原本存在但是一个**假消融** ——
# train_kan_model 调用处硬编码了 `use_img=False, img_feat=None, img_dim=0`，
# 所以该配置与 Full 是同一个模型。实测证据（output_v3/cold_v32/）：
#   mirna: 5/5 折 best_epoch 相同或差 1（37,34,34,31,36 vs 37,34,34,30,36），ΔAUC=-0.00033
#   disease: 4/5 折 best_epoch 相同，ΔAUC=-0.00015
# 两组的差异纯属 GPU 非确定性抖动，放进论文会被当成"图像在冷启动下无贡献"的错误结论。
#
# 【为什么冷启动用不了病理图像】
# 图像特征 img_fused_features_*.npy 是**按样本对**预生成的，行数 = 平衡采样的样本对数
# （v3.2: 17936 = 8968 正 + 8968 负），只覆盖全部 294,712 种 (miRNA, disease) 组合的 6.09%。
# 冷启动的负例是从"全未知对"里重新采样的，绝大多数不在其中；项目里也没有图像生成脚本，
# 无法为新样本对补生成。
# ⇒ 若要测量"病理图像在冷启动下的贡献"，必须先为冷启动样本对重新生成图像特征。
COLD_CONFIGS = {
    "Cold Full Model":          dict(use_kan=True,  max_moment=1, use_fusion=False, use_global=False),
    "Cold w/o KAN (MLP)":       dict(use_kan=False, max_moment=1, use_fusion=False, use_global=False),
}


def load_pairs(root=".", dataset="v32"):
    """读取正关联对。dataset支持 v32/v20（此前硬编码 HMDD3.2，导致 v2.0 冷启动跑不了）。"""
    from data_v2 import DATASETS
    cfg = DATASETS[dataset]
    pair_df = pd.read_csv(os.path.join(root, cfg["pairs"]), header=None)
    mic_num = int(pair_df[0].nunique())
    dis_num = int(pair_df[1].nunique())
    all_pos = pair_df[pair_df[2] == 1].values
    edges = np.array([[int(m) - 1, int(d) - 1] for m, d, _ in all_pos], dtype=np.int64)
    return pair_df, mic_num, dis_num, edges


def load_sims(dataset="v32"):
    """按数据集加载 miRNA /疾病相似度矩阵（v2.0 为制表符分隔且带表头）。"""
    from data_v2 import DATASETS
    cfg = DATASETS[dataset]
    mic_path = cfg["mic_gsm"]
    dis_path = cfg["dis_gsm"]
    mdelim = "," if mic_path.endswith("csv") else "\t"
    ddelim = "," if dis_path.endswith("csv") else "\t"
    mic_sim = np.loadtxt(mic_path, delimiter=mdelim)
    dis_sim = np.loadtxt(dis_path, delimiter=ddelim)
    return mic_sim, dis_sim


def make_cold_folds(entity, mic_num, dis_num, all_pos_edges):
    """实体级 5 折：val = 测试实体的全部正关联 + 同量负例（从全未知对采样）。"""
    positive_set = set(all_pos_edges[:, 0].astype(np.int64) * dis_num
                       + all_pos_edges[:, 1].astype(np.int64))
    pos_flat = np.fromiter(positive_set, dtype=np.int64)
    entities = np.arange(dis_num if entity == "disease" else mic_num)
    outer = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for fold, (dev_idx, test_idx) in enumerate(outer.split(entities), start=1):
        test_entities = set(entities[test_idx].tolist())
        train_entities = set(entities[dev_idx].tolist())
        rng = np.random.RandomState(SEED + fold)

        col = 1 if entity == "disease" else 0
        tr_pos = all_pos_edges[np.isin(all_pos_edges[:, col], list(train_entities))]
        te_pos = all_pos_edges[np.isin(all_pos_edges[:, col], list(test_entities))]

        def pool(eids):
            if entity == "disease":
                cand = (np.arange(mic_num)[:, None] * dis_num
                        + np.array(sorted(eids))[None, :]).reshape(-1)
            else:
                cand = (np.array(sorted(eids))[:, None] * dis_num
                        + np.arange(dis_num)[None, :]).reshape(-1)
            return cand[~np.isin(cand, pos_flat)]

        tr_pool, te_pool = pool(train_entities), pool(test_entities)
        n_tr_neg = min(len(tr_pos), len(tr_pool))
        n_te_neg = min(len(te_pos), len(te_pool))
        tr_neg_flat = rng.choice(tr_pool, size=n_tr_neg, replace=False)
        te_neg_flat = rng.choice(te_pool, size=n_te_neg, replace=False)
        tr_neg = np.stack([tr_neg_flat // dis_num, tr_neg_flat % dis_num], 1).astype(np.int64)
        te_neg = np.stack([te_neg_flat // dis_num, te_neg_flat % dis_num], 1).astype(np.int64)

        all_pairs = np.vstack([tr_pos, tr_neg, te_pos, te_neg])
        labels = np.concatenate([np.ones(len(tr_pos), np.float32),
                                 np.zeros(len(tr_neg), np.float32),
                                 np.ones(len(te_pos), np.float32),
                                 np.zeros(len(te_neg), np.float32)])
        n_tr = len(tr_pos) + len(tr_neg)
        folds.append({
            "fold": fold,
            "train_idx": np.arange(n_tr),
            "val_idx": np.arange(n_tr, len(all_pairs)),
            "all_pairs": all_pairs, "labels": labels,
            "n_train_pos": len(tr_pos), "n_val_pos": len(te_pos),
            "n_train_entity": len(train_entities), "n_val_entity": len(test_entities),
        })
    return folds


def run_cold(entity, cfg_name, cfg, args, device, mic_sim, dis_sim,
             mic_num, dis_num, out_root):
    out_dir = os.path.join(out_root, f"cold_{entity}", cfg_name.replace(" ", "_")
                           .replace("/", "_").replace("(", "").replace(")", ""))
    os.makedirs(out_dir, exist_ok=True)
    folds = make_cold_folds(entity, mic_num, dis_num, args._edges)
    rows = []
    print("\n" + "=" * 70)
    print(f"冷启动 [{entity}] :: {cfg_name}")
    print("=" * 70)
    for fd in folds:
        _, _, fr = train_kan_model(
            mic_sim_gsm=mic_sim, dis_sim_gsm=dis_sim,
            sample_pairs=fd["all_pairs"], sample_labels=fd["labels"],
            mic_n=mic_num, dis_n=dis_num, device=device,
            epochs=args.epochs, lr=args.lr, kan_grid=args.grid, kan_order=3,
            model_class=KANMDPredictorAblation, use_kan=cfg["use_kan"],
            max_moment=cfg["max_moment"], use_fusion=cfg["use_fusion"],
            # ⚠️ 冷启动固定不用病理图像（图像按样本对预生成，冷启动的负例不在其中）。
            # 详见 COLD_CONFIGS 上方的说明。若将来补齐了冷启动样本对的图像特征，
            # 再改为 use_img=cfg.get("use_img", False) 并恢复 "w/o Image Feature" 配置。
            use_global=cfg.get("use_global", False), use_img=False, img_feat=None, img_dim=0,
            bce_weight=0.8, bpr_weight=0.0, triplet_weight=0.2,  # BPR 已移除
            early_stop=True, patience=args.patience, min_epochs=args.min_epochs,
            eval_interval=args.eval_interval,
            inner_val_ratio=args.inner_val_ratio, seed_base=args.seed, gate_sparsity=args.gate_sparsity,
            topk_gate=not args.no_topk, topk=args.topk, gumbel_noise=args.gumbel_noise,
            moment_multihop=args.moment_multihop,
            cv_indices=[(fd["train_idx"], fd["val_idx"])],
            log_out_dir=os.path.join(out_dir, f"fold{fd['fold']}"))
        rows.append({"fold": fd["fold"], "entity": entity, "config": cfg_name,
                     **{k: fr[k][0] for k in ["auc", "aupr", "acc", "precision",
                                              "recall", "f1", "best_epoch"]},
                     "n_train_pos": fd["n_train_pos"], "n_val_pos": fd["n_val_pos"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entity", default="both", choices=["disease", "mirna", "both"])
    ap.add_argument("--dataset", default="v32", choices=["v32", "v20"])
    ap.add_argument("--suite", default="ablation", choices=["full", "ablation"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min_epochs", type=int, default=80,
                    help="保底训练轮数：在此之前不允许早停（门控温度约第 83 轮才退到下限）")
    ap.add_argument("--eval_interval", type=int, default=5)
    ap.add_argument("--inner_val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--gate_sparsity", type=float, default=0.0)
    ap.add_argument("--topk", type=int, default=2, help="每节点保留的阶数")
    ap.add_argument("--no_topk", action="store_true", help="关闭 Top-K，退回全阶 softmax")
    ap.add_argument("--gumbel_noise", type=float, default=0.5, help="训练期 Gumbel 探索噪声")
    ap.add_argument("--moment_multihop", action="store_true",
                    help="多跳矩：第 k 阶矩在 k 跳邻域(A^k)上计算")
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    _, mic_num, dis_num, edges = load_pairs(dataset=args.dataset)
    args._edges = edges
    mic_sim, dis_sim = load_sims(args.dataset)
    device = get_device()

    configs = {"Cold Full Model": COLD_CONFIGS["Cold Full Model"]} \
        if args.suite == "full" else COLD_CONFIGS
    entities = ["disease", "mirna"] if args.entity == "both" else [args.entity]

    # 绝对路径：相对路径会随 CWD 漂移，导致结果写到意外位置
    _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_root = os.path.join(_PKG, "output_v3", f"cold_{args.dataset}")
    os.makedirs(out_root, exist_ok=True)
    frames = []
    for ent in entities:
        for cname, cfg in configs.items():
            frames.append(run_cold(ent, cname, cfg, args, device, mic_sim,
                                   dis_sim, mic_num, dis_num, out_root))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(out_root, f"cold_raw_{args.suite}.csv"), index=False)

    rows = []
    for (ent, cname), g in df.groupby(["entity", "config"]):
        row = {"Entity": ent, "Method": cname}
        for m in ["auc", "aupr", "acc", "precision", "recall", "f1"]:
            v = g[m].values.astype(float)
            row[f"{m.upper()}_mean"] = round(float(v.mean()), 4)
            row[f"{m.upper()}_std"] = round(float(v.std(ddof=1)), 4)
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_root, f"cold_summary_{args.suite}.csv"), index=False)
    print("\n" + "=" * 70)
    print(res.to_string(index=False))
    print(f"-> {out_root}/cold_summary_{args.suite}.csv")
    print("=" * 70)


if __name__ == "__main__":
    main()