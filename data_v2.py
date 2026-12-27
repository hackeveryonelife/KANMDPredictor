"""数据加载（v2）——修复负样本重复导致的跨折泄漏。
"""


import os

import numpy as np
import pandas as pd

from graph_builder import build_view_graphs

DATASETS = {
    "v32": {
        "pairs": "HMDD3.2/all_mirna_disease_pairs.csv",
        "dis_gsm": "HMDD3.2/D_GSM.csv",
        "mic_gsm": "HMDD3.2/M_GSM.csv",
        "img": "HMDD3.2/img_fused_features_HMDDv3.2.npy",
        "name": "HMDD v3.2",
    },
    "v20": {
        "pairs": "HMDD2.0/all_mirna_disease_pairs.csv",
        "dis_gsm": "HMDD2.0/D_GSM.txt",
        "mic_gsm": "HMDD2.0/M_GSM.txt",
        "img": "HMDD2.0/img_fused_features_HMDDv2.0.npy",
        "name": "HMDD v2.0",
    },
}


def load_dataset(key="v32", root=".", seed=42, verbose=True, neg_ratio=1.0):
    """加载数据集并构造训练样本集。
    """

    cfg = DATASETS[key]
    dis_sim = np.loadtxt(os.path.join(root, cfg["dis_gsm"]),
                         delimiter="," if cfg["dis_gsm"].endswith("csv") else "\t")
    mic_sim = np.loadtxt(os.path.join(root, cfg["mic_gsm"]),
                         delimiter="," if cfg["mic_gsm"].endswith("csv") else "\t")
    pair_df = pd.read_csv(os.path.join(root, cfg["pairs"]), header=None)
    mic_num = int(pair_df[0].nunique())
    dis_num = int(pair_df[1].nunique())

    pos_df = pair_df[pair_df[2] == 1]
    neg_df = pair_df[pair_df[2] == 0]
    all_pos = pos_df.values

    # ---- 修复③：负例去重 + 剔除与正例冲突 ----
    n_neg_raw = len(neg_df)
    neg_df = neg_df.drop_duplicates(subset=[0, 1])
    pos_keys = set(map(tuple, all_pos[:, :2]))
    neg_df = neg_df[[tuple(r[:2]) not in pos_keys for r in neg_df.values]]
    all_neg = neg_df.values
    if verbose:
        print(f"[{cfg['name']}] 负例去重: {n_neg_raw} -> {len(all_neg)} 行")

    all_pos_edges = np.array([[int(m) - 1, int(d) - 1] for m, d, _ in all_pos],
                             dtype=np.int64)
    md_adj = np.zeros((mic_num, dis_num), dtype=np.float32)
    for m, d, lab in pair_df.values:
        md_adj[int(m) - 1, int(d) - 1] = lab

    # 负例抽样（只用去重后的唯一负例）
    # ratio=1.0 -> 1:1 平衡；ratio=10.0 -> 1:10 不平衡。
    # 注意：可用负例不足时退化为全量，并给出提示（避免静默改变比例）。
    rng = np.random.RandomState(seed)
    n_neg_want = int(round(len(all_pos) * neg_ratio))
    if n_neg_want <= len(all_neg):
        sampled_neg = all_neg[rng.choice(len(all_neg), n_neg_want, replace=False)]
        balanced = np.concatenate([all_pos, sampled_neg], axis=0)
    else:
        if verbose:
            print(f"[warn] 唯一负例仅 {len(all_neg)} 个，"
                  f"不足请求的 {n_neg_want}，退化为全量负例"
                  f"（实际比例 1:{len(all_neg)/max(1,len(all_pos)):.2f}）")
        balanced = np.concatenate([all_pos, all_neg], axis=0)

    sample_pairs = np.array([[int(m) - 1, int(d) - 1] for m, d, _ in balanced],
                            dtype=np.int64)
    sample_labels = np.array(balanced[:, 2], dtype=np.float32)

    # ---- 校验：同一 (m,d) 不得出现多次 ----
    keys = sample_pairs[:, 0].astype(np.int64) * dis_num + sample_pairs[:, 1]
    n_dup = len(keys) - len(np.unique(keys))
    assert n_dup == 0, f"平衡样本集仍有 {n_dup} 个重复对"
    if verbose:
        n_pos = int(sample_labels.sum())
        print(f"[{cfg['name']}] 样本 {len(sample_labels)} "
              f"(正 {n_pos} / 负 {len(sample_labels)-n_pos}, "
              f"比例 1:{max(1,(len(sample_labels)-n_pos))/max(1,n_pos):.1f}), "
              f"重复对 {n_dup} | 实体 miRNA {mic_num} / disease {dis_num}")

    # 全量关联图（仅供 case study / t-SNE 等部署语义用途，训练仍逐折无泄漏重建）
    mic_feat, dis_feat, adj_mic, adj_dis, adj_md = build_view_graphs(
        all_pos_edges, mic_sim, dis_sim, mic_num, dis_num, knn_k=20, gsm_weight=0.7)

    img_feat, use_img, img_dim = None, False, 0
    try:
        img_feat = np.load(os.path.join(root, cfg["img"]),
                           allow_pickle=True).astype(float)
        use_img, img_dim = True, img_feat.shape[1]
        if verbose:
            print(f"[{cfg['name']}] 病理图像特征 {img_feat.shape}")
    except Exception as e:
        if verbose:
            print(f"[{cfg['name']}] 未找到图像特征: {e}")

    return {
        "name": cfg["name"],
        "mic_sim_gsm": mic_sim, "dis_sim_gsm": dis_sim,
        "sample_pairs": sample_pairs, "sample_labels": sample_labels,
        "mic_n": mic_num, "dis_n": dis_num,
        "mic_feat": mic_feat, "dis_feat": dis_feat,
        "adj_mic": adj_mic, "adj_dis": adj_dis, "adj_md": adj_md,
        "img_feat": img_feat, "use_img": use_img, "img_dim": img_dim,
        "md_adj": md_adj, "all_pos_edges": all_pos_edges,
    }