# -*- coding: utf-8 -*-
"""案例研究（case study）v3 —— 适配 Top-K 稀疏门控版模型
=========================================================
为什么需要新脚本：旧的 case_study.py / case_study_v2.py 接的是改造前的模型
（kan_model_ablation + output_ablation*/），而现在的权重在 output_v2/ 下、
模型类是 kan_model_ablation_v2，且矩分支用了 Top-K 门控，旧脚本读不出
moment_importance（v2 里已无该属性，改为读门控权重）。
"""

import argparse
import csv
import os
import warnings

import matplotlib
matplotlib.use('Agg')          # 无窗口环境也能存图
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from data_v2 import load_dataset
from kan_model_ablation_v2 import KANMDPredictorAblation
from gpu_utils import get_device


def load_name_maps(dataset="v32"):
    """把 id 映射到可读名称。v3.2 与 v2.0 的名称文件格式不同。
    """

    if dataset == "v32":
        mic_df = pd.read_csv("HMDD3.2/miRNA number.csv", header=None,
                             names=["id", "name"], dtype=str)
        dis_df = pd.read_csv("HMDD3.2/disease name.csv", header=None,
                             names=["id", "name"], dtype=str,
                             engine="python", on_bad_lines="skip")
        mic_rows = mic_df[mic_df["id"].str.match(r"^\d+$", na=False)].copy()
        dis_rows = dis_df[dis_df["id"].str.match(r"^\d+$", na=False)].copy()
        # ⚠️ 2026-10-12 修复：这两个 csv 的 id 是 **1-based**（1..788 / 1..374），
        # 而模型内部用 **0-based**（0..787 / 0..373）。原来直接拿文件 id 当键，
        # 导致所有实体都查不到名字，Top20 里全是 "miRNA#0"。这里统一减 1。
        mirna_map = dict(zip(mic_rows["id"].astype(int) - 1,
                             mic_rows["name"].str.strip()))
        disease_map = dict(zip(dis_rows["id"].astype(int) - 1,
                               dis_rows["name"].str.strip()))
    else:
        mirna_df = pd.read_csv("HMDD2.0/miRNA_name.csv").dropna()
        disease_df = pd.read_csv("HMDD2.0/disease_name.csv").dropna()
        mirna_map = dict(zip(mirna_df["id"].astype(int),
                             mirna_df["miRNA"].astype(str).str.strip()))
        disease_df["disease_clean"] = disease_df["disease"].astype(str).str.strip(r"[]'\" ")
        disease_map = dict(zip(disease_df["id"].astype(int), disease_df["disease_clean"]))
    print(f"名称映射：miRNA {len(mirna_map)} 个，疾病 {len(disease_map)} 个")
    return mirna_map, disease_map


def find_ckpt(dataset="v32"):
    """在 output_v2/ablation_<ds>/Full_Model/ 下找验证 AUC 最高的折权重。
    """

    _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = os.path.join(_PKG, "output_v3", f"ablation_{dataset}", "Full_Model")
    cands = []
    for i in range(1, 6):
        p = os.path.join(base, f"fold{i}_model.pth")
        info = os.path.join(base, f"fold{i}_info.csv")
        if os.path.exists(p) and os.path.exists(info):
            df = pd.read_csv(info)
            # 列名在不同版本间可能是 test_auc 或 auc
            auc = float(df["test_auc"].iloc[0]) if "test_auc" in df.columns else (
                  float(df["auc"].iloc[0]) if "auc" in df.columns else 0.0)
            cands.append((auc, i, p))
    if not cands:
        # 退化：兼容旧式model.pth
        alt = os.path.join(base, "model.pth")
        if os.path.exists(alt):
            print(f"[warn] 未找到 fold*_info.csv，回退到 {alt}")
            return alt, -1, 0.0
        raise FileNotFoundError(f"找不到模型权重，请先跑消融：{base}")
    cands.sort(reverse=True)
    auc, fold, path = cands[0]
    print(f"选用 Fold{fold}（验证 AUC={auc:.4f}）作为案例研究模型")
    return path, fold, auc


def load_best_model(data, model_path, dataset, device):
    model = KANMDPredictorAblation(
        mic_dim=data["mic_feat"].shape[1],
        dis_dim=data["dis_feat"].shape[1],
        hidden_dim=128, grid=7, order=3,
        max_moment=1, use_img=data["use_img"], img_dim=data["img_dim"],
        use_kan=True, use_fusion=False, use_global=False,
        topk_gate=True, topk=2,
    ).to(device)
    sd = torch.load(model_path, map_location=device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # 允许门控相关的形状差异：Top-K 门控可能引入/移除少量参数
    if missing:
        print(f"[warn] 缺失参数(已用初始化值): {missing}")
    if unexpected:
        print(f"[warn] 多余参数(已忽略): {unexpected}")
    model.eval()
    return model


def predict_all_pairs(model, data, device, batch_size=8192):
    mic_n, dis_n = data["mic_n"], data["dis_n"]
    m_idx, d_idx = np.meshgrid(np.arange(mic_n), np.arange(dis_n), indexing='ij')
    all_pairs = np.stack([m_idx.ravel(), d_idx.ravel()], axis=1).astype(np.int64)

    mic_feat = torch.FloatTensor(data["mic_feat"]).to(device)
    dis_feat = torch.FloatTensor(data["dis_feat"]).to(device)
    adj_mic = data["adj_mic"].to(device)
    adj_dis = data["adj_dis"].to(device)
    adj_md = data["adj_md"].to(device)
    # 图像特征是 pair-level 的，全量笛卡尔积没有对应样本行 → 传 None，
    # 模型内部零填充；不影响节点嵌入与候选排序。
    img_feat = None

    logits_all, mic_emb, dis_emb = [], None, None
    with torch.no_grad():
        # 先单独跑一次拿嵌入（只需一张极小的 dummy 批次）
        dummy = torch.LongTensor([[0, 0]]).to(device)
        _, mic_emb, dis_emb = model(mic_feat, dis_feat, adj_mic, adj_dis,
                                    adj_md, mic_n, dis_n,
                                    pairs=dummy, img_feat=img_feat)
        total = len(all_pairs)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            bp = torch.LongTensor(all_pairs[start:end]).to(device)
            lg, _, _ = model(mic_feat, dis_feat, adj_mic, adj_dis,
                             adj_md, mic_n, dis_n, pairs=bp, img_feat=img_feat)
            logits_all.append(torch.sigmoid(lg).cpu().numpy())
            del lg, bp
            if (start // batch_size) % 50 == 0:
                print(f"  预测 {end}/{total} ({100*end/total:.1f}%)")
    probs = np.concatenate(logits_all)
    return all_pairs, probs, mic_emb.cpu().numpy(), dis_emb.cpu().numpy()


def collect_moment_importance(model, data, device, topk=2):
    """前向一次，读取各 AdaptiveMMConv 模块的平均门控权重。
    """

    mic_feat = torch.FloatTensor(data["mic_feat"]).to(device)
    dis_feat = torch.FloatTensor(data["dis_feat"]).to(device)
    dummy = torch.LongTensor([[0, 0]]).to(device)
    with torch.no_grad():
        model(mic_feat, dis_feat, data["adj_mic"].to(device),
              data["adj_dis"].to(device), data["adj_md"].to(device),
              data["mic_n"], data["dis_n"], pairs=dummy, img_feat=None)
    rows = []
    for name, mod in model.named_modules():
        if hasattr(mod, "last_gate_distribution") and mod.max_moment > 1:
            w = mod.last_gate_distribution().cpu().numpy()
            for k in range(mod.max_moment):
                rows.append({"module": name, "moment_order": k + 1,
                             "mean_weight": float(w[k])})
    return pd.DataFrame(rows)


def _tsne2d(emb, perplexity=30, seed=42):
    """降维到 2 维；样本太少时自动调低perplexity 避免报错。"""
    n = len(emb)
    perp = max(5.0, min(perplexity, (n - 1) / 3.0))
    return TSNE(n_components=2, init="pca", perplexity=perp,
                random_state=seed).fit_transform(emb)


def plot_tsne(mic_emb, dis_emb, mic_map, dis_map, out_prefix,
              deg_mic=None, deg_dis=None, pair_x=None, pair_y=None,
              dataset="v32"):
    """miRNA / 疾病嵌入 t-SNE，**各自独立成图**（_fig_tsne_mirna / _disease）。
    """

    plt.rcParams["font.family"] = "DejaVu Sans"

    deg_specs = [
        (mic_emb, deg_mic, "miRNA", mic_map, 12, "mirna"),
        (dis_emb, deg_dis, "Disease", dis_map, 12, "disease"),
    ]
    for emb, deg, name, maps, topk_lbl, suffix in deg_specs:
        emb = np.asarray(emb, dtype=float)
        if len(emb) < 10:
            print(f"  [skip] {name} 节点过少")
            continue
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        emb2 = _tsne2d(emb)
        if deg is None or len(deg) != len(emb):
            color, cbl = "#378ADD", None
        else:
            color = np.log1p(np.asarray(deg, dtype=float))
            cbl = "log(1 + #associations)"
        sc = ax.scatter(emb2[:, 0], emb2[:, 1], s=11, alpha=0.68, c=color,
                        cmap="viridis" if cbl else None,
                        vmin=None if cbl else None)
        if deg is not None and len(deg) == len(emb):
            cand = np.argsort(-np.asarray(deg, dtype=float))
        else:
            cand = np.argsort(-np.linalg.norm(emb2 - emb2.mean(0), axis=1))
        span = float(np.max(emb2.max(0) - emb2.min(0)))
        min_d = span * 0.13
        chosen = []
        for i in cand:
            if all(np.linalg.norm(emb2[i] - emb2[j]) > min_d for j in chosen):
                chosen.append(int(i))
            if len(chosen) >= topk_lbl:
                break
        x_lo, x_hi = float(emb2[:, 0].min()), float(emb2[:, 0].max())
        y_lo, y_hi = float(emb2[:, 1].min()), float(emb2[:, 1].max())
        xw = max(x_hi - x_lo, 1e-9)
        yw = max(y_hi - y_lo, 1e-9)
        for i in chosen:
            lbl = maps.get(int(i), f"#{int(i)}")
            # 靠右/靠上的点让标签朝反方向延伸，避免压住色条或跑出画布
            xr = (emb2[i, 0] - x_lo) / xw
            yr = (emb2[i, 1] - y_lo) / yw
            ha = "right" if xr > 0.86 else "left"
            dx = -4 if ha == "right" else 4
            dy = -7 if yr > 0.93 else 4
            ax.annotate(lbl[:18], (emb2[i, 0], emb2[i, 1]), fontsize=7.0,
                        xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="bottom" if dy > 0 else "top",
                        color="#1a1a1a",
                        path_effects=[pe.withStroke(linewidth=2.2,
                                                    foreground="white")])
        ax.set_title(f"{name} embedding (t-SNE, n={len(emb)}, {dataset})",
                     fontsize=12)
        if cbl:
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label(cbl, fontsize=8)
            cb.ax.tick_params(labelsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.tight_layout()
        plt.savefig(f"{out_prefix}_fig_tsne_{suffix}.png", dpi=300,
                    bbox_inches="tight")
        plt.savefig(f"{out_prefix}_fig_tsne_{suffix}.pdf",
                    bbox_inches="tight")
        plt.close()
        print(f"  -> {out_prefix}_fig_tsne_{suffix}.png / .pdf")


def plot_moment_importance(df, out_prefix, dataset):
    if df.empty:
        print("  [warn] 无门控数据，跳过阶重要性图")
        return
    plt.rcParams['font.family'] = 'DejaVu Sans'
    piv = df.pivot_table(index="moment_order", columns="module",
                         values="mean_weight")
    # 求平均：不同模块（mic/dis/md1/md2）应学出相似的阶偏好
    avg = piv.mean(axis=1)
    uniform = 1.0 / len(avg)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(avg.index.astype(str), avg.values,
                  color=["#D85A30" if v > uniform else "#B5D4F4"
                         for v in avg.values])
    ax.axhline(uniform, ls="--", c="#888780",
               label=f"uniform baseline (1/K={uniform:.3f})")
    ax.set_xlabel("Moment order k")
    ax.set_ylabel("Mean gate weight")
    ax.set_title(f"Moment-order importance ({dataset}, Top-K gate)",
                 fontsize=12)
    ax.legend(fontsize=9)
    for b, v in zip(bars, avg.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_fig_moment_importance.png", dpi=180)
    plt.close()
    print(f"  -> {out_prefix}_fig_moment_importance.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="v32", choices=["v32", "v20"])
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=8192)
    ap.add_argument("--top20", type=int, default=20)
    args = ap.parse_args()

    device = get_device()
    print(f"设备: {device} | 数据集: {args.dataset}")

    data = load_dataset(args.dataset)
    mic_map, dis_map = load_name_maps(args.dataset)
    ckpt, fold, auc = find_ckpt(args.dataset)
    model = load_best_model(data, ckpt, args.dataset, device)

    print("\n>>> 提取各阶门控权重")
    mi_df = collect_moment_importance(model, data, device, topk=args.topk)
    if len(mi_df):
        print(mi_df.groupby("moment_order")["mean_weight"].mean()
              .round(4).to_string())
    else:
        print("    [跳过] 主模型仅保留一阶邻域聚合（高阶矩 K>=2 已按统计检验删除），"
              "\n           无多阶门控权重可展示。")

    # ---- 全量预测 ----
    print("\n>>> 全量候选对预测")
    pairs, probs, mic_emb, dis_emb = predict_all_pairs(
        model, data, device, batch_size=args.batch_size)

    suffix = "" if args.dataset == "v32" else f"_{args.dataset}"
    _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(_PKG, "output_v3", f"case{suffix}")
    os.makedirs(out, exist_ok=True)

    # 全量预测表（分块写，避免内存峰值）
    full_csv = os.path.join(out, "all_pairs_prediction.csv")
    print(f"\n>>> 写全量预测表-> {full_csv}")
    names_m = np.array([mic_map.get(int(i), f"miRNA#{int(i)}")
                        for i in pairs[:, 0]])
    names_d = np.array([dis_map.get(int(i), f"disease#{int(i)}")
                        for i in pairs[:, 1]])
    with open(full_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["miRNA_id", "miRNA", "disease_id", "disease", "score"])
        for i in range(len(pairs)):
            w.writerow([pairs[i, 0], names_m[i], pairs[i, 1],
                        names_d[i], f"{probs[i]:.6f}"])

    # ---- Top20 候选（每个 miRNA 得分最高的 20 个疾病）----
    top_csv = os.path.join(out, "top20_candidates.csv")
    print(f">>> 写 Top{args.top20} 候选 -> {top_csv}")
    # ⚠️ 2026-10-12 修复了两个 bug：
    #   ① 原写法 np.argsort(-probs).reshape(mic_n, dis_n) 是**全局排序后再切块**，
    #      行 mi 拿到的不是"该 miRNA 的排序"，而是全局排名第 mi*dis_n 起的块，
    #      结果 Top20 全挤在少数几个 miRNA 上、疾病还重复。
    #      正确做法：先 reshape 成 (mi, dis) 矩阵，再**按行(axis=1)**排序。
    #   ② 原写法用 names_m[mi] / names_d[di] 取名字，但 names_* 是"按样本对"
    #      构建的数组（长度 = 全量对数），拿 miRNA/疾病 id 去索引必然错位。
    #      正确做法：直接查 mic_map / dis_map。
    score_mat = probs.reshape(data["mic_n"], data["dis_n"])
    order = np.argsort(-score_mat, axis=1)
    rows = []
    for mi in range(data["mic_n"]):
        for rank, di in enumerate(order[mi][:args.top20], start=1):
            di = int(di)
            rows.append({
                "miRNA_id": mi, "miRNA": mic_map.get(mi, f"miRNA#{mi}"),
                "rank": rank, "disease_id": di,
                "disease": dis_map.get(di, f"disease#{di}"),
                "score": float(score_mat[mi, di]),
            })
    pd.DataFrame(rows).to_csv(top_csv, index=False, encoding="utf-8")

    # ---- 阶重要性表（主模型为一阶时为空表，跳过）----
    if len(mi_df):
        mi_df.to_csv(os.path.join(out, "moment_importance.csv"),
                     index=False, encoding="utf-8")

    # ---- sanity check：已知正关联对的分数分布 ----
    pos = data["all_pos_edges"]
    pos_scores = probs[pos[:, 0] * data["dis_n"] + pos[:, 1]]
    # 简洁可解释的 sanity check：随机负例的分数均值 vs 已知正例的分数均值。
    # 正例均值应显著高于全量均值，否则说明模型/权重加载有问题。
    summary = pd.DataFrame([{
        "dataset": args.dataset, "fold_used": fold, "val_auc_of_fold": auc,
        "n_pairs_scored": len(probs), "n_known_pos": len(pos_scores),
        "known_pos_mean_score": round(float(pos_scores.mean()), 4),
        "known_pos_median_score": round(float(np.median(pos_scores)), 4),
        "all_pairs_mean_score": round(float(probs.mean()), 4),
        "pos_minus_all_gap": round(float(pos_scores.mean() - probs.mean()), 4),
    }])
    summary.to_csv(os.path.join(out, "case_summary.csv"),
                   index=False, encoding="utf-8")
    print("\n>>> sanity check:")
    print(summary.to_string(index=False))

    # ---- 实体度数（已知关联数），用于 t-SNE 着色 ----
    pos_edges = data["all_pos_edges"]
    deg_mic = np.bincount(pos_edges[:, 0], minlength=data["mic_n"])
    deg_dis = np.bincount(pos_edges[:, 1], minlength=data["dis_n"])

    # ---- 采样 pair 表示，供 t-SNE 看正负可分性 ----
    rng = np.random.RandomState(42)
    n_s = min(2000, len(pos_edges))
    pos_idx = rng.choice(len(pos_edges), n_s, replace=False)
    pos_s = pos_edges[pos_idx]
    # 负例：从已知正例中随机替换其中一个实体，构造未见过的配对
    neg_s = pos_s.copy()
    flip = rng.rand(len(neg_s)) < 0.5
    neg_s[flip, 0] = rng.randint(0, data["mic_n"], int(flip.sum()))
    neg_s[~flip, 1] = rng.randint(0, data["dis_n"], int((~flip).sum()))
    pair_arr = np.concatenate([pos_s, neg_s], axis=0)
    pair_lab = np.concatenate([np.ones(len(pos_s), dtype=int),
                               np.zeros(len(neg_s), dtype=int)])
    me = np.asarray(mic_emb, dtype=float)
    de = np.asarray(dis_emb, dtype=float)
    pair_x = np.concatenate([me[pair_arr[:, 0]], de[pair_arr[:, 1]]], axis=1)
    print(f">>> pair 表示采样: pos={len(pos_s)} neg={len(neg_s)} "
          f"dim={pair_x.shape[1]}")

    # ---- 落盘嵌入（供 plotting/ 里的绘图脚本复用）----
    np.savez_compressed(
        os.path.join(out, "case_embeddings.npz"),
        mic_emb=me, dis_emb=de,
        deg_mic=deg_mic, deg_dis=deg_dis,
        pair_x=pair_x.astype(np.float32), pair_y=pair_lab,
        probs=probs.astype(np.float32),
        pairs=pairs.astype(np.int32))
    print(f">>> 嵌入已保存 -> {out}/case_embeddings.npz")

    # ---- 图 ----
    print("\n>>> 画图")
    plot_tsne(mic_emb, dis_emb, mic_map, dis_map, os.path.join(out, "case"),
              deg_mic=deg_mic, deg_dis=deg_dis,
              pair_x=pair_x, pair_y=pair_lab, dataset=args.dataset)
    if len(mi_df):
        plot_moment_importance(mi_df, os.path.join(out, "case"), args.dataset)
    else:
        print("    [skip] case_fig_moment_importance：主模型为一阶，无多阶权重图")

    print(f"\n完成。产出目录: {out}/")


if __name__ == "__main__":
    main()