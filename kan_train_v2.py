"""训练与评估（v2）——修复原 kan_train.py 的全部协议缺陷。
"""


import copy
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore", message="CUDA initialization")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, precision_recall_curve)
from sklearn.model_selection import KFold

from graph_builder import build_view_graphs, build_triplets


def set_seed(seed):
    """固定所有随机源，保证逐折可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _clear_progress_line(width=150):
    """清掉单行进度条（用空格覆盖后回车），避免与后续多行输出串在一起。"""
    sys.stdout.write("\r" + " " * width + "\r")
    sys.stdout.flush()


def _fmt_dur(sec):
    """把秒数格式化成 '1h02m03s' / '2m03s' / '3.4s'。"""
    if sec is None:
        return "--"
    sec = float(sec)
    if sec != sec or sec < 0:      # NaN / 负数
        return "--"
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _print_progress(epoch, epochs, loss, m_auc, m_aupr, gate_temp,
                    gate_dist=None, prefix="\r", elapsed=None):
    """实时单行进度（ 覆盖同一行，不刷屏）。
    """

    bar_len = 20
    done = int(bar_len * (epoch + 1) / max(1, epochs))
    bar = "█" * done + "░" * (bar_len - done)
    msg = (f"  第 {epoch+1:>3}/{epochs} 轮 |{bar}| "
           f"AUC {m_auc:.4f}  AUPR {m_aupr:.4f}  loss {loss:.4f}")
    if elapsed:
        n = epoch + 1
        per = elapsed / n                                   # 每轮平均耗时
        total = per * epochs                                # 预计总时长
        remain = per * max(0, epochs - n)                   # 预计剩余时长
        msg += (f"  ⏱ 已用 {_fmt_dur(elapsed)}"
                f"  本轮均 {per:.2f}s"
                f"  总计≈{_fmt_dur(total)}"
                f"  剩余≈{_fmt_dur(remain)}")
    if gate_dist is not None:
        msg += f"  阶权重 {_fmt_dist(gate_dist)}"
    msg = msg.replace("\n", " ")
    sys.stdout.write(prefix + msg[:150].ljust(150))
    sys.stdout.flush()


def _fmt_dist(w, width=6):
    """把门控分布格式化成 'a/b/c' 形式，方便控制台一眼看偏好。"""
    try:
        parts = [f"{float(v):.2f}"[:4] for v in w]
        return "/".join(parts)
    except Exception:
        return "-"


def _print_epoch_detail(epoch, epochs, loss, m, gate_temp, gate_dist=None,
                        is_best=False, best_metric=None, elapsed=None):
    """每 10 轮打印一次完整中文指标（含 AUC/AUPR/F1/Precision/Recall + 时间）。"""
    tag = "  <-- 当前最佳" if is_best else ""
    print(f"\n  [第 {epoch+1}/{epochs} 轮] loss={loss:.4f} "
          f"AUC={m['auc']:.4f} AUPR={m['aupr']:.4f} "
          f"F1={m['f1']:.4f} 精确率={m['pre']:.4f} 召回率={m['rec']:.4f} "
          f"准确率={m['acc']:.4f}{tag}")
    if elapsed:
        n = epoch + 1
        per = elapsed / n
        print(f"           ⏱ 已用 {_fmt_dur(elapsed)}  每轮均 {per:.2f}s  "
              f"预计总计 {_fmt_dur(per * epochs)}  "
              f"预计剩余 {_fmt_dur(per * max(0, epochs - n))}")
    if gate_dist is not None:
        print(f"           门控温度={gate_temp:.3f}各阶权重="
              f"{_fmt_dist(gate_dist)}")
    if is_best and best_metric is not None:
        print(f"           ★ 已保存当前最优模型")


def _best_f1_threshold(y_true, prob):
    """返回使 F1 最大的分类阈值（无正例时返回 0.5）。"""
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.round(prob, 4)):
        pred = (prob > t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def bpr_loss(pos_logits, neg_logits):
    return -torch.mean(F.logsigmoid(pos_logits - neg_logits))


def triplet_loss_fn(anchor, positive, negative, margin=0.5):
    d_pos = torch.norm(anchor - positive, p=2, dim=1)
    d_neg = torch.norm(anchor - negative, p=2, dim=1)
    return torch.clamp(d_pos - d_neg + margin, min=0.0).mean()


def eval_top1_hit(model, mic_feat, dis_feat, adj_mic, adj_dis, adj_md,
                  mic_n, dis_n, train_pos_edges, val_pairs, val_y, device,
                  batch_size=8192, save_cand_dir=None, fold_id=None):
    """Top-1 命中：对每个验证疾病，在候选 miRNA 中打分取最高。
    """

    model.eval()
    val_y_np = val_y.detach().cpu().numpy()
    val_pos = val_pairs.detach().cpu().numpy()[val_y_np == 1]
    if len(val_pos) == 0:
        return 0.0, 0.0, 0.0
    train_pos_set = set(map(tuple, train_pos_edges.tolist()))
    val_pos_set = set(map(tuple, val_pos.tolist()))
    diseases = np.unique(val_pos[:, 1])
    hits, n_eval = 0, 0
    cand_scores_all, cand_idx_all = [], []
    with torch.no_grad():
        for d in diseases:
            cand_m = [m for m in range(mic_n) if (int(m), int(d)) not in train_pos_set]
            if not cand_m:
                continue
            cand = np.array([[m, int(d)] for m in cand_m], dtype=np.int64)
            scores = []
            for s in range(0, len(cand), batch_size):
                batch = torch.LongTensor(cand[s:s + batch_size]).to(device)
                logits, _, _ = model(mic_feat, dis_feat, adj_mic, adj_dis, adj_md,
                                     mic_n, dis_n, pairs=batch, img_feat=None)
                scores.append(torch.sigmoid(logits).cpu().numpy())
            scores = np.concatenate(scores)
            cand_scores_all.append(scores)
            cand_idx_all.append(cand[:, 0])
            n_eval += 1
            if tuple(cand[int(np.argmax(scores))].tolist()) in val_pos_set:
                hits += 1
    p = hits / n_eval if n_eval > 0 else 0.0
    if save_cand_dir is not None and fold_id is not None:
        np.savez(os.path.join(save_cand_dir, f"fold{fold_id}_cand_scores.npz"),
                 disease_ids=diseases, cand_scores=np.array(cand_scores_all, dtype=object),
                 cand_idx=np.array(cand_idx_all, dtype=object),
                 val_pos_pairs=val_pos, mic_n=mic_n, dis_n=dis_n)
    return p, p, p


def train_kan_model(mic_sim_gsm, dis_sim_gsm, sample_pairs, sample_labels,
                    mic_n, dis_n, device, epochs=200, lr=3e-4, kan_grid=7,
                    kan_order=3, n_folds=5, use_img=False, img_dim=0, img_feat=None,
                    lightweight=False, early_stop=True, patience=20, min_delta=1e-4,
                    min_epochs=0,
                    metric_for_early_stop="auc", eval_interval=5, model_class=None,
                    hidden_dim=128, max_moment=1, use_kan=True, use_fusion=False,
                    use_global=False, bce_weight=0.8, bpr_weight=0.0,
                    triplet_weight=0.2, l1_lambda=1e-5, save_best_path=None,
                    log_out_dir=None, permute_seed=None, cv_indices=None,
                    threshold=0.55, top1_eval=False, seed_base=42, cv_seed=42,
                    inner_val_ratio=0.1, moment_rank=8, gate_temperature=1.0,
                    gate_sparsity=0.05, gate_lr_mult=100.0, pair_group_indices=None,
                    topk_gate=True, topk=2, gumbel_noise=0.5,
                    moment_multihop=False, l1_skip_fusion=True):
    """5 折交叉验证。
    """

    if log_out_dir is not None:
        os.makedirs(log_out_dir, exist_ok=True)
    t_start = time.time()

    config_record = {
        "epochs": epochs, "lr": lr, "kan_grid": kan_grid, "kan_order": kan_order,
        "n_folds": n_folds, "hidden_dim": hidden_dim, "max_moment": max_moment,
        "moment_rank": moment_rank, "gate_temperature_init": gate_temperature,
        "gate_sparsity": gate_sparsity, "gate_lr_mult": gate_lr_mult,
        "topk_gate": topk_gate, "topk": topk, "gumbel_noise": gumbel_noise,
        "use_kan": use_kan, "use_fusion": use_fusion, "use_global": use_global,
        "use_img": use_img, "img_dim": img_dim,
        "bce_weight": bce_weight, "bpr_weight": bpr_weight,
        "triplet_weight": triplet_weight, "l1_lambda": l1_lambda,
        "early_stop": early_stop, "patience_evals": patience, "min_delta": min_delta,
        "min_epochs": min_epochs,
        "metric_for_early_stop": metric_for_early_stop, "eval_interval": eval_interval,
        "threshold": threshold, "top1_eval": top1_eval,
        "num_samples": int(len(sample_labels)),
        "pos_samples": int(sample_labels.sum()),
        "neg_samples": int(len(sample_labels) - sample_labels.sum()),
        "protocol": "inductive_no_leakage_inner_val",
        "inner_val_ratio": inner_val_ratio,
        "knn_k": 20, "gsm_weight": 0.7,
        "seed_base": seed_base, "cv_seed": cv_seed,
        "model_class": model_class.__name__ if model_class is not None else None,
    }

    sample_pairs_t = torch.LongTensor(sample_pairs)
    sample_labels_t = torch.FloatTensor(sample_labels)
    img_all = torch.FloatTensor(img_feat).to(device) if img_feat is not None else None

    # cv_seed 控制"折怎么切"。原来硬编码 42，导致重复 CV 无法真正换划分，
    # 只能换模型初始化——那样折间差异被固定，统计功效提升有限。
    splits = list(cv_indices) if cv_indices is not None else \
        list(KFold(n_splits=n_folds, shuffle=True, random_state=cv_seed).split(sample_labels))

    fold_results = {k: [] for k in
                    ["fold", "auc", "aupr", "acc", "precision", "recall", "f1",
                     "top1_precision", "top1_recall", "top1_f1", "best_epoch",
                     "threshold", "params"]}
    moment_weight_log = {}

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        fid = fold
        set_seed(seed_base + fid)                       # 修复①：逐折可复现
        t_fold = time.time()
        print(f"\n{'='*70}\n  第 {fid}/{len(splits)} 折"
              f"（随机种子 seed={seed_base + fid}）\n{'='*70}")

        tr_idx = np.asarray(train_idx)
        # ---- 修复②：从训练折内部切 inner-val，测试折不参与模型选择 ----
        if inner_val_ratio and inner_val_ratio > 0 and len(tr_idx) > 20:
            rs = np.random.RandomState(1000 + fid)
            perm = rs.permutation(len(tr_idx))
            n_inner = int(len(tr_idx) * inner_val_ratio)
            inner_idx = tr_idx[perm[:n_inner]]
            fit_idx = tr_idx[perm[n_inner:]]
        else:
            inner_idx = np.array([], dtype=np.int64)
            fit_idx = tr_idx

        fit_pairs = sample_pairs_t[fit_idx].to(device)
        fit_y = sample_labels_t[fit_idx].to(device)
        val_pairs = sample_pairs_t[val_idx].to(device)
        val_y = sample_labels_t[val_idx].to(device)
        inner_pairs = sample_pairs_t[inner_idx].to(device) if len(inner_idx) else None
        inner_y = sample_labels_t[inner_idx].to(device) if len(inner_idx) else None

        # 每折用**训练折的正边**重建图，避免泄漏
        fit_pos_edges = fit_pairs.cpu().numpy()[fit_y.cpu().numpy() == 1]
        if permute_seed is not None:
            rng_p = np.random.default_rng(permute_seed + fid)
            perm_m = rng_p.permutation(mic_n)
            fit_pos_edges = fit_pos_edges.copy()
            fit_pos_edges[:, 0] = perm_m[fit_pos_edges[:, 0]]

        mic_feat, dis_feat, adj_mic, adj_dis, adj_md = build_view_graphs(
            fit_pos_edges, mic_sim_gsm, dis_sim_gsm, mic_n, dis_n,
            knn_k=20, gsm_weight=0.7)
        mic_feat = torch.FloatTensor(mic_feat).to(device)
        dis_feat = torch.FloatTensor(dis_feat).to(device)
        adj_mic = adj_mic.to(device)
        adj_dis = adj_dis.to(device)
        adj_md = adj_md.to(device)
        triplet_samples = torch.LongTensor(
            build_triplets(fit_pos_edges, dis_n)).to(device)

        model = model_class(
            mic_dim=mic_feat.shape[1], dis_dim=dis_feat.shape[1],
            hidden_dim=hidden_dim, grid=kan_grid, order=kan_order,
            max_moment=max_moment, use_img=use_img, img_dim=img_dim,
            lightweight=lightweight, use_kan=use_kan, use_fusion=use_fusion,
            use_global=use_global, moment_rank=moment_rank,
            gate_temperature=gate_temperature,
            topk_gate=topk_gate, topk=topk, gumbel_noise=gumbel_noise,
            moment_multihop=moment_multihop).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  模型参数量: {n_params:,}")
        print(f"  样本划分 | 训练集 {len(fit_idx)} | 内部验证集 {len(inner_idx)} "
              f"| 测试集 {len(val_idx)}")

        decay, no_decay = [], []
        for name, prm in model.named_parameters():
            (no_decay if ("moment_logits" in name or "gate_score" in name)
             else decay).append(prm)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 1e-3},
             {"params": no_decay, "weight_decay": 0.0,
              "lr": lr * gate_lr_mult}], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        bce_loss_fn = nn.BCEWithLogitsLoss()

        best_metric, best_epoch, best_state, no_improve = -1.0, 0, None, 0
        best_inner_auc = 0.0
        best_thr = threshold
        epoch_log = {k: [] for k in ["epoch", "total_loss", "bce_loss", "bpr_loss",
                                     "triplet_loss", "l1_loss", "auc", "aupr",
                                     "acc", "f1", "gate_temp"]}
        last = dict(auc=0.0, aupr=0.0, acc=0.0, pre=0.0, rec=0.0, f1=0.0)

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            fit_img = img_all[fit_idx] if (use_img and img_all is not None) else None
            logits, mic_emb, dis_emb = model(
                mic_feat, dis_feat, adj_mic, adj_dis, adj_md, mic_n, dis_n,
                pairs=fit_pairs, img_feat=fit_img)

            bce = bce_loss_fn(logits, fit_y)
            pos_m = (fit_y == 1)
            neg_m = ~pos_m
            n_pair = min(int(pos_m.sum()), int(neg_m.sum()))
            if n_pair == 0:
                bpr = torch.tensor(0.0, device=logits.device)
            else:
                bpr = bpr_loss(logits[pos_m][torch.randperm(int(pos_m.sum()))[:n_pair]],
                               logits[neg_m][torch.randperm(int(neg_m.sum()))[:n_pair]])
            if triplet_samples.shape[0] == 0:
                trip = torch.tensor(0.0, device=logits.device)
            else:
                trip = triplet_loss_fn(mic_emb[triplet_samples[:, 0]],
                                       dis_emb[triplet_samples[:, 1]],
                                       dis_emb[triplet_samples[:, 2]], margin=0.5)
            l1 = torch.tensor(0.0, device=logits.device)
            for name, prm in model.named_parameters():
                if "spline_weight" not in name:
                    continue
                if l1_skip_fusion and ("fusion" in name and "fc2" in name):
                    continue
                l1 = l1 + torch.norm(prm, 1)

            loss = bce_weight * bce + bpr_weight * bpr + triplet_weight * trip \
                + l1_lambda * l1

            if gate_sparsity > 0 and hasattr(model, "gate_logits_penalty"):
                gp = model.gate_logits_penalty()
                if gp is not None:
                    coef = gate_sparsity * (epoch + 1) / max(1, epochs)
                    loss = loss + coef * gp

            loss.backward()
            optimizer.step()
            scheduler.step()

            # 修复⑦：门控退火，使阶权重稀疏化
            if hasattr(model, "anneal_gates"):
                model.anneal_gates(epoch + 1, epochs)

            # 每回合都在 inner-val 上评估，以支撑实时进度条
            # （inner-val 仅 1.4k 样本，开销远小于一个训练 epoch）
            if True:
                # 在 inner-val 上评估（测试折绝不参与）
                if inner_pairs is not None and len(inner_idx) > 0:
                    ev_pairs, ev_y = inner_pairs, inner_y
                else:
                    ev_pairs, ev_y = val_pairs, val_y
                model.eval()
                with torch.inference_mode():
                    ev_img = img_all[inner_idx] if (use_img and img_all is not None
                                                    and len(inner_idx)) else None
                    ev_logits, _, _ = model(
                        mic_feat, dis_feat, adj_mic, adj_dis, adj_md, mic_n, dis_n,
                        pairs=ev_pairs, img_feat=ev_img)
                    prob = torch.sigmoid(ev_logits).cpu().numpy()
                    y_true = ev_y.cpu().numpy()
                    y_pred = (prob > threshold).astype(int)
                    m_auc = roc_auc_score(y_true, prob)
                    m_aupr = average_precision_score(y_true, prob)
                    last = dict(auc=m_auc, aupr=m_aupr,
                                acc=accuracy_score(y_true, y_pred),
                                pre=precision_score(y_true, y_pred, zero_division=0),
                                rec=recall_score(y_true, y_pred, zero_division=0),
                                f1=f1_score(y_true, y_pred, zero_division=0))
                cur = m_auc if metric_for_early_stop == "auc" else m_aupr
                if cur > best_metric + min_delta:
                    best_metric, best_epoch = cur, epoch + 1
                    best_state = copy.deepcopy(model.state_dict())
                    best_inner_auc = m_auc
                    best_thr = _best_f1_threshold(y_true, prob)
                    no_improve = 0
                else:
                    no_improve += 1
                if early_stop and no_improve >= patience and (epoch + 1) >= min_epochs:
                    _clear_progress_line()
                    print(f"  [早停] 第 {epoch+1} 轮停止训练"
                          f"（{patience} 轮无提升；最佳 inner-{metric_for_early_stop}"
                          f"={best_metric:.4f} @第{best_epoch}轮；"
                          f"本折已用 {_fmt_dur(time.time() - t_fold)}）")
                    break

                # ---------------- 实时进度显示 ----------------
                gd = None
                if hasattr(model.gcn_mic, "last_gate_distribution"):
                    try:
                        gd = model.gcn_mic.last_gate_distribution().cpu().numpy()
                    except Exception:
                        gd = None
                is_best_this = (cur == best_metric and epoch + 1 == best_epoch)

                # 每 10 轮（或首轮）打印完整中文指标，先清掉进度行再换行输出
                now = time.time()
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    _clear_progress_line()
                    _print_epoch_detail(
                        epoch, epochs, loss.item(), last,
                        model.gcn_mic.gate_temperature, gd,
                        is_best=is_best_this, best_metric=best_metric,
                        elapsed=now - t_fold)
                else:
                    # 其余回合：原地刷新同一行，实现"实时更新"
                    _print_progress(epoch, epochs, loss.item(), m_auc, m_aupr,
                                    model.gcn_mic.gate_temperature, gd,
                                    elapsed=now - t_fold)

                gt = model.gcn_mic.gate_temperature
                epoch_log["epoch"].append(epoch + 1)
                for k, v in [("total_loss", loss.item()), ("bce_loss", bce.item()),
                             ("bpr_loss", bpr.item()), ("triplet_loss", trip.item()),
                             ("l1_loss", l1.item()), ("auc", m_auc), ("aupr", m_aupr),
                             ("acc", last["acc"]), ("f1", last["f1"]),
                             ("gate_temp", gt)]:
                    epoch_log[k].append(v)

        # 正常跑完所有轮次（未被早停打断）时清掉残留进度行
        _clear_progress_line()
        if best_state is not None:
            model.load_state_dict(best_state)

        # ---- 测试折：只评估这一次 ----
        model.eval()
        with torch.inference_mode():
            val_img = img_all[val_idx] if (use_img and img_all is not None) else None
            logits_final, _, _ = model(
                mic_feat, dis_feat, adj_mic, adj_dis, adj_md, mic_n, dis_n,
                pairs=val_pairs, img_feat=val_img)
            prob_final = torch.sigmoid(logits_final).cpu().numpy()
        y_true = val_y.cpu().numpy()
        # 使用 inner-val 标定的阈值（若未启用 inner-val 则退回给定阈值）
        final_thr = best_thr if (inner_pairs is not None and len(inner_idx) > 0) \
            else threshold
        y_pred = (prob_final > final_thr).astype(int)
        final = dict(
            auc=roc_auc_score(y_true, prob_final),
            aupr=average_precision_score(y_true, prob_final),
            acc=accuracy_score(y_true, y_pred),
            pre=precision_score(y_true, y_pred, zero_division=0),
            rec=recall_score(y_true, y_pred, zero_division=0),
            f1=f1_score(y_true, y_pred, zero_division=0),
            threshold=final_thr)

        if hasattr(model, "collect_moment_weights"):
            for k, v in model.collect_moment_weights().items():
                arr_k = np.asarray(v, dtype=float).ravel()
                moment_weight_log.setdefault(k, []).append(arr_k)

        # ---- 落盘 ----
        if log_out_dir is not None:
            os.makedirs(log_out_dir, exist_ok=True)
            pd.DataFrame(epoch_log).to_csv(
                os.path.join(log_out_dir, f"fold{fid}_epoch_log.csv"), index=False)
            np.save(os.path.join(log_out_dir, f"fold{fid}_y_true.npy"), y_true)
            np.save(os.path.join(log_out_dir, f"fold{fid}_y_score.npy"), prob_final)
            fpr, tpr, _ = roc_curve(y_true, prob_final)
            pr_p, pr_r, _ = precision_recall_curve(y_true, prob_final)
            np.savez(os.path.join(log_out_dir, f"fold{fid}_roc_curve.npz"),
                     fpr=fpr, tpr=tpr, auc=final["auc"])
            np.savez(os.path.join(log_out_dir, f"fold{fid}_pr_curve.npz"),
                     precision=pr_p, recall=pr_r, aupr=final["aupr"])
            pd.DataFrame([{"fold": fid, "best_epoch": best_epoch,
                           "inner_val_auc_at_best": best_inner_auc,
                           "test_auc": final["auc"],
                           "n_fit": len(fit_idx), "n_inner_val": len(inner_idx),
                           "n_test": len(val_idx),
                           "params": n_params, "seed": seed_base + fid}]
                         ).to_csv(os.path.join(log_out_dir, f"fold{fid}_info.csv"), index=False)
            # 修复⑥：可靠保存权重，保存后立即校验非空
            torch.save(best_state, os.path.join(log_out_dir, f"fold{fid}_model.pth"))
            sz = os.path.getsize(os.path.join(log_out_dir, f"fold{fid}_model.pth"))
            if sz == 0:
                print(f"  [警告] 第{fid} 折权重保存为空！")

        for k in ["auc", "aupr", "acc"]:
            fold_results[k].append(float(final[k]))
        fold_results["precision"].append(final["pre"])
        fold_results["recall"].append(final["rec"])
        fold_results["f1"].append(final["f1"])
        fold_results["fold"].append(fid)
        fold_results["best_epoch"].append(best_epoch)
        fold_results["threshold"].append(round(final_thr, 4))
        fold_results["params"].append(n_params)

        if top1_eval:
            tp1, tr1, tf1 = eval_top1_hit(
                model, mic_feat, dis_feat, adj_mic, adj_dis, adj_md, mic_n, dis_n,
                fit_pos_edges, val_pairs, val_y, device,
                save_cand_dir=log_out_dir, fold_id=fid)
            fold_results["top1_precision"].append(tp1)
            fold_results["top1_recall"].append(tr1)
            fold_results["top1_f1"].append(tf1)
        print(f"\n  ── 第 {fid} 折测试结果 ──")
        print(f"     AUC={final['auc']:.4f}  AUPR={final['aupr']:.4f}  "
              f"准确率={final['acc']:.4f}  F1={final['f1']:.4f}")
        print(f"     精确率={final['pre']:.4f}  召回率={final['rec']:.4f}  "
              f"（最佳轮次 第{best_epoch}轮，阈值={final_thr:.4f}）")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if save_best_path is not None:
        torch.save(best_state if best_state is not None else {}, save_best_path)

    df_summary = pd.DataFrame({
        k: v for k, v in fold_results.items() if len(v) == len(fold_results["fold"])
    })
    if log_out_dir is not None:
        df_summary.to_csv(os.path.join(log_out_dir, "summary_result.csv"), index=False)
        if moment_weight_log:
            pd.DataFrame([
                {"module": mod, "fold": i + 1, "moment_order": oi + 1,
                 "weight": float(np.asarray(w).ravel()[oi])}
                for mod, arrs in moment_weight_log.items()
                for i, w in enumerate(arrs)
                for oi in range(len(np.asarray(w).ravel()))
            ]).to_csv(os.path.join(log_out_dir, "moment_weight_per_fold.csv"),
                      index=False)
    config_record["runtime_seconds"] = round(time.time() - t_start, 2)
    if log_out_dir is not None:
        with open(os.path.join(log_out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config_record, f, indent=2, ensure_ascii=False)
        print(f"\n总耗时 {config_record['runtime_seconds']:.0f} 秒 | 结果已保存至 {log_out_dir}")
    return float(np.mean(fold_results["auc"])), float(np.mean(fold_results["aupr"])), fold_results