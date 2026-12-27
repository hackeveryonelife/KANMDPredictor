"""v2 消融实验运行器（HMDD v3.2 / v2.0 通用）。
"""


import argparse
import json
import os
import warnings

warnings.filterwarnings("ignore", message="CUDA initialization")

import numpy as np
import pandas as pd
import torch

from data_v2 import load_dataset
from gpu_utils import get_device
from kan_model_ablation_v2 import KANMDPredictorAblation
from kan_train_v2 import train_kan_model

METRICS = ["auc", "aupr", "acc", "precision", "recall", "f1"]

DEFAULT_MOMENT = 2

MAIN_MOMENT = 1
MAIN_FUSION = False
MAIN_GLOBAL = False


# ⚠️ 字典顺序 = 执行顺序。正向消融在前（决定论文主表），负结果加回在后（附录素材）。
ABLATION_CONFIGS = {
    # ---- 最终结构上的正向消融（论文主表）----
    # 顺序按用户指定的重要度：Full → KAN → 病理图像 → 加回全局上下文
    "Full Model":               dict(use_kan=True,  max_moment=MAIN_MOMENT, use_fusion=MAIN_FUSION, use_global=MAIN_GLOBAL, use_img=True),
    "w/o KAN (MLP)":            dict(use_kan=False, max_moment=MAIN_MOMENT, use_fusion=MAIN_FUSION, use_global=MAIN_GLOBAL, use_img=True),
    "w/o Image Feature":        dict(use_kan=True,  max_moment=MAIN_MOMENT, use_fusion=MAIN_FUSION, use_global=MAIN_GLOBAL, use_img=False),
    # ---- 负结果：把被剔除的组件加回来，作为消融小节的补充证据 ----
    "+ Global Context":          dict(use_kan=True,  max_moment=MAIN_MOMENT, use_fusion=MAIN_FUSION, use_global=True,  use_img=True),
    "+ High-order Moment (K=2)": dict(use_kan=True,  max_moment=2, use_fusion=MAIN_FUSION, use_global=MAIN_GLOBAL, use_img=True),
    "+ Adaptive Fusion":         dict(use_kan=True,  max_moment=MAIN_MOMENT, use_fusion=True, use_global=MAIN_GLOBAL, use_img=True),
    # ---- 阶数扫描：证明"高阶并非越高越好"（附录素材，继承主模型设置）----
    "Moment K=3":               dict(use_kan=True,  max_moment=3, use_fusion=MAIN_FUSION, use_global=MAIN_GLOBAL, use_img=True),
    "Moment K=4":               dict(use_kan=True,  max_moment=4, use_fusion=MAIN_FUSION, use_global=MAIN_GLOBAL, use_img=True),
    "Moment K=5":               dict(use_kan=True,  max_moment=5, use_fusion=MAIN_FUSION, use_global=MAIN_GLOBAL, use_img=True),
    "Moment K=6":               dict(use_kan=True,  max_moment=6, use_fusion=MAIN_FUSION, use_global=MAIN_GLOBAL, use_img=True),
}

LOSS_CONFIGS = {
    # ⚠️ 主模型的损失配方是 "BCE + Triplet"（bce 0.8 / bpr 0.0 / trip 0.2）。
    # 命名与模块消融表保持同一逻辑：Full → 去掉一项 → 加回一项。
    # BPR 已于 2026-10-12 从主模型移除（贡献 +0.0008 < 折间 std 0.0019，属噪声），
    # 这里保留 "+ BPR" 一行作为"加回对照"，用来自证删除 BPR 是对的。
    #
    # ⚠️ 历史教训：2026-10-12 上午那版损失表不可用，原因是部分折在 30 轮左右
    #    被 patience=20 早停砍掉（best_epoch 28~30），并非损失不好。
    #    现在 --min_epochs 80 已默认开启，可杜绝该伪影。
    "Loss: BCE+Triplet (Full)":  dict(bce=0.8, bpr=0.0, trip=0.2),
    "Loss: BCE only":            dict(bce=1.0, bpr=0.0, trip=0.0),
    "Loss: + BPR":               dict(bce=0.6, bpr=0.2, trip=0.2),
    "Loss: BCE+BPR":             dict(bce=0.8, bpr=0.2, trip=0.0),
}


def safe(name):
    """转成合法的目录名：Windows 下 ':' '*' '?' 等字符会导致 NotADirectoryError。"""
    import re
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name))
    s = re.sub(r"[\s_]+", "_", s)
    return s.strip(" ._") or "unnamed"


def summarize(out_dir, df_folds):
    """ddof=1 的均值/标准差 + 逐折原始值（论文表格与统计检验用）。"""
    row = {"Method": df_folds["Method"].iloc[0]}
    for m in METRICS:
        v = df_folds[m].values.astype(float)
        row[f"{m.upper()}_mean"] = round(float(np.mean(v)), 4)
        row[f"{m.upper()}_std"] = round(float(np.std(v, ddof=1)), 4)   # 修复④
    row["best_epochs"] = ",".join(str(int(x)) for x in df_folds["best_epoch"])
    if "params" in df_folds:
        row["Parameter_Count"] = int(df_folds["params"].iloc[0])
    return row


def run_one(name, cfg, data, device, out_root, args, loss_cfg=None):
    out_dir = os.path.join(out_root, safe(name))
    os.makedirs(out_dir, exist_ok=True)
    use_img = cfg["use_img"] and data["use_img"]
    print("\n" + "=" * 70)
    print(f"运行消融: {name}  (use_img={use_img})")
    print("=" * 70)
    lc = loss_cfg or dict(bce=0.8, bpr=0.0, trip=0.2)
    _, _, fr = train_kan_model(
        mic_sim_gsm=data["mic_sim_gsm"], dis_sim_gsm=data["dis_sim_gsm"],
        sample_pairs=data["sample_pairs"], sample_labels=data["sample_labels"],
        mic_n=data["mic_n"], dis_n=data["dis_n"], device=device,
        epochs=args.epochs, lr=args.lr, kan_grid=args.grid, kan_order=3,
        model_class=KANMDPredictorAblation, use_kan=cfg["use_kan"],
        max_moment=cfg["max_moment"], use_fusion=cfg["use_fusion"],
        use_global=cfg["use_global"], use_img=use_img,
        img_feat=data["img_feat"] if use_img else None,
        img_dim=data["img_dim"] if use_img else 0,
        bce_weight=lc["bce"], bpr_weight=lc["bpr"], triplet_weight=lc["trip"],
        early_stop=True, patience=args.patience, min_epochs=args.min_epochs,
        eval_interval=args.eval_interval,
        inner_val_ratio=args.inner_val_ratio, seed_base=args.seed, cv_seed=args.cv_seed,
        moment_rank=args.moment_rank, top1_eval=args.top1, gate_sparsity=args.gate_sparsity,
        topk_gate=not args.no_topk, topk=args.topk, gumbel_noise=args.gumbel_noise,
        moment_multihop=args.moment_multihop,
        l1_skip_fusion=not args.l1_on_fusion,
        log_out_dir=out_dir, save_best_path=os.path.join(out_dir, "model.pth"))
    df = pd.DataFrame(
        {k: v for k, v in fr.items() if len(v) == len(fr["fold"])})
    df.insert(0, "Method", name)
    return df


def _is_done(out_dir, n_folds=5):
    """该配置是否已跑完 5 折（用于 --resume 断点续跑）。"""
    import glob
    if not os.path.isdir(out_dir):
        return False
    return len(glob.glob(os.path.join(out_dir, "fold*_info.csv"))) >= n_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="v32", choices=["v32", "v20"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min_epochs", type=int, default=80,
                    help="保底训练轮数：在此之前不允许早停。"
                         "门控温度约第 83 轮才退到下限，早于此时停机会把变体卡在次优解")
    ap.add_argument("--eval_interval", type=int, default=5)
    ap.add_argument("--inner_val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv_seed", type=int, default=42,
                    help="交叉验证划分的随机种子。重复 CV 时逐次改动它（如 42/142/242），"
                         "才能得到真正不同的折划分，把配对样本数从 5 提到 15/25")
    ap.add_argument("--tag", default="",
                    help="输出目录后缀，用于区分重复 CV 的不同次（如 _r1）")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--moment_rank", type=int, default=8)
    ap.add_argument("--gate_sparsity", type=float, default=0.0)
    # Top-K 稀疏门控（v3）。默认开启topk=2。
    ap.add_argument("--topk", type=int, default=2, help="每节点保留的阶数")
    ap.add_argument("--no_topk", action="store_true", help="关闭 Top-K，退回全阶 softmax")
    ap.add_argument("--gumbel_noise", type=float, default=0.5, help="训练期 Gumbel 探索噪声")
    ap.add_argument("--moment_multihop", action="store_true",
                    help="多跳矩：第 k 阶矩在 k 跳邻域(A^k)上计算，消除与基础分支的冗余。"
                         "k=1 时行为不变，故退化包含性质不受影响")
    ap.add_argument("--l1_on_fusion", action="store_true",
                    help="恢复旧行为：让零初始化的自适应融合 delta 分支(fusion_*.fc2)"
                         "参与 L1 稀疏化。默认不参与——L1 的常数梯度会把零初始化层"
                         "按回 0，使自适应融合退化成平均融合")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--top1", action="store_true")
    ap.add_argument("--only", default=None, help="逗号分隔的配置名")
    ap.add_argument("--resume", action="store_true",
                    help="跳过已完成（5 折齐全）的配置，用于中断后续跑")
    ap.add_argument("--suite", default="ablation", choices=["ablation", "loss"])
    ap.add_argument("--neg_ratio", type=float, default=1.0,
                    help="负例:正例 比例，10.0 = 1:10 不平衡")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    data = load_dataset(args.dataset, neg_ratio=args.neg_ratio)
    device = get_device()
    tag = "v32" if args.dataset == "v32" else "v20"
    # 1:10 时用独立输出目录，避免与平衡设置的结果互相覆盖
    ratio_tag = "" if args.neg_ratio == 1.0 else f"_imbalance{args.neg_ratio:g}"
    # 必须用绝对路径：相对路径会随调用时的 CWD 变化，
    # 既可能把结果写到意料之外的地方，也会让手工清理误伤正在跑的实验。
    PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_root = os.path.join(PKG_ROOT, "output_v3",
                            f"{args.suite}_{tag}{ratio_tag}{args.tag}")
    os.makedirs(out_root, exist_ok=True)
    print(f"[输出目录] {out_root}")

    configs = ABLATION_CONFIGS if args.suite == "ablation" else LOSS_CONFIGS
    if args.only:
        wanted = [s.strip() for s in args.only.split(",")]
        configs = {k: v for k, v in configs.items() if k in wanted}

    rows, all_folds = [], []
    for name, cfg in configs.items():
        # 断点续跑：该配置目录下已有完整 5 折结果则跳过
        if args.resume and _is_done(os.path.join(out_root, safe(name))):
            print(f"\n[跳过] {name}（已完成 5 折）")
            try:
                df = pd.read_csv(os.path.join(
                    out_root, safe(name), "summary_result.csv"))
                df.insert(0, "Method", name)
                all_folds.append(df)
                rows.append(summarize("", df))
                continue
            except Exception:
                pass
        if args.suite == "ablation":
            df = run_one(name, cfg, data, device, out_root, args)
        else:
            lc = cfg
            # 损失消融的基线必须与主模型一致（2026-10-12 主模型已剔除高阶矩与自适应融合）
            base = dict(use_kan=True, max_moment=MAIN_MOMENT, use_fusion=MAIN_FUSION,
                        use_global=MAIN_GLOBAL, use_img=True)
            df = run_one(name, base, data, device, out_root, args, loss_cfg=lc)
        all_folds.append(df)
        rows.append(summarize("", df))
        pd.concat(all_folds, ignore_index=True).to_csv(
            os.path.join(out_root, "all_folds_raw.csv"), index=False)
        pd.DataFrame(rows).to_csv(
            os.path.join(out_root, "summary.csv"), index=False)
        print(f"    [进度] 已完成 {len(rows)}/{len(configs)} 组，汇总表已刷新")

    if not rows:
        print("\n[提示] 没有匹配到任何配置（检查 --only 名称），未生成汇总表。")
        return

    df_all = pd.concat(all_folds, ignore_index=True)
    df_all.to_csv(os.path.join(out_root, "all_folds_raw.csv"), index=False)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_root, "summary.csv"), index=False)
    print("\n" + "=" * 70)
    print(res.to_string(index=False))
    print(f"-> {out_root}/summary.csv")
    print("=" * 70)


if __name__ == "__main__":
    main()