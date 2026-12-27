# -*- coding: utf-8 -*-
"""【实验3-A】HMDD v3.2 正负样本 1:10 不平衡实验"""
from _base import DATASETS, get_args, banner, preflight, run_script
DS = "3.2"

def main():
    args = get_args()
    banner("1:10 不平衡样本 · HMDD v3.2", DS, args,
           "正例:负例 = 1:10，样本量约 9.9万（平衡时 1.8万）")
    preflight(args.topk)
    cli = DATASETS[DS]["cli"]
    argv = ["--dataset", cli, "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--eval_interval", str(args.eval_interval),
            "--topk", str(args.topk), "--gumbel_noise", str(args.gumbel),
            "--seed", str(args.seed), "--threads", str(args.threads),
            "--neg_ratio", "10", "--suite", "ablation"]
    run_script("run_ablation_v3.py", "imb32", argv)
    print("\n>>> 产出: output_v3/ablation_imbalance10_v32/")
    print(">>> 注意：正例占比仅 9%，ACC/F1 参考价值有限，应以 AUC/AUPR 为主。")

if __name__ == "__main__":
    main()
