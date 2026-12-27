# -*- coding: utf-8 -*-
"""【实验1-C】HMDD v3.2 损失函数消融
"""

from _base import (DATASETS, get_args, banner, preflight, run_script, PKG_ROOT)
DS = "3.2"


def main():
    args = get_args()
    banner("损失函数消融 · HMDD v3.2", DS, args,
           "BCE+Triplet(Full) / BCE only / +BPR / BCE+BPR")
    preflight(args.topk)
    cli = DATASETS[DS]["cli"]
    common = ["--dataset", cli, "--epochs", str(args.epochs),
              "--patience", str(args.patience),
              "--min_epochs", "80",          # 关键：杜绝早停伪影
              "--eval_interval", str(args.eval_interval),
              "--topk", str(args.topk), "--gumbel_noise", str(args.gumbel),
              "--seed", str(args.seed), "--threads", str(args.threads),
              "--resume"]
    run_script("run_ablation_v3.py", "loss32", common + ["--suite", "loss"])
    print("\n>>> 产出: output_v3/loss_v32/{summary.csv,all_folds_raw.csv}")


if __name__ == "__main__":
    main()
