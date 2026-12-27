# -*- coding: utf-8 -*-
"""【实验1-B】HMDD v2.0 消融实验（模块消融 + 复合损失消融）"""
from _base import (DATASETS, get_args, banner, preflight, run_script)
DS = "2.0"

def main():
    args = get_args()
    banner("消融实验 · HMDD v2.0", DS, args, "模块消融 4 配置（主表）")
    preflight(args.topk)
    cli = DATASETS[DS]["cli"]
    only = "Full Model,w/o Image Feature,w/o KAN (MLP),+ Global Context"
    common = ["--dataset", cli, "--epochs", str(args.epochs),
              "--patience", str(args.patience),
              "--eval_interval", str(args.eval_interval),
              "--topk", str(args.topk), "--gumbel_noise", str(args.gumbel),
              "--seed", str(args.seed), "--threads", str(args.threads),
              "--only", only, "--resume"]
    run_script("run_ablation_v3.py", "abl20_module", common + ["--suite", "ablation"])
    print("\n>>> 产出: output_v3/ablation_v20/{summary.csv,all_folds_raw.csv}")

if __name__ == "__main__":
    main()
