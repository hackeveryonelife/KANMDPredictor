# -*- coding: utf-8 -*-
"""【实验2-A】HMDD v3.2 冷启动实验（疾病级 + miRNA 级实体划分）
"""

from _base import DATASETS, get_args, banner, preflight, run_script
DS = "3.2"

def main():
    args = get_args()
    banner("冷启动实验 · HMDD v3.2", DS, args,
           "实体级 5 折，测试实体不入训练图（仅完整模型）")
    preflight(args.topk)
    cli = DATASETS[DS]["cli"]
    argv = ["--dataset", cli, "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--eval_interval", str(args.eval_interval),
            "--topk", str(args.topk), "--gumbel_noise", str(args.gumbel),
            "--threads", str(args.threads),
            "--entity", "both", "--suite", "full"]
    run_script("run_cold_v3.py", "cold32", argv)
    print("\n>>> 产出: output_v3/cold_v32/")

if __name__ == "__main__":
    main()
