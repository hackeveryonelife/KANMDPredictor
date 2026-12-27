# -*- coding: utf-8 -*-
"""【实验2-B】HMDD v2.0 冷启动实验（疾病级 + miRNA 级实体划分）
"""

from _base import DATASETS, get_args, banner, preflight, run_script
DS = "2.0"

def main():
    args = get_args()
    banner("冷启动实验 · HMDD v2.0", DS, args,
           "实体级 5 折，测试实体不入训练图（仅完整模型）")
    preflight(args.topk)
    cli = DATASETS[DS]["cli"]
    argv = ["--dataset", cli, "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--eval_interval", str(args.eval_interval),
            "--topk", str(args.topk), "--gumbel_noise", str(args.gumbel),
            "--threads", str(args.threads),
            "--entity", "both", "--suite", "full"]
    run_script("run_cold_v3.py", "cold20", argv)
    print("\n>>> 产出: output_v3/cold_v20/")

if __name__ == "__main__":
    main()
