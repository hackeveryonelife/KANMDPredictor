# -*- coding: utf-8 -*-
"""【实验1-A】HMDD v3.2 消融实验（模块消融，论文主表 4 组）"""
from _base import (DATASETS, get_args, banner, preflight, run_script, PKG_ROOT)
DS = "3.2"

MAIN_ONLY = "Full Model,w/o Image Feature,w/o KAN (MLP),+ Global Context"


def main():
    args = get_args()
    banner("消融实验 · HMDD v3.2", DS, args, "模块消融 4 配置（论文主表）")
    preflight(args.topk)
    cli = DATASETS[DS]["cli"]
    # 2026-10-12 定稿口径：
    #   ① 只跑主表 4 组，用 --only 显式限定（否则引擎会连跑 10 组，
    #      其中 6 组是已决定不跑的"加回"对照与 K=3~6 阶数扫描）；
    #   ② 带 --resume，中断后可续跑（注意：判满是"5 折齐全"，不满 5 折会整组重跑）；
    #   ③ 损失消融套件已整体下线（曾因早停伪影产生误导性结论，非论文卖点）。
    # 需要补跑那 6 组时，手动执行：
    #   python -u runners\run_ablation_v3.py --dataset v32 --suite ablation \
    #     --only "+ High-order Moment (K=2),+ Adaptive Fusion" --tag _addback
    common = ["--dataset", cli, "--epochs", str(args.epochs),
              "--patience", str(args.patience),
              "--eval_interval", str(args.eval_interval),
              "--topk", str(args.topk), "--gumbel_noise", str(args.gumbel),
              "--seed", str(args.seed), "--threads", str(args.threads),
              "--only", MAIN_ONLY, "--resume"]
    run_script("run_ablation_v3.py", "abl32_module", common + ["--suite", "ablation"])
    print("\n>>> 产出: output_v3/ablation_v32/{summary.csv,all_folds_raw.csv}")
    print(">>> 提示：绘图脚本 plotting\\plot_all_3.2.py 默认读取该目录")


if __name__ == "__main__":
    main()
