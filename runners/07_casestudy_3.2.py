# -*- coding: utf-8 -*-
"""【实验4-A】HMDD v3.2 案例研究
"""

import os
from _base import DATASETS, OUTPUT, get_args, banner, check_env, run_script
DS = "3.2"

def main():
    args = get_args()
    banner("案例研究 · HMDD v3.2", DS, args, "Top20候选 + t-SNE + 阶重要性")
    check_env()
    ckpt_dir = os.path.join(OUTPUT, "ablation_v32", "Full_Model")
    if not os.path.isdir(ckpt_dir):
        print(f"[x] 未找到权重 {ckpt_dir}")
        print("    案例研究需要消融产出的 Full_Model，请先跑 01_ablation_3.2.py")
        return
    # 注意：run_case_v3.py 只接受 --dataset/--topk/--batch_size/--top20，
    # 不支持 --threads（传了会报 unrecognized arguments，2026-10-12 修复）
    argv = ["--dataset", DATASETS[DS]["cli"], "--topk", str(args.topk)]
    run_script("run_case_v3.py", "case32", argv)
    print("\n>>> 产出: output_v3/case_v32/")
    print("    top20_candidates.csv / all_pairs_prediction.csv /")
    print("    moment_importance.csv / case_fig_tsne.png / case_fig_moment_importance.png")

if __name__ == "__main__":
    main()
