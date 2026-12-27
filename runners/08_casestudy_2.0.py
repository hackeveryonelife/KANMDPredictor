# -*- coding: utf-8 -*-
"""【实验4-B】HMDD v2.0 案例研究
"""

import os
from _base import DATASETS, OUTPUT, get_args, banner, check_env, run_script
DS = "2.0"

def main():
    args = get_args()
    banner("案例研究 · HMDD v2.0", DS, args, "Top20候选 + t-SNE + 阶重要性")
    check_env()
    ckpt_dir = os.path.join(OUTPUT, "ablation_v20", "Full_Model")
    if not os.path.isdir(ckpt_dir):
        print(f"[x] 未找到权重 {ckpt_dir}")
        print("    案例研究需要消融产出的 Full_Model，请先跑 02_ablation_2.0.py")
        return
    argv = ["--dataset", DATASETS[DS]["cli"], "--topk", str(args.topk)]
    run_script("run_case_v3.py", "case20", argv)
    print("\n>>> 产出: output_v3/case_v20/")

if __name__ == "__main__":
    main()
