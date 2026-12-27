# -*- coding: utf-8 -*-
"""公共配置与运行器基类（被 8 个启动脚本 import）
=====================================================
集中管理路径、超参、日志、门控自检，避免 8 个脚本各写一遍。
所有路径都相对本文件定位，因此整个文件夹可以随意搬移/打包带走。
"""

import os
import sys
import subprocess
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_MARKER = "kan_model_ablation_v2.py"          # 判定包根的标志文件


def _resolve_root(here):
    cand = os.path.dirname(here)
    if os.path.exists(os.path.join(cand, _MARKER)):
        return cand
    if os.path.exists(os.path.join(here, _MARKER)):   # 自身就是包根
        return here
    return cand                                # 兜底：保持旧行为


PKG_ROOT = _resolve_root(_HERE)
RUNNERS = os.path.join(PKG_ROOT, "runners")
PLOTTING = os.path.join(PKG_ROOT, "plotting")
OUTPUT = os.path.join(PKG_ROOT, "output_v3")
LOGS = os.path.join(PKG_ROOT, "logs")

os.makedirs(OUTPUT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
# 让核心模块（上一层的 kan_*.py / data_v2.py）可被 import
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

DEFAULTS = dict(
    epochs=200,
    patience=20,
    eval_interval=5,
    threads=14,
    topk=2,          # Top-K 门控：每节点保留的阶数
    gumbel=0.5,      # Gumbel 探索噪声
    seed=42,
    neg_ratio=1.0,   # 1.0 = 1:1；10.0 = 1:10
)

# 数据集标识 -> (CLI 参数值, 论文标签, 冷启动脚本里的 tag)
DATASETS = {
    "3.2": dict(cli="v32", label="HMDD v3.2", tag="v32"),
    "2.0": dict(cli="v20", label="HMDD v2.0", tag="v20"),
}


def get_args():
    """命令行参数：所有超参都可覆盖，格式 --epochs 60 等。"""
    import argparse
    ap = argparse.ArgumentParser(description="KANMDPredictor 实验启动器")
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    ap.add_argument("--eval_interval", type=int, default=DEFAULTS["eval_interval"])
    ap.add_argument("--threads", type=int, default=DEFAULTS["threads"])
    ap.add_argument("--topk", type=int, default=DEFAULTS["topk"])
    ap.add_argument("--gumbel", type=float, default=DEFAULTS["gumbel"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--neg_ratio", type=float, default=DEFAULTS["neg_ratio"])
    return ap.parse_args()


def log_path(name):
    return os.path.join(LOGS, f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")


class Tee:
    """同时输出到终端与日志文件。"""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()

    def close(self):
        self.f.close()


def banner(title, dataset, args, extra=""):
    print("=" * 78)
    print(f"  {title}")
    print(f"  数据集: {DATASETS[dataset]['label']}")
    print(f"  epochs={args.epochs} patience={args.patience} topk={args.topk} "
          f"gumbel={args.gumbel} threads={args.threads} seed={args.seed}")
    if extra:
        print(f"  {extra}")
    print(f"  输出: {OUTPUT}")
    print("=" * 78)


def check_env():
    print(">>> 环境检查 ...")
    ok = True
    try:
        import torch
        print(f"    torch {torch.__version__} | CUDA 可用: {torch.cuda.is_available()}")
    except Exception as e:
        print(f"    [x] 缺少 torch: {e}")
        ok = False
    for m in ["pandas", "numpy", "sklearn", "scipy"]:
        try:
            __import__(m)
            print(f"    {m} OK")
        except Exception as e:
            print(f"    [x] 缺少 {m}: {e}")
            ok = False
    return ok


def check_gate(topk=2):
    """验证 Top-K 门控真的稀疏化了。这是消融可信度的前提。"""
    print(">>> Top-K 门控自检 ...")
    import torch
    from kan_mmconv_v2 import AdaptiveMMConv
    torch.manual_seed(0)
    m = AdaptiveMMConv(128, 128, max_moment=6, use_kan=False,
                       topk_gate=True, topk=topk)
    N = 200
    x = torch.randn(N, 128)
    adj = (torch.rand(N, N) < 0.05).float()
    adj = adj / adj.sum(1, keepdim=True)
    m.train()
    out, info = m(x, adj, x, 1.0, 0.1, 1, 0.5)
    w = info["moment_weights"]
    nz = float((w > 1e-8).sum(1).detach().float().mean())
    wsum = float(w.detach().sum(1).mean())
    ent = float(info["gate_entropy"].detach())
    out.pow(2).mean().backward()
    g = float(m.moment_logits.grad.abs().max())
    print(f"    每节点非零阶数 = {nz}  (应 = {topk})")
    print(f"    权重和= {wsum:.4f}  (应 = 1.0)")
    print(f"    门控熵           = {ent:.4f}  (上限 ln({topk}) = {torch.tensor(float(topk)).log():.4f}；"
          f"全阶 softmax 会是 ln(6)=1.7918)")
    print(f"    各阶平均权重     = {[round(v, 4) for v in w.detach().mean(0).tolist()]}")
    print(f"    logits 梯度absmax = {g:.3e}  (须远大于 0)")
    assert abs(nz - topk) < 0.5, "Top-K 门控未生效！检查 kan_mmconv_v2.py 的 scatter 是否用 -inf"
    assert abs(wsum - 1.0) < 1e-4, "门控权重未归一化"
    assert g > 1e-8, "门控梯度为 0 → 均匀不动点未解决，消融结果不可信"
    print("    门控自检通过。")


def preflight(topk=2):
    if not check_env():
        print("[x] 环境缺失，请先 pip install torch pandas numpy scikit-learn scipy")
        sys.exit(1)
    try:
        check_gate(topk)
    except AssertionError as e:
        print(f"[x] 门控自检失败：{e}")
        print("    终止实验——否则消融结论不可信。")
        sys.exit(1)


def _find_script(script):
    """runner 脚本可能在 runners/ 下，也可能在包根下——两处都找。"""
    for d in (RUNNERS, PKG_ROOT):
        p = os.path.join(d, script)
        if os.path.exists(p):
            return p
    return os.path.join(RUNNERS, script)          # 保留原路径，让报错信息可读


def run_script(script, name, argv, tag=""):
    """以子进程方式运行 runner/ 下的脚本，输出同时进日志。
    """

    spath = _find_script(script)
    cmd = [sys.executable, "-u", spath] + list(argv)
    print(">>> 执行:", " ".join(cmd))
    lp = log_path(name + (f"_{tag}" if tag else ""))
    print(f">>> 日志: {lp}")
    if not os.path.exists(spath):
        print(f">>> [x] 找不到脚本: {spath}")
        return 2
    env = os.environ.copy()
    env["PYTHONPATH"] = PKG_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    old = sys.stdout
    tee = Tee(lp)
    sys.stdout = tee
    try:
        rc = subprocess.call(cmd, cwd=PKG_ROOT, env=env)
    finally:
        sys.stdout = old
        tee.close()
    print(f">>> {'完成' if rc == 0 else f'失败(rc={rc})'}，日志: {lp}")
    return rc