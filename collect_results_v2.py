"""汇总 v2 全部实验结果，生成论文所需的最终表格（Markdown + CSV）。
"""


import os

import numpy as np
import pandas as pd

import torch

from kan_model_ablation_v2 import KANMDPredictorAblation

MIC_D, DIS_D, HID, IMG_D, GRID, ORDER, RANK = 788, 374, 128, 64, 7, 3, 8


def param_breakdown():
    """按模块统计参数量（论文表2 的参数构成列）。"""
    m = KANMDPredictorAblation(mic_dim=MIC_D, dis_dim=DIS_D, hidden_dim=HID,
                               grid=GRID, order=ORDER, use_img=True, img_dim=IMG_D,
                               moment_rank=RANK)
    groups = {
        "输入投影 (miRNA/disease)": [m.mic_proj, m.dis_proj],
        "矩卷积 - 内部相似图": [m.gcn_mic, m.gcn_dis],
        "矩卷积 - 关联二部图": [m.gcn_md1, m.gcn_md2],
        "关联图独立基座": [m.md_proj],
        "自适应融合": [m.fusion_mic, m.fusion_dis],
        "全局上下文": [m.global_mic, m.global_dis],
        "输出映射": [m.mic_out, m.dis_out],
        "打分头 (含图像拼接)": [m.score_head],
    }
    rows, total = [], sum(p.numel() for p in m.parameters())
    for name, mods in groups.items():
        n = sum(p.numel() for mm in mods for p in mm.parameters())
        rows.append({"Module": name, "Params": n,
                     "Pct_of_total": round(100 * n / total, 2)})
    rows.append({"Module": "TOTAL", "Params": total, "Pct_of_total": 100.0})
    return pd.DataFrame(rows), total


def variant_param_counts():
    """各消融变体的参数量（证明参数瘦身有效）。"""
    # 【2026-10-12 同步主模型重构】高阶矩与自适应融合已从主模型删除；
    # 两者的参数代价改由"+ 加回"对照体现代价，便于论文里写"去掉省了多少参数"。
    cfgs = {
        # 主模型（2026-10-12 三次剪枝后定稿）：一阶矩 + KAN + 病理图像
        "Full Model": dict(use_kan=True, max_moment=1, use_fusion=False, use_global=False, use_img=True),
        "w/o Image Feature": dict(use_kan=True, max_moment=1, use_fusion=False, use_global=False, use_img=False),
        "w/o KAN (MLP)": dict(use_kan=False, max_moment=1, use_fusion=False, use_global=False, use_img=True),
        # 负结果：把被剔除的组件加回来
        "+ Global Context": dict(use_kan=True, max_moment=1, use_fusion=False, use_global=True, use_img=True),
        "+ High-order Moment (K=2)": dict(use_kan=True, max_moment=2, use_fusion=False, use_global=False, use_img=True),
        "+ Adaptive Fusion": dict(use_kan=True, max_moment=1, use_fusion=True, use_global=False, use_img=True),
    }
    rows = []
    for name, c in cfgs.items():
        m = KANMDPredictorAblation(
            mic_dim=MIC_D, dis_dim=DIS_D, hidden_dim=HID, grid=GRID, order=ORDER,
            max_moment=c["max_moment"], use_kan=c["use_kan"],
            use_fusion=c["use_fusion"], use_global=c["use_global"],
            use_img=c["use_img"], img_dim=IMG_D if c["use_img"] else 0,
            moment_rank=RANK)
        rows.append({"Method": name,
                     "Parameter_Count": sum(p.numel() for p in m.parameters())})
    return pd.DataFrame(rows)


def md_table(df, floatfmt=4):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: f"{x:.{floatfmt}f}" if pd.notna(x) else "")
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def collect():
    out = {}
    base = "output_v2"
    for tag in ["v32", "v20"]:
        for suite in ["ablation", "loss"]:
            p = f"{base}/{suite}_{tag}/summary.csv"
            if os.path.exists(p):
                s = pd.read_csv(p)
                s.insert(0, "Dataset", "HMDD v3.2" if tag == "v32" else "HMDD v2.0")
                s.insert(1, "Suite", suite)
                out[f"{suite}_{tag}"] = s
    p = f"{base}/cold/cold_summary_ablation.csv"
    if os.path.exists(p):
        out["cold"] = pd.read_csv(p)
    return out


def main():
    os.makedirs("output_v2", exist_ok=True)
    pd_df, total = param_breakdown()
    pd_df.to_csv("output_v2/params.csv", index=False)
    vp = variant_param_counts()
    vp.to_csv("output_v2/params_by_variant.csv", index=False)

    parts = ["# KANMDPredictor v2 实验结果汇总\n",
             f"总参数量：**{total:,}**\n",
             "## 表A 参数构成\n", md_table(pd_df, 2), "\n",
             "## 表B 各消融变体参数量\n", md_table(vp), "\n"]

    tables = collect()
    labels = {"ablation": "模块消融", "loss": "复合损失消融"}
    for k, df in tables.items():
        if k == "cold":
            continue
        suite = k.split("_")[0]
        parts.append(f"\n## {labels.get(suite, suite)} · {df['Dataset'].iloc[0]}\n")
        parts.append(md_table(df))
    if "cold" in tables:
        parts.append("\n## 冷启动实验\n")
        parts.append(md_table(tables["cold"]))

    # 阶重要性（可解释性）
    mi = []
    for tag in ["v32", "v20"]:
        p = f"output_v2/ablation_{tag}/Full_Model/moment_weight.csv"
        if os.path.exists(p):
            mi.append(pd.read_csv(p).assign(dataset=tag))
    if mi:
        mdf = pd.concat(mi, ignore_index=True)
        mdf.to_csv("output_v2/moment_importance.csv", index=False)
        parts.append("\n## 各卷积模块学到的阶重要性（均值）\n")
        parts.append(md_table(mdf))

    # 统计检验
    for tag in ["v32", "v20"]:
        p = f"output_v2/ablation_{tag}/paired_stats.csv"
        if os.path.exists(p):
            st = pd.read_csv(p)
            st = st[st["Metric"].isin(["AUC", "F1"])]
            parts.append(f"\n## 逐折配对检验 · HMDD {'v3.2' if tag=='v32' else 'v2.0'}"
                         "（相对 Full Model）\n")
            parts.append(md_table(st[["Method", "Metric", "Baseline_mean",
                                      "Variant_mean", "Delta", "CI_low",
                                      "CI_high", "p_holm", "Verdict"]]))
    p = "output_v2/cold/cold_stats.csv"
    if os.path.exists(p):
        st = pd.read_csv(p)
        st = st[st["Metric"].isin(["AUC", "F1"])]
        parts.append("\n## 冷启动逐折配对检验\n")
        parts.append(md_table(st[["Entity", "Method", "Metric", "Baseline_mean",
                                  "Variant_mean", "Delta", "CI_low", "CI_high",
                                  "p_holm", "Verdict"]]))

    if len(tables):
        alls = pd.concat(tables.values(), ignore_index=True)
        alls.to_csv("output_v2/summary_all.csv", index=False)

    with open("output_v2/FINAL_tables.md", "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print("\n".join(parts[:40]))
    print(f"\n-> output_v2/FINAL_tables.md")


if __name__ == "__main__":
    main()