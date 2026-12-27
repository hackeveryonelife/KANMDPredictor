# KANMDPredictor

融合 KAN 图编码与病理图像旁路的 miRNA–疾病关联预测（论文配套代码与数据）。

模型以已知 miRNA–疾病关联矩阵 A 为唯一输入：由 A 的行/列向量计算高斯交互剖面核（GIP），
经 MinMax 归一化得节点特征、经 k 近邻（k=20）稀疏化得 miRNA 相似图、疾病相似图与
miRNA–疾病二部图三视图；节点特征经 KAN 块投影后，在"同类相似图（1 跳）"与
"二部图（2 跳）"两分支上并行聚合、平均融合；再与离线提取的 64 维病理图像特征拼接，
由 KAN 打分头（320→128→64→1）输出关联概率；以 0.8·BCE + 0.2·Triplet 训练。
全部图结构在每一折内仅用该折训练正边重建（无泄漏五折交叉验证）。

## 目录结构

| 路径 | 说明 |
|---|---|
| `graph_builder.py` | GIP 高斯核、kNN 构图、归一化、三元组构造（模块 A） |
| `data_v2.py` | 数据集加载、负例去重与 1:1 平衡采样（无泄漏协议） |
| `kan_layer.py` | KANLinear（B 样条基 + 基函数） |
| `kan_model_ablation_v2.py` | 主模型 KANMDPredictorAblation 与 KANBlock / 融合 / 打分头（模块 B、D） |
| `kan_mmconv_v2.py` | AdaptiveMMConv 图卷积单元（APPNP 式聚合 + 矩分支） |
| `kan_train_v2.py` | 训练与评估：五折 CV、内部验证集早停、阈值标定（模块 E） |
| `gpu_utils.py` | 稀疏张量工具 |
| `collect_results_v2.py` | 结果汇总（阶权重等论文表格数据源） |
| `run_ablation_v3.py` / `run_cold_v3.py` / `run_case_v3.py` | 顶层运行入口（消融 / 冷启动 / 案例研究） |
| `runners/` | 十个编号实验脚本（01–10），覆盖论文各表格实验 |
| `_base.py` | 公共配置与运行器基类（被 runners/ 各脚本引用） |
| `HMDD2.0/`、`HMDD3.2/` | 关联列表、GIP 矩阵（`M_GSM`/`D_GSM`）、64 维病理图像特征（见下） |
| `docs/` | 代码流程解读（与论文方法节一一对应） |

## 环境

- Python 3.9+，PyTorch，numpy，pandas，scikit-learn，scipy

## 数据

`HMDD2.0/` 与 `HMDD3.2/` 已随仓库提供，各含：

- `all_mirna_disease_pairs.csv`：miRNA–疾病关联列表（HMDD 数据库，https://www.cuilab.cn/hmdd/ ）；
- `M_GSM` / `D_GSM`：**由关联矩阵自身计算的高斯交互剖面核（GIP）矩阵**——分别取关联矩阵的行向量 / 列向量做高斯变换得到，不依赖任何外部功能相似性或语义相似性数据（对应论文 3.2 节）；
- `img_fused_features_HMDDv*.npy`：64 维病理图像特征，按论文参考文献 [7] 的 EMGMDA 流程离线提取，样本对与 `all_mirna_disease_pairs.csv` 的 1:1 平衡采样结果逐行对齐；
- `miRNA_name.csv` / `disease name.csv`（v3.2 为 `miRNA number.csv` / `disease name.csv`）：实体编号到名称的映射，供案例研究脚本使用。

## 复现

```bash
python runners/01_ablation_3.2.py     # 表 1 / 表 2：整体性能与模块消融（HMDD v3.2）
python runners/03_coldstart_3.2.py    # 表 6：冷启动评估
python runners/09_loss_3.2.py         # 损失函数消融
# 02/04–08/10 为 HMDD v2.0 及候选排序等对应实验
```

## 引用

> KANMDPredictor：融合 KAN 图编码与病理图像旁路的 miRNA–疾病关联预测（投稿中）
