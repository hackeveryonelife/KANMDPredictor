"""Adaptive Multi-order Moment Graph Convolution (v2)
"""


import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from kan_layer import KANLinear
from gpu_utils import ensure_sparse_coalesced


def _mm(adj, x):
    """按邻接矩阵是否稀疏选择乘法，避免 `adj.is_sparse` 方法当属性用的 bug。"""
    if adj.is_sparse:
        return torch.sparse.mm(adj, x)
    return torch.matmul(adj, x)


class AdaptiveMMConv(nn.Module):
    """多阶矩自适应图卷积。

    参数
    ----
    in_features / out_features : 通道维
    max_moment               : 最高矩阶（1 表示退化为普通 GCN，消融用）
    kan_grid / kan_order      : KAN 样条配置
    rank                     : 每阶低秩调制秩（v2 新增，替代独立 KANLinear）
    residual                 : 是否加输入残差
    gate_temperature         : 门控温度初始值（退火到 gate_temperature_min）
    use_kan                  : False 时全部替换为 nn.Linear（KAN 消融）
    """


    def __init__(self, in_features, out_features, max_moment=6,
                 kan_grid=5, kan_order=3, residual=True, use_kan=True,
                 rank=8, gate_temperature=1.0, gate_temperature_min=0.08,
                 topk_gate=True, topk=2, gumbel_noise=0.5,
                 moment_multihop=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.max_moment = max_moment
        self.residual = residual
        self.use_kan = use_kan
        self.moment_multihop = moment_multihop
        self.rank = min(rank, in_features, out_features)
        self.topk_gate = topk_gate
        self.topk = max(1, min(topk, max_moment))
        self.gumbel_noise = gumbel_noise

        # ---- 基础聚合权重 ----
        if use_kan:
            self.weight = KANLinear(in_features, out_features, kan_grid, kan_order, bias=False)
        else:
            self.weight = nn.Linear(in_features, out_features, bias=False)

        if use_kan:
            self.moment_transform = KANLinear(in_features, out_features, kan_grid, kan_order)
        else:
            self.moment_transform = nn.Linear(in_features, out_features)
        self.moment_mod = nn.ModuleList([
            nn.Linear(in_features, out_features, bias=False) for _ in range(max_moment)
        ])
        for m in self.moment_mod:
            # 小随机初始化：打破各阶的对称性。若零初始化，则各阶在训练初期
            # 输出完全相同，门控在起点处没有任何可区分的信号。
            nn.init.normal_(m.weight, std=1.0 / math.sqrt(in_features))

        self.n_high = max(0, max_moment - 1)
        self.moment_logits = Parameter(torch.full((self.n_high,), -2.0))
        # 内容相关项：输入含各阶矩的逐节点能量，让门控"看得见"矩再决定开不开
        self.gate_score = nn.Sequential(
            nn.Linear(in_features + max_moment, 32), nn.SiLU(),
            nn.Linear(32, self.n_high)
        )
        # 内容打分零初始化，起点处各高阶门一律等于 sigmoid(-2)，由数据分化
        nn.init.zeros_(self.gate_score[2].weight)
        nn.init.zeros_(self.gate_score[2].bias)
        self.gate_temperature = gate_temperature
        self.gate_temperature_min = gate_temperature_min
        self._temp_init = gate_temperature
        self._total_epochs = 100
        self._last_weights = None

        # ---- 残差投影 ----
        if residual and in_features != out_features:
            self.res_proj = (KANLinear(in_features, out_features, kan_grid, kan_order)
                             if use_kan else nn.Linear(in_features, out_features))
        else:
            self.res_proj = nn.Identity()

    def _propagate(self, adj, x, hops):
        """把 x 沿邻接矩阵传播 hops 跳（稀疏图则重复稀疏乘，等价于 A^hops · x）。"""
        for _ in range(max(0, int(hops))):
            x = _mm(adj, x)
        return x

    def stable_moment_calculation(self, x, adj, moment_order):
        """中心化 k 阶矩。
        """

        eps = 1e-8
        hops = moment_order if self.moment_multihop else 1
        mu = self._propagate(adj, x, hops)
        if moment_order == 1:
            return mu
        x_centered = x - mu
        if moment_order == 2:
            var = self._propagate(adj, x_centered.pow(2), hops)
            return torch.sqrt(torch.clamp(var, min=eps))
        gamma = self._propagate(adj, x_centered.pow(moment_order), hops)
        gamma_abs = torch.clamp(gamma.abs(), min=eps)
        # exp(log|γ|/k) 把 k 阶矩压回可比的量纲，保留符号
        out = torch.exp(torch.log(gamma_abs) / moment_order)
        if moment_order % 2 == 1:
            out = out * torch.sign(gamma)
        return out

    def moment_gate(self, x, moment_list=None):
        """逐节点门控：返回 (gates[N, K-1], temperature)，gates 对应 2..K 阶。
        """

        if self.n_high == 0:
            return x.new_zeros(x.shape[0], 0), self.gate_temperature
        # 门控输入 = 节点特征 + 各阶矩的逐节点能量，让门控"看得见"矩再决策
        if moment_list is None:
            norms = x.new_zeros(x.shape[0], self.max_moment)
        else:
            norms = torch.stack([m.pow(2).mean(1) for m in moment_list], dim=1)
        x_in = torch.cat([x, norms], dim=-1)
        content_score = self.gate_score(x_in)                 # [N, K-1]
        logits = self.moment_logits.unsqueeze(0) + content_score   # [N, K-1]

        if not self.topk_gate:
            return torch.sigmoid(logits), self.gate_temperature

        kk = min(max(0, self.topk - 1), self.n_high)
        if kk == 0:
            return torch.zeros_like(logits), self.gate_temperature
        logits_sel = logits
        if self.training and self.gumbel_noise > 0:
            # Gumbel 噪声提供探索，并随训练进度线性退火：
            # 前期大（充分探索各阶），后期趋 0（让学到的 logits 主导）。
            noise = self.gumbel_noise * max(
                0.0, 1.0 - getattr(self, "_epoch_frac", 0.0))
            if noise > 1e-6:
                u = torch.rand_like(logits).clamp_(1e-6, 1 - 1e-6)
                logits_sel = logits + noise * (-torch.log(-torch.log(u)))
        top_idx = torch.topk(logits_sel, kk, dim=-1).indices  # [N, kk]
        # 直通：幅度门可导（梯度经 sigmoid 流向被选中的阶），
        # 未选中位置梯度为 0，由 Gumbel 探索兜底。
        mask = torch.zeros_like(logits).scatter_(-1, top_idx, 1.0)
        gates = torch.sigmoid(logits) * mask
        return gates, self.gate_temperature

    def forward(self, input, adj, h0, lamda, alpha, l, beta=0.1):
        theta = math.log(lamda / l + 1)
        if adj.is_sparse:
            adj = ensure_sparse_coalesced(adj)

        h_agg = _mm(adj, input)
        h_agg = (1 - alpha) * h_agg + alpha * h0

        # ---- 基础聚合分支 ----
        h_i = self.weight(h_agg)
        h_i = theta * h_i + (1 - theta) * h_agg

        # ---- 矩分支（v4）：1 阶主干 + 高阶残差增量 ----
        moment_list = []
        for k in range(self.max_moment):
            m_k = self.stable_moment_calculation(h0, adj, k + 1)
            t_k = self.moment_transform(m_k) + self.moment_mod[k](m_k)
            moment_list.append(t_k)

        # 1 阶恒定保留，权重恒为 1，不参与任何竞争
        h_moment = moment_list[0]
        gates, temp = self.moment_gate(h0, moment_list)      # [N, K-1]
        for j in range(self.n_high):
            h_moment = h_moment + gates[:, j:j + 1] * moment_list[j + 1]

        output = (1 - beta) * h_i + beta * h_moment
        if self.residual:
            output = output + self.res_proj(input)

        # 归一化的相对贡献占比：仅用于阶重要性图与门控自检（和为 1，
        # 非零个数 = 1 个主干 + topk-1 个打开的高阶 = topk）。
        if self.n_high == 0:
            weights = torch.ones(h0.shape[0], 1,
                                 device=h0.device, dtype=h0.dtype)
        else:
            w_full = torch.cat([torch.ones_like(gates[:, :1]), gates], dim=1)
            weights = w_full / w_full.sum(1, keepdim=True).clamp(min=1e-8)
        self._last_weights = weights.detach()

        return output, {
            'moment_weights': weights.detach(),
            'gate_logits_penalty': (self.moment_logits ** 2).sum() * 0.0,
            'gate_entropy': -(weights * torch.log(weights + 1e-8)).sum(1).mean(),
            'gate_temperature': temp,
        }

    @torch.no_grad()
    def last_gate_distribution(self):
        """返回最近一次前向中逐节点门控的平均分布 [K]。
        """

        if self._last_weights is None:
            return torch.softmax(self.moment_logits.detach(), dim=0)
        return self._last_weights.mean(dim=0)

    @torch.no_grad()
    def anneal_temperature(self, epoch_frac=0.0, decay=0.97):
        """每个 epoch 结束后调用：温度逐步下降使门控稀疏化。
        """

        target = max(self.gate_temperature_min,
                     self._temp_init * (decay ** max(1, int(epoch_frac * self._total_epochs))))
        self.gate_temperature = max(target, self.gate_temperature_min)
        # 同步记录训练进度，供 Gumbel 噪声退火使用
        self._epoch_frac = float(epoch_frac)