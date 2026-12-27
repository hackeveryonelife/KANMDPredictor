"""主模型（v2）：修正消融中"融合模块无差异"的根因。
"""


import torch
import torch.nn as nn

from kan_layer import KANLinear
from kan_mmconv_v2 import AdaptiveMMConv


class KANBlockAblation(nn.Module):
    def __init__(self, dim_in, dim_out, grid=5, order=3, use_kan=True):
        super().__init__()
        self.act = nn.SiLU()
        if use_kan:
            self.layer1 = KANLinear(dim_in, dim_out, grid_size=grid, spline_order=order)
            self.layer2 = KANLinear(dim_out, dim_out, grid_size=grid, spline_order=order)
            self.shortcut = (KANLinear(dim_in, dim_out, grid_size=grid, spline_order=order)
                             if dim_in != dim_out else nn.Identity())
        else:
            self.layer1 = nn.Linear(dim_in, dim_out)
            self.layer2 = nn.Linear(dim_out, dim_out)
            self.shortcut = nn.Linear(dim_in, dim_out) if dim_in != dim_out else nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        x = self.act(self.layer1(x))
        x = self.layer2(x)
        return x + res


class KANNonlinearFusionAblation(nn.Module):
    """逐维自适应融合（v2：门控可见分支差异）。
    """


    def __init__(self, input_dim, grid=5, order=3, use_kan=True, use_fusion=True):
        super().__init__()
        self.use_fusion = use_fusion
        if use_fusion:
            # 输入维度：x1, x2, |x1-x2|, x1*x2  →  4*dim
            gate_in = 4 * input_dim
            if use_kan:
                self.fc1 = KANLinear(gate_in, input_dim, grid_size=grid, spline_order=order)
                self.fc2 = KANLinear(input_dim, input_dim, grid_size=grid, spline_order=order)
            else:
                self.fc1 = nn.Linear(gate_in, input_dim)
                self.fc2 = nn.Linear(input_dim, input_dim)
            self.act = nn.SiLU()
            # fc2 的权重与偏置一律置零 → 训练起点 delta ≡ 0，
            # 自适应融合**完全等价于平均融合**（见 forward 说明）。
            if use_kan:
                nn.init.zeros_(self.fc2.base_weight)
                nn.init.zeros_(self.fc2.spline_weight)
                if self.fc2.bias:
                    nn.init.zeros_(self.fc2.base_bias)
            else:
                nn.init.zeros_(self.fc2.weight)
                nn.init.zeros_(self.fc2.bias)
            # 偏移幅度（可学习）：限制增益，避免 tanh 输出直接压过基线
            self.delta_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x1, x2):
        """自适应融合 = 平均融合基线 + 逐维门控偏移。
        """

        if not self.use_fusion:
            return (x1 + x2) / 2          # 消融：直接平均
        diff = torch.abs(x1 - x2)
        inter = x1 * x2
        gate_input = torch.cat([x1, x2, diff, inter], dim=-1)
        delta = torch.tanh(self.fc2(self.act(self.fc1(gate_input))))
        return (x1 + x2) / 2 + self.delta_scale * delta


class KANGlobalFusionAblation(nn.Module):
    def __init__(self, input_dim, grid=5, order=3, use_kan=True, use_global=True):
        super().__init__()
        self.use_global = use_global
        if use_global:
            if use_kan:
                self.fc1 = KANLinear(input_dim, input_dim, grid_size=grid, spline_order=order)
                self.fc2 = KANLinear(input_dim, 1, grid_size=grid, spline_order=order)
            else:
                self.fc1 = nn.Linear(input_dim, input_dim)
                self.fc2 = nn.Linear(input_dim, 1)
            self.act = nn.SiLU()

    def forward(self, x):
        if not self.use_global:
            return x
        global_context = torch.mean(x, dim=0, keepdim=True)
        gate = torch.sigmoid(self.fc2(self.act(self.fc1(global_context))))
        return gate * x + (1 - gate) * global_context


class KANScoreHeadAblation(nn.Module):
    def __init__(self, dim, grid=5, order=3, use_img=False, img_dim=0, use_kan=True):
        super().__init__()
        self.use_img = use_img
        self.img_dim = img_dim
        input_dim = dim * 2 + (img_dim if use_img else 0)
        if use_kan:
            self.score_mlp = nn.Sequential(
                KANLinear(input_dim, dim, grid_size=grid, spline_order=order),
                nn.SiLU(),
                KANLinear(dim, dim // 2, grid_size=grid, spline_order=order),
                nn.SiLU(),
                KANLinear(dim // 2, 1, grid_size=grid, spline_order=order)
            )
        else:
            self.score_mlp = nn.Sequential(
                nn.Linear(input_dim, dim), nn.SiLU(),
                nn.Linear(dim, dim // 2), nn.SiLU(),
                nn.Linear(dim // 2, 1)
            )

    def forward(self, mic_emb, dis_emb, pairs, img_feat=None):
        dev = mic_emb.device
        if pairs.device != dev:
            pairs = pairs.to(dev)
        mic = mic_emb[pairs[:, 0]]
        dis = dis_emb[pairs[:, 1]]
        if self.use_img:
            if img_feat is None:
                pair_img = torch.zeros(mic.shape[0], self.img_dim,
                                       device=dev, dtype=mic.dtype)
            else:
                pair_img = img_feat.to(device=dev, dtype=mic.dtype)
            combined = torch.cat([mic, dis, pair_img], dim=-1)
        else:
            combined = torch.cat([mic, dis], dim=-1)
        return self.score_mlp(combined).flatten()


class KANMDPredictorAblation(nn.Module):
    def __init__(self, mic_dim=788, dis_dim=374, hidden_dim=128, grid=7, order=3,
                 max_moment=6, lamda=1.0, alpha=0.1, beta=0.5, use_img=False,
                 img_dim=0, lightweight=False, use_kan=True, use_fusion=True,
                 use_global=True, moment_rank=8, gate_temperature=1.0,
                 topk_gate=True, topk=2, gumbel_noise=0.5,
                 moment_multihop=False):
        super().__init__()
        self.lamda = lamda
        self.alpha = alpha
        self.beta = beta
        self.use_img = use_img

        self.mic_proj = KANBlockAblation(mic_dim, hidden_dim, grid, order, use_kan)
        self.dis_proj = KANBlockAblation(dis_dim, hidden_dim, grid, order, use_kan)

        # ---- 内部相似图卷积：残差基座 = mic_h / dis_h ----
        gkw = dict(max_moment=max_moment, kan_grid=grid, kan_order=order,
                   use_kan=use_kan, rank=moment_rank,
                   gate_temperature=gate_temperature,
                   topk_gate=topk_gate, topk=topk, gumbel_noise=gumbel_noise,
                   moment_multihop=moment_multihop)
        self.gcn_mic = AdaptiveMMConv(hidden_dim, hidden_dim, **gkw)
        self.gcn_dis = AdaptiveMMConv(hidden_dim, hidden_dim, **gkw)

        # ---- 关联二部图卷积（v2 关键：residual=False，独立基座）----
        # 原实现两分支都 +input 残差且 input 数值相同 → 门控无信号
        gkw_md = dict(gkw)
        gkw_md['residual'] = False          # 关联图分支不回填共享残差
        self.gcn_md1 = AdaptiveMMConv(hidden_dim, hidden_dim, **gkw_md)
        self.gcn_md2 = AdaptiveMMConv(hidden_dim, hidden_dim, **gkw_md)

        # 关联图分支的独立基座投影（与 mic_proj/dis_proj 参数不共享）
        self.md_proj = KANBlockAblation(hidden_dim, hidden_dim, grid, order, use_kan) \
            if use_kan else nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                          nn.Linear(hidden_dim, hidden_dim))

        self.fusion_mic = KANNonlinearFusionAblation(hidden_dim, grid, order, use_kan, use_fusion)
        self.fusion_dis = KANNonlinearFusionAblation(hidden_dim, grid, order, use_kan, use_fusion)
        self.global_mic = KANGlobalFusionAblation(hidden_dim, grid, order, use_kan, use_global)
        self.global_dis = KANGlobalFusionAblation(hidden_dim, grid, order, use_kan, use_global)

        self.mic_out = KANBlockAblation(hidden_dim, hidden_dim, grid, order, use_kan)
        self.dis_out = KANBlockAblation(hidden_dim, hidden_dim, grid, order, use_kan)

        self.score_head = KANScoreHeadAblation(hidden_dim, grid, order,
                                               use_img, img_dim, use_kan)

    def forward(self, mic_feat, dis_feat, adj_mic, adj_dis, adj_md,
                mic_n, dis_n, pairs=None, img_feat=None):
        mic_h = self.mic_proj(mic_feat)
        dis_h = self.dis_proj(dis_feat)

        # ---- 分支1：内部相似图（残差基座为各自的 mic_h / dis_h）----
        mic_sim, i_mic = self.gcn_mic(mic_h, adj_mic, mic_h, self.lamda, self.alpha, 1, self.beta)
        dis_sim, i_dis = self.gcn_dis(dis_h, adj_dis, dis_h, self.lamda, self.alpha, 1, self.beta)

        # ---- 分支2：关联二部图（独立基座，无共享残差）----
        all_h = torch.cat([mic_h, dis_h], dim=0)
        h0_md = self.md_proj(all_h)                     # 独立基座，参数不与分支1共享
        all_md, i_md1 = self.gcn_md1(h0_md, adj_md, h0_md, self.lamda, self.alpha, 1, self.beta)
        all_md_res = all_md
        all_md, i_md2 = self.gcn_md2(all_md, adj_md, h0_md, self.lamda, self.alpha, 2, self.beta)
        all_md = all_md + all_md_res                    # 仅关联图分支内部残差
        mic_md = all_md[:mic_n]
        dis_md = all_md[mic_n:]

        # ---- 融合 + 全局增强 ----
        mic_final = self.global_mic(self.fusion_mic(mic_sim, mic_md))
        dis_final = self.global_dis(self.fusion_dis(dis_sim, dis_md))

        mic_emb = self.mic_out(mic_final)
        dis_emb = self.dis_out(dis_final)

        # 汇总四个卷积模块的门控正则量与实际熵，供训练时加稀疏正则
        self._gate_entropy = torch.stack(
            [i_mic['gate_entropy'], i_dis['gate_entropy'],
             i_md1['gate_entropy'], i_md2['gate_entropy']]).mean()
        self._gate_logits_penalty = torch.stack(
            [i_mic['gate_logits_penalty'], i_dis['gate_logits_penalty'],
             i_md1['gate_logits_penalty'], i_md2['gate_logits_penalty']]).mean()

        if pairs is not None:
            logits = self.score_head(mic_emb, dis_emb, pairs, img_feat)
            return logits, mic_emb, dis_emb
        return mic_emb, dis_emb

    def gate_entropy(self):
        return getattr(self, "_gate_entropy", None)

    def gate_logits_penalty(self):
        return getattr(self, "_gate_logits_penalty", None)

    def collect_moment_weights(self):
        """汇总各卷积模块学到的阶权重（逐节点门控，取节点平均）。
        """

        out = {}
        for name in ('gcn_mic', 'gcn_dis', 'gcn_md1', 'gcn_md2'):
            mod = getattr(self, name, None)
            if mod is None or not hasattr(mod, 'moment_logits'):
                continue
            if hasattr(mod, 'last_gate_distribution'):
                w = mod.last_gate_distribution()      # 逐节点门控的节点平均
            else:
                w = torch.softmax(mod.moment_logits.detach(), dim=0)
            out[name] = w.cpu().numpy().ravel()
        return out

    def anneal_gates(self, epoch=0, total_epochs=100):
        """按训练进度退火各卷积模块的门控温度。"""
        for name in ('gcn_mic', 'gcn_dis', 'gcn_md1', 'gcn_md2'):
            mod = getattr(self, name, None)
            if mod is not None and hasattr(mod, 'anneal_temperature'):
                mod._total_epochs = max(1, total_epochs)
                mod.anneal_temperature(epoch / max(1, total_epochs))