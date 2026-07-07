"""DL 模型族 v2 — 统一输入 InputAdapter(数值 + 类别 embedding + mask),共享 backbone。

任务:
- ClassifierHead → 中心点 12 类岩相
- ReconstructionHead → 中心点 1 维回归(mask 掉某条曲线时预测它)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _center_pool(h: torch.Tensor) -> torch.Tensor:
    return h[:, h.size(1) // 2, :]


class InputAdapter(nn.Module):
    """(X_num B,T,Fn) + (X_cat B,T,Fc) + (mask B,T,Fn) → (B,T,d_model)。"""
    def __init__(self, num_dim: int, cat_sizes: list[int], emb_dim: int = 8, d_model: int = 96):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(s, emb_dim, padding_idx=0) for s in cat_sizes])
        d_in = num_dim + len(cat_sizes) * emb_dim + num_dim
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.d_model = d_model

    def forward(self, x_num, x_cat, mask):
        cats = torch.cat([emb(x_cat[..., i]) for i, emb in enumerate(self.embs)], dim=-1)
        z = torch.cat([x_num, cats, mask], dim=-1)
        return self.proj(z)


class MaskGatedAdapter(nn.Module):
    """Ultra:mask 作 gate 控 X_num 信息流;cat emb + ts 注入。"""
    def __init__(self, num_dim: int, cat_sizes: list[int], emb_dim: int = 8, d_model: int = 128):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(s, emb_dim, padding_idx=0) for s in cat_sizes])
        self.gate = nn.Linear(num_dim * 2, num_dim)  # mask + num → gate weights
        self.num_proj = nn.Linear(num_dim, d_model // 2)
        self.cat_proj = nn.Linear(len(cat_sizes) * emb_dim, d_model // 4)
        self.ts_proj = nn.Linear(2, d_model // 4)
        self.fuse = nn.Sequential(nn.LayerNorm(d_model), nn.GELU())
        self.d_model = d_model

    def forward(self, x_num, x_cat, mask, ts=None):
        # mask gate: 每列特征按 mask × 学到的 gate 加权
        g = torch.sigmoid(self.gate(torch.cat([x_num, mask], dim=-1)))
        x_gated = x_num * g * mask  # 缺失位置归 0,有效位置按 g 调节
        n = self.num_proj(x_gated)
        cats = torch.cat([emb(x_cat[..., i]) for i, emb in enumerate(self.embs)], dim=-1)
        c = self.cat_proj(cats)
        if ts is None:
            ts = torch.ones(x_num.shape[:-1], device=x_num.device)
        ts_feat = torch.stack([ts, torch.log(ts.clamp(min=1e-3))], dim=-1)
        t = self.ts_proj(ts_feat)
        z = torch.cat([n, c, t], dim=-1)
        return self.fuse(z)


# ====== Backbones ======

class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class _ProbSparseAttention(nn.Module):
    def __init__(self, d_model, nhead, factor=5, p=0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead; self.d_head = d_model // nhead; self.factor = factor
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model); self.drop = nn.Dropout(p)
    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.nhead, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.nhead, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.nhead, self.d_head).transpose(1, 2)
        u = max(1, min(T, int(self.factor * math.log(T + 1))))
        sample = torch.randperm(T, device=x.device)[: min(T, u * 5)]
        scores_sample = torch.matmul(q, k[:, :, sample].transpose(-2, -1)) / math.sqrt(self.d_head)
        m_q = scores_sample.max(dim=-1).values - scores_sample.mean(dim=-1)
        top_idx = m_q.topk(u, dim=-1).indices
        q_top = torch.gather(q, 2, top_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_head))
        attn = torch.softmax(torch.matmul(q_top, k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
        ctx_top = torch.matmul(self.drop(attn), v)
        ctx = v.mean(dim=2, keepdim=True).expand(-1, -1, T, -1).clone()
        ctx.scatter_(2, top_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_head), ctx_top)
        return self.out(ctx.transpose(1, 2).reshape(B, T, -1))


class _AutoCorrelation(nn.Module):
    def __init__(self, d_model, nhead, factor=3, p=0.1):
        super().__init__()
        self.nhead = nhead; self.d_head = d_model // nhead; self.factor = factor
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model); self.drop = nn.Dropout(p)
    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.nhead, self.d_head).permute(0, 2, 3, 1)
        k = k.view(B, T, self.nhead, self.d_head).permute(0, 2, 3, 1)
        v = v.view(B, T, self.nhead, self.d_head).permute(0, 2, 3, 1)
        corr = torch.fft.irfft(torch.fft.rfft(q, dim=-1) * torch.fft.rfft(k, dim=-1).conj(), n=T, dim=-1).mean(dim=2)
        k_top = max(1, int(self.factor * math.log(T + 1)))
        top_w, top_idx = corr.topk(k_top, dim=-1)
        top_w = torch.softmax(top_w, dim=-1)
        t_arange = torch.arange(T, device=v.device)
        idx = (t_arange.view(1, 1, 1, T) + top_idx.unsqueeze(-1)) % T
        idx_exp = idx.unsqueeze(3).expand(-1, -1, -1, self.d_head, -1)
        v_exp = v.unsqueeze(2).expand(-1, -1, k_top, -1, -1)
        v_shift = torch.gather(v_exp, dim=-1, index=idx_exp)
        out = (v_shift * top_w.view(B, self.nhead, k_top, 1, 1)).sum(dim=2).permute(0, 3, 1, 2).reshape(B, T, -1)
        return self.out(out)


class _RNNBack(nn.Module):
    """统一 RNN backbone — variant ∈ {rnn,gru,lstm,bilstm,bigru,birnn}。"""
    def __init__(self, d_model, hidden=128, n_layers=2, p=0.2,
                 cell: str = "lstm", bi: bool = False):
        super().__init__()
        Cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = Cls(d_model, hidden, num_layers=n_layers, batch_first=True,
                        bidirectional=bi, dropout=p if n_layers > 1 else 0.0)
        self.out_dim = (2 if bi else 1) * hidden
    def forward(self, z):
        h, _ = self.rnn(z); return h


def _LSTMBack(d_model, **kw): return _RNNBack(d_model, cell="lstm", bi=True, **kw)


class _TransformerBack(nn.Module):
    def __init__(self, d_model, nhead=4, n_layers=3, p=0.1, max_len=256):
        super().__init__()
        self.pe = _PositionalEncoding(d_model, max_len)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                             dropout=p, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.out_dim = d_model
    def forward(self, z):
        return self.enc(self.pe(z))


class _AttnBlock(nn.Module):
    def __init__(self, attn, d_model, p):
        super().__init__()
        self.attn = attn; self.ln1 = nn.LayerNorm(d_model); self.drop = nn.Dropout(p)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.ln2 = nn.LayerNorm(d_model)
    def forward(self, x):
        x = self.ln1(x + self.drop(self.attn(x)))
        return self.ln2(x + self.drop(self.ff(x)))


class _StackBack(nn.Module):
    def __init__(self, d_model, attn_cls, nhead=4, n_layers=3, p=0.1, max_len=256, **kw):
        super().__init__()
        self.pe = _PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList([_AttnBlock(attn_cls(d_model, nhead, p=p, **kw), d_model, p)
                                       for _ in range(n_layers)])
        self.out_dim = d_model
    def forward(self, z):
        z = self.pe(z)
        for b in self.blocks: z = b(z)
        return z


class _CfCBack(nn.Module):
    """基础 CfC backbone — 用于 v2 baseline 比较。"""
    def __init__(self, d_model, hidden=96):
        super().__init__()
        from ncps.torch import CfC
        self.cfc = CfC(d_model, hidden, return_sequences=True)
        self.out_dim = hidden
    def forward(self, z):
        h, _ = self.cfc(z); return h


class _CfCBackV3a(nn.Module):
    """v3a: 把 DEPTH 间隔 ts(log)拼到 input → CfC。绕开 ncps timespans 接口的 bug。"""
    def __init__(self, d_model, hidden=128):
        super().__init__()
        from ncps.torch import CfC
        self.ts_proj = nn.Linear(2, d_model)  # ts + log-ts
        self.cfc = CfC(d_model, hidden, return_sequences=True)
        self.out_dim = hidden
    def forward(self, z, ts=None):
        if ts is not None:
            ts_feat = torch.stack([ts, torch.log(ts.clamp(min=1e-3))], dim=-1)
            z = z + self.ts_proj(ts_feat)
        h, _ = self.cfc(z)
        return h


class _CfCBackV3b(nn.Module):
    """v3b: 1D Conv 局部高频提特征 → CfC。治 LNN 对突变不敏感。"""
    def __init__(self, d_model, hidden=128, conv_k=5):
        super().__init__()
        from ncps.torch import CfC
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, conv_k, padding=conv_k // 2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, conv_k, padding=conv_k // 2),
            nn.GELU(),
        )
        self.cfc = CfC(d_model, hidden, return_sequences=True)
        self.out_dim = hidden
    def forward(self, z):
        # z: (B,T,D) → conv on T → CfC
        z_c = self.conv(z.transpose(1, 2)).transpose(1, 2) + z
        h, _ = self.cfc(z_c); return h


class _CfCBackV3c(nn.Module):
    """v3c: 大 CfC,hidden 192。"""
    def __init__(self, d_model, hidden=192):
        super().__init__()
        from ncps.torch import CfC
        self.cfc = CfC(d_model, hidden, return_sequences=True)
        self.out_dim = hidden
    def forward(self, z):
        h, _ = self.cfc(z); return h


class _CfCBackUltra(nn.Module):
    """v4 Ultra:双向 + 2 层残差 CfC + Conv 前端 + Attn pool。
    架构图:
        Conv1D(k=5) ×2 + 残差 → 局部高频
        CfC_fwd (h=128) ┐
        CfC_bwd (h=128) ┴→ concat (B,T,256)
        Layer 2: CfC_fwd' + CfC_bwd' + 残差
        Attn pooling → (B, 256)
    """
    def __init__(self, d_model, hidden=128, conv_k=5, p=0.25):
        super().__init__()
        from ncps.torch import CfC
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, conv_k, padding=conv_k // 2, groups=4), nn.GELU(),
            nn.Conv1d(d_model, d_model, conv_k, padding=conv_k // 2, groups=4), nn.GELU(),
        )
        self.cfc1_fwd = CfC(d_model, hidden, return_sequences=True)
        self.cfc1_bwd = CfC(d_model, hidden, return_sequences=True)
        self.ln1 = nn.LayerNorm(2 * hidden)
        self.drop1 = nn.Dropout(p)
        self.cfc2_fwd = CfC(2 * hidden, hidden, return_sequences=True)
        self.cfc2_bwd = CfC(2 * hidden, hidden, return_sequences=True)
        self.ln2 = nn.LayerNorm(2 * hidden)
        self.drop2 = nn.Dropout(p)
        # residual projection (d_model → 2*hidden)
        self.res_proj = nn.Linear(d_model, 2 * hidden) if d_model != 2 * hidden else nn.Identity()
        # attention pooling
        self.attn_q = nn.Parameter(torch.randn(2 * hidden) * 0.02)
        self.out_dim = 2 * hidden
        self._use_attn_pool = True

    def _bi_cfc(self, cfc_fwd, cfc_bwd, z):
        h_fwd, _ = cfc_fwd(z)
        h_bwd_in = torch.flip(z, dims=[1])
        h_bwd, _ = cfc_bwd(h_bwd_in)
        h_bwd = torch.flip(h_bwd, dims=[1])
        return torch.cat([h_fwd, h_bwd], dim=-1)

    def forward(self, z, ts=None):
        # Conv 前端 + 残差
        z_c = self.conv(z.transpose(1, 2)).transpose(1, 2) + z
        # Layer 1 双向 CfC
        h1 = self._bi_cfc(self.cfc1_fwd, self.cfc1_bwd, z_c)
        h1 = self.ln1(h1 + self.res_proj(z_c))
        h1 = self.drop1(h1)
        # Layer 2 双向 CfC + 残差
        h2 = self._bi_cfc(self.cfc2_fwd, self.cfc2_bwd, h1)
        h2 = self.ln2(h2 + h1)
        h2 = self.drop2(h2)
        return h2

    def pool(self, h):
        s = (h @ self.attn_q) / (self.out_dim ** 0.5)
        w = torch.softmax(s, dim=1).unsqueeze(-1)
        return (h * w).sum(dim=1)


class _CfCBackV3d(nn.Module):
    """v3d: Conv + CfC + 时间戳注入 + Attention pooling 一体化。"""
    def __init__(self, d_model, hidden=128, conv_k=5):
        super().__init__()
        from ncps.torch import CfC
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, conv_k, padding=conv_k // 2), nn.GELU(),
            nn.Conv1d(d_model, d_model, conv_k, padding=conv_k // 2), nn.GELU(),
        )
        self.ts_proj = nn.Linear(2, d_model)
        self.cfc = CfC(d_model, hidden, return_sequences=True)
        self.attn_q = nn.Parameter(torch.randn(hidden) * 0.02)
        self.out_dim = hidden
        self._use_attn_pool = True
    def forward(self, z, ts=None):
        z_c = self.conv(z.transpose(1, 2)).transpose(1, 2) + z
        if ts is not None:
            ts_feat = torch.stack([ts, torch.log(ts.clamp(min=1e-3))], dim=-1)
            z_c = z_c + self.ts_proj(ts_feat)
        h, _ = self.cfc(z_c)
        return h
    def pool(self, h):
        # attention pooling: q · h_t / sqrt(d)
        s = (h @ self.attn_q) / (self.out_dim ** 0.5)
        w = torch.softmax(s, dim=1).unsqueeze(-1)
        return (h * w).sum(dim=1)


# ====== Unified Model ======

class SeqModel(nn.Module):
    """Adapter → Backbone → Head。某些 backbone 支持 timespans + 自定义 pool。"""
    def __init__(self, num_dim, cat_sizes, backbone: str, head: str,
                 n_classes: int = 12, d_model: int = 96, p: float = 0.1):
        super().__init__()
        self.adapter = InputAdapter(num_dim, cat_sizes, emb_dim=8, d_model=d_model)
        self.backbone_name = backbone
        if backbone == "rnn":
            self.back = _RNNBack(d_model, cell="rnn", bi=False)
        elif backbone == "gru":
            self.back = _RNNBack(d_model, cell="gru", bi=True)
        elif backbone == "lstm":
            self.back = _RNNBack(d_model, cell="lstm", bi=False)
        elif backbone == "bilstm":
            self.back = _RNNBack(d_model, cell="lstm", bi=True)
        elif backbone == "transformer":
            self.back = _TransformerBack(d_model, p=p)
        elif backbone == "informer":
            self.back = _StackBack(d_model, _ProbSparseAttention, p=p)
        elif backbone == "autoformer":
            self.back = _StackBack(d_model, _AutoCorrelation, p=p)
        elif backbone == "lnn":
            self.back = _CfCBack(d_model)
        elif backbone == "lnn_v3a":
            self.back = _CfCBackV3a(d_model)
        elif backbone == "lnn_v3b":
            self.back = _CfCBackV3b(d_model)
        elif backbone == "lnn_v3c":
            self.back = _CfCBackV3c(d_model)
        elif backbone == "lnn_v3d":
            self.back = _CfCBackV3d(d_model)
        elif backbone == "lnn_ultra":
            # Ultra 用 MaskGatedAdapter + Bi-CfC-2L + Conv + AttnPool,d_model 128
            self.adapter = MaskGatedAdapter(num_dim, cat_sizes, emb_dim=8, d_model=128)
            self.back = _CfCBackUltra(128, hidden=128, p=p if p > 0.2 else 0.25)
        else:
            raise ValueError(backbone)
        out_dim = self.back.out_dim
        if head == "cls":
            self.head = nn.Sequential(nn.LayerNorm(out_dim), nn.Dropout(p), nn.Linear(out_dim, n_classes))
        elif head == "reg":
            self.head = nn.Sequential(nn.LayerNorm(out_dim), nn.Dropout(p), nn.Linear(out_dim, 1))
        else:
            raise ValueError(head)

    def forward(self, x_num, x_cat, mask, timespans=None):
        if self.backbone_name == "lnn_ultra":
            z = self.adapter(x_num, x_cat, mask, ts=timespans)
        else:
            z = self.adapter(x_num, x_cat, mask)
        if self.backbone_name in ("lnn_v3a", "lnn_v3d", "lnn_ultra") and timespans is not None:
            h = self.back(z, ts=timespans)
        else:
            h = self.back(z)
        if getattr(self.back, "_use_attn_pool", False):
            pooled = self.back.pool(h)
        else:
            pooled = _center_pool(h)
        return self.head(pooled)


MODEL_NAMES = [
    "rnn", "gru", "lstm", "bilstm",
    "transformer", "informer", "autoformer",
    "lnn", "lnn_v3a", "lnn_v3b", "lnn_v3c", "lnn_v3d", "lnn_ultra",
]


def build(name: str, num_dim: int, cat_sizes: list[int], head: str = "cls", **kw) -> SeqModel:
    return SeqModel(num_dim, cat_sizes, backbone=name, head=head, **kw)
