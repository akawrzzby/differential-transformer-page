"""Minimal GPT implementation for reproducing the attention design in
"Differential Transformer" (ICLR 2025, arXiv:2410.05258).

The code follows the architecture of the official unilm implementation:
  * pre-RMSNorm blocks, SwiGLU FFN, RoPE, no bias
  * Transformer baseline: n_head heads of dimension n_embd / n_head
  * Diff Transformer: n_head / 2 differential heads, each composed of two
    attention maps with head dimension n_embd / n_head and a value of dimension
    2 * (n_embd / n_head).  This keeps the parameter count / FLOPs equal to
    the baseline with n_head heads.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 12                 # baseline heads; diff uses n_head // 2
    n_embd: int = 384
    mlp_ratio: float = 8.0 / 3.0     # SwiGLU hidden dim = round_to_64(ratio * n_embd)
    dropout: float = 0.0
    bias: bool = False
    rope_theta: float = 10000.0
    attention: str = "transformer"   # "transformer" or "diff"
    lambda_init_mode: str = "default"  # "default", "const", "const0.8", "const0.5"
    lambda_init_const: float = 0.8
    use_subln: bool = True           # head-wise RMSNorm (GroupNorm in the paper)
    tie_embeddings: bool = True

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight).type_as(x)


def build_rope_cache(block_size: int, head_dim: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(block_size).float()
    freqs = torch.outer(t, inv_freq)          # (T, D/2)
    return torch.cos(freqs), torch.sin(freqs)  # (T, D/2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, T, H, D); cos/sin: (T, D/2)."""
    T = x.shape[1]
    c = cos[:T].view(1, T, 1, -1).to(dtype=x.dtype, device=x.device)
    s = sin[:T].view(1, T, 1, -1).to(dtype=x.dtype, device=x.device)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.stack((o1, o2), dim=-1).flatten(-2)


def lambda_init_fn(depth: int) -> float:
    """0-based layer index; matches the official implementation."""
    return 0.8 - 0.6 * math.exp(-0.3 * depth)


def _causal_mask(T: int, device) -> torch.Tensor:
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)


class StandardAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        assert self.head_dim * self.n_head == cfg.n_embd
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.subln = RMSNorm(self.head_dim, eps=1e-5) if cfg.use_subln else None

    def forward(self, x, cos, sin, need_weights=False):
        B, T, D = x.shape
        H, hd = self.n_head, self.head_dim
        q = self.q_proj(x).view(B, T, H, hd)
        k = self.k_proj(x).view(B, T, H, hd)
        v = self.v_proj(x).view(B, T, H, hd)
        q = apply_rope(q, cos, sin).transpose(1, 2)  # B,H,T,hd
        k = apply_rope(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)                        # B,H,T,hd
        scores = torch.matmul(q, k.transpose(-1, -2)) * (hd ** -0.5)
        scores = scores.masked_fill(_causal_mask(T, x.device), float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(scores.dtype)  # B,H,T,T
        out = torch.matmul(attn, v)                                # B,H,T,hd
        if self.subln is not None:
            out = self.subln(out)
        out = out.transpose(1, 2).reshape(B, T, D)
        out = self.out_proj(out)
        aux = {"attn": attn, "logits": scores} if need_weights else None
        return out, aux


class DiffAttention(nn.Module):
    def __init__(self, cfg: GPTConfig, depth: int):
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head // 2       # number of differential heads
        assert self.n_head > 0
        self.head_dim = cfg.n_embd // cfg.n_head  # same head dim as baseline
        assert 2 * self.n_head * self.head_dim == cfg.n_embd
        self.lambda_init_mode = cfg.lambda_init_mode
        if self.lambda_init_mode == "default":
            self.lambda_init = lambda_init_fn(depth)
        elif self.lambda_init_mode == "const":
            self.lambda_init = cfg.lambda_init_const
        elif self.lambda_init_mode == "const0.8":
            self.lambda_init = 0.8
        elif self.lambda_init_mode == "const0.5":
            self.lambda_init = 0.5
        else:
            raise ValueError(f"unknown lambda_init_mode: {self.lambda_init_mode}")
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        # lambda = exp(lambda_q1 . lambda_k1) - exp(lambda_q2 . lambda_k2) + lambda_init
        self.lambda_q1 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.head_dim) * 0.1)
        self.subln = RMSNorm(2 * self.head_dim, eps=1e-5) if cfg.use_subln else None
        self.scale = 1.0 - self.lambda_init

    def forward(self, x, cos, sin, need_weights=False):
        B, T, D = x.shape
        H, hd = self.n_head, self.head_dim
        # q/k: 2H sub-heads of width hd.  v: H heads of width 2*hd.
        q = self.q_proj(x).view(B, T, 2 * H, hd)
        k = self.k_proj(x).view(B, T, 2 * H, hd)
        v = self.v_proj(x).view(B, T, H, 2 * hd)
        q = apply_rope(q, cos, sin).transpose(1, 2)  # B,2H,T,hd
        k = apply_rope(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)                        # B,H,T,2hd
        scores = torch.matmul(q, k.transpose(-1, -2)) * (hd ** -0.5)  # B,2H,T,T
        scores = scores.masked_fill(_causal_mask(T, x.device), float("-inf"))
        a = F.softmax(scores.float(), dim=-1).to(scores.dtype)
        a = a.view(B, H, 2, T, T)                    # pairs of consecutive sub-heads
        a1, a2 = a[:, :, 0], a[:, :, 1]
        lam = (
            torch.exp((self.lambda_q1 * self.lambda_k1).sum())
            - torch.exp((self.lambda_q2 * self.lambda_k2).sum())
            + self.lambda_init
        ).float()
        a_diff = a1.float() - lam * a2.float()
        out = torch.matmul(a_diff.to(v.dtype), v)    # B,H,T,2hd
        if self.subln is not None:
            out = self.subln(out)
        out = out * self.scale
        out = out.transpose(1, 2).reshape(B, T, D)
        out = self.out_proj(out)
        aux = {"attn": a_diff, "attn1": a1, "attn2": a2, "logits": scores, "lambda": lam} if need_weights else None
        return out, aux


class SwiGLU(nn.Module):
    def __init__(self, n_embd: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(n_embd, hidden, bias=False)  # gate
        self.w2 = nn.Linear(n_embd, hidden, bias=False)  # up
        self.w3 = nn.Linear(hidden, n_embd, bias=False)  # down

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        if cfg.attention == "diff":
            self.attn = DiffAttention(cfg, layer_idx)
        elif cfg.attention == "transformer":
            self.attn = StandardAttention(cfg)
        else:
            raise ValueError(cfg.attention)
        self.norm2 = RMSNorm(cfg.n_embd)
        hidden = int(cfg.n_embd * cfg.mlp_ratio)
        hidden = ((hidden + 63) // 64) * 64
        self.mlp = SwiGLU(cfg.n_embd, hidden)

    def forward(self, x, cos, sin, need_weights=False):
        h, aux = self.attn(self.norm1(x), cos, sin, need_weights=need_weights)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, aux


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("w3.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        cos, sin = build_rope_cache(cfg.block_size, cfg.n_embd // cfg.n_head, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, need_weights=False, collect_hidden=False,
                return_logits=True):
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.cfg.block_size}")
        x = self.drop(self.tok_emb(idx))
        aux_layers = []
        hiddens = [] if collect_hidden else None
        for block in self.blocks:
            x, aux = block(x, self.rope_cos, self.rope_sin, need_weights=need_weights)
            aux_layers.append(aux)
            if collect_hidden:
                hiddens.append(x)
        x = self.norm_f(x)
        logits = self.lm_head(x) if (return_logits or targets is not None) else None
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        aux = {"layers": aux_layers, "hidden": hiddens} if (need_weights or collect_hidden) else None
        return logits, loss, aux

    def num_params(self, non_embedding: bool = False) -> int:
        seen = set()
        n = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                n += p.numel()
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.lm_head.weight.numel()
        return n
