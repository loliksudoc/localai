"""Causal multi-head self-attention with RoPE and an optional KV cache for fast decoding."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import apply_rotary_emb


class KVCache:

    def __init__(self, batch_size: int, n_heads: int, head_dim: int, max_seq_len: int):
        self.shape = (batch_size, n_heads, max_seq_len, head_dim)
        self.k: Optional[torch.Tensor] = None
        self.v: Optional[torch.Tensor] = None

    def update(self, start_pos: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            self.k = torch.zeros(self.shape, dtype=k.dtype, device=k.device)
            self.v = torch.zeros(self.shape, dtype=v.dtype, device=v.device)
        end = start_pos + k.size(2)
        if end > self.shape[2]:
            raise ValueError(f"KV cache overflow: {end} > {self.shape[2]}")
        self.k[:, :, start_pos:end] = k
        self.v[:, :, start_pos:end] = v
        return self.k[:, :, :end], self.v[:, :, :end]


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_sdpa: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.use_sdpa = use_sdpa and hasattr(F, "scaled_dot_product_attention")
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj.is_residual_proj = True
        self.resid_dropout = nn.Dropout(dropout)

    @staticmethod
    def _causal_mask(q_len: int, kv_len: int, device) -> torch.Tensor:
        offset = kv_len - q_len
        q_pos = torch.arange(q_len, device=device)[:, None] + offset
        k_pos = torch.arange(kv_len, device=device)[None, :]
        return k_pos <= q_pos

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                kv_cache: Optional[KVCache] = None, start_pos: int = 0) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(start_pos, k, v)
        S = k.size(2)
        dropout_p = self.dropout if self.training else 0.0

        if self.use_sdpa:
            if S == T:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
            elif T == 1:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
            else:
                mask = self._causal_mask(T, S, x.device)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            att = att.masked_fill(~self._causal_mask(T, S, x.device), float("-inf"))
            att = F.softmax(att.float(), dim=-1).type_as(q)
            att = F.dropout(att, p=dropout_p, training=self.training)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.o_proj(y))
