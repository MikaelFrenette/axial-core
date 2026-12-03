"""Attention along one tensor axis, independent of application semantics."""

import torch
from torch import nn
from torch.nn import functional as F


class AxisAttention(nn.Module):
    """Pre-norm attention and feed-forward residuals along one grid axis.

    Input: ``(batch, *grid, hidden)`` and a boolean valid mask ``(batch, *grid)``.
    ``axis`` is the zero-based index within grid (not including batch).
    Missing-but-valid cells are queries/keys. Structural/padded cells are neither.
    """

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.0):
        super().__init__()
        if min(d_model, n_heads, ff_dim) < 1 or d_model % n_heads:
            raise ValueError("positive dimensions and d_model divisible by n_heads required")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.projection = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid_mask, *, axis: int, causal: bool = False):
        if x.ndim < 3 or valid_mask.shape != x.shape[:-1]:
            raise ValueError("valid_mask must match all input dimensions except hidden")
        if valid_mask.dtype != torch.bool or valid_mask.device != x.device:
            raise ValueError("valid_mask must be boolean and on the input device")
        if not 0 <= axis < x.ndim - 2:
            raise ValueError("axis is outside the grid")
        if any(n == 0 for n in x.shape):
            raise ValueError("empty tensor dimensions are not supported")
        # Move attended axis next to hidden; fold all other axes into batch.
        moved = x.movedim(axis + 1, -2)
        shape = moved.shape
        h = moved.reshape(-1, shape[-2], shape[-1])
        valid = valid_mask.movedim(axis + 1, -1).reshape(-1, shape[-2])
        h = torch.where(valid[..., None], h, 0.0)
        n, length, width = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(n, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        allowed = valid[:, None, :].expand(n, length, length)
        if causal:
            allowed = allowed & torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
        # All-invalid queries must not produce an all-masked softmax. Temporarily
        # allow their diagonal, then zero invalid outputs after both residuals.
        empty = ~allowed.any(-1, keepdim=True)
        allowed = allowed | (empty & torch.eye(length, device=x.device, dtype=torch.bool))
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allowed[:, None],
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(n, length, width)
        h = h + self.dropout(self.projection(attended))
        h = h + self.dropout(self.ff(self.norm2(h)))
        h = torch.where(valid[..., None], h, 0.0)
        return h.reshape(shape).movedim(-2, axis + 1)
