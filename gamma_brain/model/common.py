"""Shared attention and timestep operations for both denoising streams."""

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


def sinusoid(dim, position):
    scale = torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)
    phase = torch.outer(position.double(), torch.pow(10000, -scale))
    return torch.cat([torch.cos(phase), torch.sin(phase)], dim=1).to(position.dtype)


def rotary_frequencies(dim, length):
    # Plain complex128 tensors must stay complex when the model is cast to BF16.
    rates = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).double() / dim))
    angles = torch.outer(torch.arange(length).double(), rates)
    return torch.polar(torch.ones_like(angles), angles)


def feed_forward(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, width))


def text_embedding(text_dim, width):
    return nn.Sequential(nn.Linear(text_dim, width), nn.GELU(approximate="tanh"), nn.Linear(width, width))


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class Projections(nn.Module):
    def __init__(self, width, dit):
        super().__init__()
        self.q = nn.Linear(width, dit.dim)
        self.k = nn.Linear(width, dit.dim)
        self.v = nn.Linear(width, dit.dim)
        self.o = nn.Linear(dit.dim, width)
        self.norm_q = RMSNorm(dit.dim, dit.eps)
        self.norm_k = RMSNorm(dit.dim, dit.eps)

    def forward(self, x):
        return self.norm_q(self.q(x)), self.norm_k(self.k(x)), self.v(x)


class CrossAttention(Projections):
    def __init__(self, width, dit):
        super().__init__(width, dit)
        self.heads = dit.num_heads

    def forward(self, x, context, mask, cache):
        # Each request caches projections of its 128 text tokens and one proprio token.
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Text K/V caching is inference-only")
        q = self.norm_q(self.q(x))
        if self not in cache:
            cache[self] = self.norm_k(self.k(context)), self.v(context)
        k, v = cache[self]
        q, k, v = (rearrange(t, "b s (n d) -> b n s d", n=self.heads) for t in (q, k, v))
        mask = mask.unsqueeze(1).expand(-1, x.shape[1], -1).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(rearrange(out, "b n s d -> b s (n d)"))
