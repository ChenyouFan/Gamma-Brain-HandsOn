"""The 32 action tokens share the video stream's attention width and head count."""

from collections import OrderedDict

import torch
from einops import rearrange
from torch import nn

from ..common import CrossAttention, Projections, feed_forward, rotary_frequencies, sinusoid, text_embedding


class ActionBlock(nn.Module):
    def __init__(self, cfg, dit):
        super().__init__()
        dim = cfg.dim
        self.heads = dit.num_heads
        self.self_attn = Projections(dim, dit)
        self.cross_attn = CrossAttention(dim, dit)
        self.self_attn_norm = nn.LayerNorm(dim, eps=dit.eps, elementwise_affine=False)
        self.context_attn_norm = nn.LayerNorm(dim, eps=dit.eps)
        self.ffn_norm = nn.LayerNorm(dim, eps=dit.eps, elementwise_affine=False)
        self.ffn = feed_forward(dim, cfg.ffn_dim)
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))

    def rotate(self, x, freqs):
        heads = rearrange(x, "b s (n d) -> b n s d", n=self.heads)
        pairs = torch.view_as_complex(heads.double().unflatten(-1, (-1, 2)))
        rotated = torch.view_as_real(pairs * freqs).flatten(-2).to(x.dtype)
        return rearrange(rotated, "b n s d -> b s (n d)")

    def before_attention(self, x, times, freqs):
        shift, scale, *gates = (self.modulation + times).chunk(6, dim=1)
        q, k, v = self.self_attn(self.self_attn_norm(x) * (1 + scale) + shift)
        return self.rotate(q, freqs), self.rotate(k, freqs), v, gates

    def after_attention(self, x, out, gates, context, mask, cache):
        gate, shift, scale, mlp_gate = gates
        x = x + gate * self.self_attn.o(out)
        x = x + self.cross_attn(self.context_attn_norm(x), context, mask, cache)
        return x + mlp_gate * self.ffn(self.ffn_norm(x) * (1 + scale) + shift)


class ActionDiT(nn.Module):
    def __init__(self, cfg, dit, action_dim):
        super().__init__()
        dim = cfg.dim
        self.freq_dim = dit.freq_dim
        self.freqs = rotary_frequencies(dit.dim // dit.num_heads, 32)
        self.action_encoder = nn.Linear(action_dim, dim)
        self.text_embedding = text_embedding(dit.text_dim, dim)
        # The checkpoint names the inner timestep projections "mlp" and "proj".
        mlp = nn.Sequential(nn.Linear(dit.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        proj = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.time_embedding = nn.Sequential(OrderedDict(mlp=mlp))
        self.time_projection = nn.Sequential(OrderedDict(proj=proj))
        self.blocks = nn.ModuleList(ActionBlock(cfg, dit) for _ in range(dit.num_layers))
        self.action_decoder = nn.Linear(dim, action_dim)

    def prepare(self, actions, timestep):
        t = self.time_embedding(sinusoid(self.freq_dim, timestep))
        return self.action_encoder(actions), self.time_projection(t).unflatten(-1, (6, -1))
