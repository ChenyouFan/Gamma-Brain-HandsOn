"""Video tokens use a clean first frame and four predicted frames."""

import torch
from einops import rearrange
from torch import nn

from ....common import (
    CrossAttention,
    Projections,
    feed_forward,
    rotary_frequencies,
    sinusoid,
    text_embedding,
)
from ..fused_rope import rope_apply


class BottleneckPatchEmbed(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        patch = (1, 2, 2)
        self.clean_proj = nn.Conv3d(1408, dim, kernel_size=patch, stride=patch)
        self.proj1 = nn.Conv3d(1408, bottleneck, kernel_size=patch, stride=patch, bias=False)
        self.proj2 = nn.Conv3d(bottleneck, dim, kernel_size=1)

    def forward(self, x):
        clean = self.clean_proj(x[:, :, :1])
        future = self.proj2(self.proj1(x[:, :, 1:]))
        return torch.cat([clean, future], dim=2)


class VideoBlock(nn.Module):
    def __init__(self, dit):
        super().__init__()
        dim = dit.dim
        self.heads = dit.num_heads
        self.self_attn = Projections(dim, dit)
        self.cross_attn = CrossAttention(dim, dit)
        self.norm1 = nn.LayerNorm(dim, eps=dit.eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=dit.eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=dit.eps)
        self.ffn = feed_forward(dim, dit.ffn_dim)
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))

    def before_attention(self, x, times, freqs):
        shift, scale, *gates = (self.modulation + times).chunk(6, dim=2)
        normed = self.norm1(x).unflatten(1, (times.shape[1], -1))
        q, k, v = self.self_attn((normed * (1 + scale) + shift).flatten(1, 2))
        return rope_apply(q, freqs, self.heads), rope_apply(k, freqs, self.heads), v, gates

    def after_attention(self, x, out, gates, context, mask, cache):
        gate, shift, scale, mlp_gate = gates
        grid = (gate.shape[1], -1)
        update = self.self_attn.o(out).unflatten(1, grid)
        x = (x.unflatten(1, grid) + gate * update).flatten(1, 2)
        x = x + self.cross_attn(self.norm3(x), context, mask, cache)
        normed = self.norm2(x).unflatten(1, grid)
        update = self.ffn((normed * (1 + scale) + shift).flatten(1, 2))
        return (x.unflatten(1, grid) + mlp_gate * update.unflatten(1, grid)).flatten(1, 2)


class Head(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.norm = nn.LayerNorm(dit.dim, eps=dit.eps, elementwise_affine=False)
        self.head = nn.Linear(dit.dim, 1408 * 4)
        self.modulation = nn.Parameter(torch.empty(1, 2, dit.dim))

    def forward(self, x, time_embed):
        shift, scale = (self.modulation.unsqueeze(0) + time_embed.unsqueeze(2)).unbind(dim=2)
        patches = self.head(self.norm(x) * (1 + scale) + shift)
        return rearrange(patches, "b (f h w) (y z c) -> b c f (h y) (w z)", f=5, h=7, w=36, y=2, z=2)


class VideoDiT(nn.Module):
    # One 14 x 24 feature grid per camera becomes 7 x 12 patches.
    frame_tokens = 7 * 36

    def __init__(self, dit, encoder):
        super().__init__()
        dim = dit.dim
        self.heads = dit.num_heads
        self.freq_dim = dit.freq_dim
        self.patch_embedding = BottleneckPatchEmbed(dim, encoder.bottleneck_dim)
        self.view_embedding = nn.Embedding(encoder.num_camera_roles, dim)
        self.view_ids = tuple(encoder.view_ids)
        self.text_embedding = text_embedding(dit.text_dim, dim)
        self.time_embedding = nn.Sequential(nn.Linear(dit.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(VideoBlock(dit) for _ in range(dit.num_layers))
        self.head = Head(dit)
        # Reset width phase for each camera. Split the 128 head channels into 44, 42, 42.
        f = rotary_frequencies(44, 5)[:, None, None, :].expand(5, 7, 36, -1)
        h = rotary_frequencies(42, 7)[None, :, None, :].expand(5, 7, 36, -1)
        w = rotary_frequencies(42, 12).repeat(3, 1)[None, None, :, :].expand(5, 7, 36, -1)
        self.freqs = torch.cat((f, h, w), dim=-1).reshape(5 * self.frame_tokens, 1, -1)

    def prepare(self, latents, timestep):
        if latents.shape[1:] != (1408, 5, 14, 72):
            raise ValueError("Expected five V-JEPA grids with three independent views")
        times = torch.cat([torch.zeros_like(timestep), timestep])
        embeds = self.time_embedding(sinusoid(self.freq_dim, times)).reshape(1, 2, -1)
        mods = self.time_projection(embeds).unflatten(2, (6, -1))
        # Modulation is constant across every patch of a frame.
        mods = torch.cat([mods[:, :1], mods[:, 1:].expand(-1, 4, -1, -1)], dim=1)
        time_embed = torch.cat(
            [
                embeds[:, :1].expand(-1, self.frame_tokens, -1),
                embeds[:, 1:].expand(-1, 4 * self.frame_tokens, -1),
            ],
            dim=1,
        )
        x = self.patch_embedding(latents)
        views = self.view_embedding(torch.tensor(self.view_ids, device=x.device)).repeat_interleave(
            12, dim=0
        )
        x = x + views.T[None, :, None, None, :]
        return rearrange(x, "b c f h w -> b (f h w) c").contiguous(), mods, time_embed
