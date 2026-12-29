# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the upstream MIT license.

import torch
from torch import nn
from torch.nn import functional as F

from .fused_rope import phase_tables, rotate_qk_frozen


class PatchEmbed3D(nn.Module):
    def __init__(self, tubelet):
        super().__init__()
        patch = (tubelet, 16, 16)
        self.proj = nn.Conv3d(3, 1408, kernel_size=patch, stride=patch)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(1408, 3 * 1408)
        self.proj = nn.Linear(1408, 1408)

    def forward(self, x, tables):
        qkv = self.qkv(x).unflatten(-1, (3, 22, 64))
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rotate_qk_frozen(q, k, tables)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape_as(x))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1408, 6144)
        self.fc2 = nn.Linear(6144, 1408)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(1408, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(1408, eps=1e-6)
        self.mlp = MLP()

    def forward(self, x, tables):
        x = x + self.attn(self.norm1(x), tables)
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    """V-JEPA 2.1 ViT-g with a single video tubelet per camera."""

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed3D(2)
        self.video_mod_embed = nn.Parameter(torch.empty(1, 1, 1408))
        self.blocks = nn.ModuleList(Block() for _ in range(40))
        # The checkpoint includes the image projection, image token and all four norms.
        # Strict loading requires their parameters even though only the final video features are read.
        self.patch_embed_img = PatchEmbed3D(1)
        self.img_mod_embed = nn.Parameter(torch.empty(1, 1, 1408))
        self.norms_block = nn.ModuleList(nn.LayerNorm(1408, eps=1e-6) for _ in range(4))

    def forward(self, x):
        x = self.patch_embed(x)
        x += self.video_mod_embed.repeat(x.shape[0], 1, 1)
        x = x.contiguous()
        tables = phase_tables(x)
        for block in self.blocks:
            x = block(x, tables)
        return self.norms_block[-1](x)
