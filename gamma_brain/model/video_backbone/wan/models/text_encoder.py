"""Wan umT5-XXL encoder for the offline prompt cache."""

import math

import torch
from torch import nn

from ....common import RMSNorm


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class T5Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(4096, 4096, bias=False)
        self.k = nn.Linear(4096, 4096, bias=False)
        self.v = nn.Linear(4096, 4096, bias=False)
        self.o = nn.Linear(4096, 4096, bias=False)

    def forward(self, x, mask, pos_bias):
        batch, length, _ = x.shape
        q, k, v = (proj(x).view(batch, length, 64, 64) for proj in (self.q, self.k, self.v))
        bias = x.new_zeros(batch, 64, length, length)
        bias += pos_bias
        bias.masked_fill_(~mask[:, None, None, :], torch.finfo(x.dtype).min)
        # T5 uses unscaled logits and a float32 softmax.
        logits = torch.einsum("binc,bjnc->bnij", q, k) + bias
        probs = logits.float().softmax(dim=-1).type_as(logits)
        return self.o(torch.einsum("bnij,bjnc->binc", probs, v).reshape_as(x))


class T5FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(4096, 10240, bias=False), GELU())
        self.fc1 = nn.Linear(4096, 10240, bias=False)
        self.fc2 = nn.Linear(10240, 4096, bias=False)

    def forward(self, x):
        return self.fc2(self.fc1(x) * self.gate(x))


class RelativePosition(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 64)

    def forward(self, length):
        ids = torch.arange(length, device=self.embedding.weight.device)
        offset = ids[None, :] - ids[:, None]
        distance = offset.abs()
        # Sixteen buckets per direction, exact below eight and logarithmic thereafter.
        large = 8 + (torch.log(distance.float() / 8) / math.log(128 / 8) * 8).long()
        bucket = (offset > 0).long() * 16 + torch.where(distance < 8, distance, large.clamp_max(15))
        return self.embedding(bucket).permute(2, 0, 1).unsqueeze(0).contiguous()


class T5Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm(4096, 1e-6)
        self.attn = T5Attention()
        self.norm2 = RMSNorm(4096, 1e-6)
        self.ffn = T5FeedForward()
        self.pos_embedding = RelativePosition()

    def forward(self, x, mask):
        x = x + self.attn(self.norm1(x), mask, self.pos_embedding(x.size(1)))
        return x + self.ffn(self.norm2(x))


class WanTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(256384, 4096)
        self.blocks = nn.ModuleList(T5Block() for _ in range(24))
        self.norm = RMSNorm(4096, 1e-6)

    def forward(self, ids, mask):
        x = self.token_embedding(ids)
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)
