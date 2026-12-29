"""Synchronous denoising with an isolated clean visual prefix."""

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from gamma_brain.deploy.denoise_schedule import velocity

from ..action_backbone.separate_action_dit import ActionDiT
from ..video_backbone.encoder.vjepa21 import VJEPA21VideoEncoder
from ..video_backbone.wan.models.dit import VideoDiT


def joint_attention(q, k, v, heads, clean_tokens):
    q, k, v = (rearrange(t, "b s (n d) -> b n s d", n=heads) for t in (q, k, v))
    clean = F.scaled_dot_product_attention(
        q[:, :, :clean_tokens], k[:, :, :clean_tokens], v[:, :, :clean_tokens]
    )
    future = F.scaled_dot_product_attention(q[:, :, clean_tokens:], k, v)
    return rearrange(torch.cat((clean, future), dim=2), "b n s d -> b s (n d)")


class VideoBackbone(nn.Module):
    def __init__(self, cfg, directory, cache):
        super().__init__()
        self.video_encoder = VJEPA21VideoEncoder(directory)
        self.dit = VideoDiT(cfg.dit_config, cfg.encoder)
        self._text_embedding_cache = cache


class GammaBrain(nn.Module):
    def __init__(self, model, directory, cache):
        super().__init__()
        dit = model.video_backbone.dit_config
        self.video_backbone = VideoBackbone(model.video_backbone, directory, cache)
        self.proprio_encoder = nn.Linear(model.architecture.state_dim, dit.text_dim)
        self.action_backbone = ActionDiT(model.action_backbone, dit, model.architecture.action_dim)

    @property
    def device(self):
        return self.proprio_encoder.weight.device

    @property
    def dtype(self):
        return self.proprio_encoder.weight.dtype

    def forward(self, latent, actions, vt, at, context, mask, pad, kv, last):
        video, action = self.video_backbone.dit, self.action_backbone
        x, vtime, head_time = video.prepare(latent, vt)
        y, atime = action.prepare(actions.masked_fill(pad, 0), at)
        vctx, actx = video.text_embedding(context), action.text_embedding(context)
        vf, af = video.freqs.to(x.device), action.freqs.to(y.device)
        for vb, ab in zip(video.blocks, action.blocks, strict=True):
            qv, vk, vv, vgates = vb.before_attention(x, vtime, vf)
            qa, ak, va, agates = ab.before_attention(y, atime, af)
            q, k, v = (torch.cat(pair, dim=1) for pair in ((qv, qa), (vk, ak), (vv, va)))
            merged = joint_attention(q, k, v, video.heads, video.frame_tokens)
            vx, ay = merged.split([x.shape[1], y.shape[1]], dim=1)
            x = vb.after_attention(x, vx.contiguous(), vgates, vctx, mask, kv)
            y = ab.after_attention(y, ay.contiguous(), agates, actx, mask, kv)
        predicted_video = None if last else video.head(x, head_time)
        return predicted_video, action.action_decoder(y).masked_fill(pad, 0)

    @torch.inference_mode()
    def generate(self, conditions, schedule):
        obs = conditions["observation"]
        vb = self.video_backbone
        device, dtype = self.device, self.dtype
        seed = conditions["seed"]
        context, lengths = vb._text_embedding_cache.encode([conditions["prompt"]], device=device)
        mask = torch.arange(128, device=device)[None, :] < lengths[:, None]
        state = torch.from_numpy(self.normalizer.normalize(obs["state"])).to(device=device, dtype=dtype)
        proprio = self.proprio_encoder(state.unsqueeze(0)).unsqueeze(1)
        context = torch.cat([context, proprio], dim=1)
        mask = torch.cat([mask, torch.ones((1, 1), device=device, dtype=torch.bool)], dim=1)
        # The video and action streams have separate generators with the same seed.
        shape = (
            1,
            1408,
            (conditions["video_num_frames"] - 1) // 2 + 1,
            conditions["height"] // 16,
            conditions["width"] // 16,
        )
        latent = torch.randn(
            shape, generator=torch.Generator("cpu").manual_seed(seed), device="cpu", dtype=torch.float32
        ).to(dtype=dtype, device=device)
        clean = vb.video_encoder(conditions["clean_condition_images"][0])
        latent[:, :, :1] = clean
        actions = torch.randn(
            1,
            conditions["num_frames"] - 1,
            120,
            device=device,
            dtype=dtype,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        pad = (~torch.as_tensor(obs["active_action_mask"], device=device, dtype=torch.bool)).expand_as(
            actions
        )
        actions.masked_fill_(pad, 0)
        kv = {}
        for i, ((tv, ta), (nv, na)) in enumerate(zip(schedule, schedule[1:])):
            last = i == len(schedule) - 2
            vt = torch.tensor([tv], device=device, dtype=dtype)
            at = torch.tensor([ta], device=device, dtype=dtype)
            pv, pa = self.forward(latent, actions, vt, at, context, mask, pad, kv, last)
            if not last:
                latent = latent + velocity(pv, latent, tv / 1000.0) * (nv / 1000.0 - tv / 1000.0)
                latent[:, :, :1] = clean
            actions = actions + velocity(pa, actions, ta / 1000.0) * (na / 1000.0 - ta / 1000.0)
            actions.masked_fill_(pad, 0)
        return self.normalizer.unnormalize(actions.squeeze(0).float().cpu().numpy())
