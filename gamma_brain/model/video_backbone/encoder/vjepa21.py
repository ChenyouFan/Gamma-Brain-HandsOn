"""Encode the current three-view RGB observation into one latent frame."""

import json

import torch
from torch import nn
from torchvision.transforms.functional import to_tensor

from .vjepa21_src.vision_transformer import VisionTransformer


class VJEPA21VideoEncoder(nn.Module):
    def __init__(self, directory):
        super().__init__()
        m = json.loads((directory / "manifest.json").read_text())
        expected = dict(
            arch_name="vit_giant_xformers_rope",
            embed_dim=1408,
            variant="vitg-rope-384",
            patch=16,
            img_size=384,
            training_num_frames=64,
            tubelet=2,
            use_rope=True,
            img_temporal_dim_size=1,
            interpolate_rope=True,
        )
        if any(m[k] != v for k, v in expected.items()):
            raise ValueError("Expected the released V-JEPA 2.1 ViT-g manifest")
        self._m = VisionTransformer()
        self.feature_norm = nn.LayerNorm(1408)
        self.register_buffer(
            "_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1), persistent=False
        )

    def forward(self, canvas):
        video = to_tensor(canvas)[None, :, None].to(self._mean)
        return self.batch_encode((video - self._mean) / self._std)

    def batch_encode(self, video):
        if video.shape != (1, 3, 1, 224, 1152):
            raise ValueError("Expected one 1152 x 224 RGB canvas")
        # Repeat the current frame to fill a two-frame tubelet. Views remain independent.
        frames = video.repeat(1, 1, 2, 1, 1)
        views = frames.reshape(1, 3, 2, 224, 3, 384).permute(0, 4, 1, 2, 3, 5)
        tokens = self._m(views.reshape(3, 3, 2, 224, 384))
        grid = tokens.reshape(1, 3, 1, 14, 24, 1408).permute(0, 5, 2, 3, 1, 4).flatten(-2).contiguous()
        z = self.feature_norm(grid.permute(0, 2, 3, 4, 1).reshape(-1, 1408))
        return z.view(1, 1, 14, 72, 1408).permute(0, 4, 1, 2, 3).contiguous()
