"""Load a single self-contained Gamma-Brain checkpoint and explicit prompt cache."""

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from omegaconf import OmegaConf
from safetensors.torch import load_file

from gamma_brain.dataloader.normalize import HandsOnNormalizer, UnifiedNormalizer
from gamma_brain.text_condition.cache import TextEmbeddingCache

from .handson_adapter import checkpoint_contract

WEIGHTS = "model.safetensors"


def _build_inner_normalizer(cfg, ckpt_dir):
    stats = json.loads((Path(ckpt_dir) / "norm_stats.json").read_text())
    if (
        set(stats) != {"quantile_clip", "eef_state", "eef", "xyz_scale_m"}
        or any(set(stats[k]) != {"q01", "q99"} for k in ("eef_state", "eef"))
        or stats["quantile_clip"] != cfg.dataloader.quantile_clip
    ):
        raise ValueError("Invalid single-file normalization statistics")
    return HandsOnNormalizer(stats)


def load_from_checkpoint_dir(ckpt_dir, device="cpu", *, text_embedding_dir):
    from gamma_brain.model.architectures.base import GammaBrain

    directory = Path(ckpt_dir)
    cfg = OmegaConf.load(directory / "config.yaml")
    contract = checkpoint_contract(cfg)
    norm = UnifiedNormalizer(_build_inner_normalizer(cfg, directory))
    cache = TextEmbeddingCache(text_embedding_dir, cfg.model.video_backbone.text_embedding_fingerprint)
    with init_empty_weights(include_buffers=False):
        architecture = GammaBrain(cfg.model, directory, cache)
    state = load_file(str(directory / WEIGHTS), device="cpu")
    if len(state) != 2151 or any(t.dtype != torch.bfloat16 for t in state.values()):
        raise ValueError("Expected 2,151 BF16 tensors")
    architecture.load_state_dict(state, strict=True, assign=True)
    architecture.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    architecture.normalizer = norm
    architecture.repr_contract = contract
    return cfg, architecture
