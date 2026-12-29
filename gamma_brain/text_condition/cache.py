"""Exact instruction lookup in a frozen umT5-XXL cache."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

FINGERPRINT = "ae01c4a07aab10a2635bc0e1df259e10cd83c3ed96fce09207ecfd50d22c7962"
SPEC = dict(
    version=2,
    text_encoder_type="umt5-xxl",
    vlm_text_embedding_method=None,
    shape=[128, 4096],
    padding_side="right",
    dtype="bfloat16",
    model_fingerprint=FINGERPRINT,
    prompt_format="wan-umt5-plain-v1",
)


class TextEmbeddingCache:
    def __init__(self, directory, fingerprint):
        if not directory:
            raise ValueError("Supply --text-cache built with scripts/build_text_cache.py")
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        if fingerprint != FINGERPRINT or any(manifest[key] != value for key, value in SPEC.items()):
            raise ValueError("umT5-XXL cache format or encoder fingerprint mismatch")
        self.files = manifest["prompts"]

    @lru_cache(maxsize=32)
    def _read(self, prompt):
        tensors = load_file(str(self.directory / self.files[prompt]), device="cpu")
        x = tensors["context"]
        n = int(tensors["seq_len"].item())
        if (
            x.shape != (128, 4096)
            or x.dtype != torch.bfloat16
            or not torch.isfinite(x).all()
            or not 0 < n <= 128
            or not torch.equal(tensors["attention_mask"].bool(), torch.arange(128) < n)
        ):
            raise ValueError("Invalid umT5-XXL context or padding")
        return x, n

    def encode(self, prompts, *, device):
        rows, lengths = zip(*(self._read(p) for p in prompts))
        return torch.stack(rows).to(device), torch.tensor(lengths, dtype=torch.long, device=device)
