"""Build frozen prompt embeddings from the official Wan umT5-XXL assets."""

import argparse
import hashlib
import html
import json
import struct
from pathlib import Path

import ftfy
import regex
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from gamma_brain.model.video_backbone.wan.models.text_encoder import WanTextEncoder
from gamma_brain.text_condition.cache import FINGERPRINT, SPEC


def prompts(repo):
    bank = repo / "handson/handson/tasks/assets/language_bank.json"
    tasks = json.loads(bank.read_text())["tasks"]
    return sorted(
        {
            text
            for task in tasks.values()
            for goal in task["goals"]
            for text in (goal["canonical"], *goal["train"])
        }
    )


def encoder_weights(directory):
    """Map the public HF encoder shards into Wan's native key space without a second file."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    keys = {"norm.weight": "encoder.final_layer_norm.weight", "token_embedding.weight": "shared.weight"}
    suffixes = {
        "norm1": "0.layer_norm",
        "norm2": "1.layer_norm",
        "pos_embedding.embedding": "0.SelfAttention.relative_attention_bias",
        "ffn.gate.0": "1.DenseReluDense.wi_0",
        "ffn.fc1": "1.DenseReluDense.wi_1",
        "ffn.fc2": "1.DenseReluDense.wo",
        **{f"attn.{p}": f"0.SelfAttention.{p}" for p in "qkvo"},
    }
    for i in range(24):
        for target, source in suffixes.items():
            keys[f"blocks.{i}.{target}.weight"] = f"encoder.block.{i}.layer.{source}.weight"
    weights = {}
    for shard in sorted({index[k] for k in keys.values()}):
        with safe_open(directory / shard, framework="pt", device="cpu") as f:
            for target, source in keys.items():
                if index[source] == shard:
                    weights[target] = f.get_tensor(source).to(torch.bfloat16)
    return weights


def native_header(weights):
    offset = 0
    header = {}
    for name, t in sorted(weights.items()):
        end = offset + t.numel() * t.element_size()
        header[name] = dict(dtype="BF16", shape=list(t.shape), data_offsets=[offset, end])
        offset = end
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    return struct.pack("<Q", len(data)) + data


def fingerprint(weights, tokenizer):
    # The evaluated ID covers the native BF16 stream followed by the four named tokenizer files.
    h = hashlib.sha256(b"models_t5_umt5-xxl-enc-bf16.safetensors")
    h.update(native_header(weights))
    for _, t in sorted(weights.items()):
        h.update(memoryview(t.view(torch.uint8).numpy()))
    for name in ("special_tokens_map.json", "spiece.model", "tokenizer.json", "tokenizer_config.json"):
        h.update(f"google/umt5-xxl/{name}".encode())
        h.update((tokenizer / name).read_bytes())
    return h.hexdigest()


def load_encoder(encoder_dir, tokenizer_dir, device):
    weights = encoder_weights(encoder_dir)
    identity = fingerprint(weights, tokenizer_dir)
    if identity != FINGERPRINT:
        raise ValueError(f"Unexpected Wan encoder/tokenizer fingerprint {identity}")
    with torch.device("meta"):
        model = WanTextEncoder()
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    tokenizer.padding_side = tokenizer.truncation_side = "right"
    print(f"umT5-XXL fingerprint={identity} strict=True tensors={len(weights)}", flush=True)
    return model, tokenizer


def encode_batch(model, tokenizer, batch, device):
    cleaned = [
        regex.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(t))).strip()).strip()
        for t in batch
    ]
    tokens = tokenizer(
        cleaned,
        padding="max_length",
        truncation=True,
        max_length=128,
        add_special_tokens=True,
        return_tensors="pt",
    )
    mask = tokens.attention_mask.to(device).bool()
    context = model(tokens.input_ids.to(device), mask).masked_fill(~mask.unsqueeze(-1), 0)
    if context.shape != (len(batch), 128, 4096) or not torch.isfinite(context).all():
        raise ValueError("Invalid umT5-XXL encoding")
    return context.cpu(), mask.cpu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--umt5-dir", type=Path, required=True, help="Official google/umt5-xxl tokenizer directory"
    )
    parser.add_argument(
        "--encoder-dir",
        type=Path,
        required=True,
        help="Wan2.2-TI2V-5B-Diffusers text_encoder shards",
    )
    parser.add_argument("--handson-repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    catalog = prompts(args.handson_repo)
    if len(catalog) != 3531 or args.batch_size < 1:
        raise ValueError("Expected the v1.1 instruction bank and a positive batch size")
    model, tokenizer = load_encoder(args.encoder_dir, args.umt5_dir, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    files = {}
    for start in range(0, len(catalog), args.batch_size):
        batch = catalog[start : start + args.batch_size]
        context, mask = encode_batch(model, tokenizer, batch, args.device)
        for text, row, prefix in zip(batch, context, mask, strict=True):
            files[text] = hashlib.sha256(text.encode()).hexdigest() + ".safetensors"
            save_file(
                dict(
                    context=row.contiguous(),
                    attention_mask=prefix.contiguous(),
                    seq_len=prefix.sum().long(),
                ),
                str(args.out / files[text]),
            )
    (args.out / "manifest.json").write_text(
        json.dumps(dict(SPEC, prompts=files), indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"prompts": len(files), "model_fingerprint": FINGERPRINT}))


if __name__ == "__main__":
    main()
