"""Read one archived observation offline. Never start a simulator or policy server."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from gamma_brain.dataloader import geometry
from gamma_brain.deploy.model_loader import WEIGHTS
from gamma_brain.deploy.policy import HandsOnPolicy, conditions_from_packet


def episode_inputs(episode):
    measured = json.loads((episode / "STATE_CONTRACT.json").read_text())
    state = np.asarray(measured["state"], dtype=np.float32)
    if measured["step"] != 0 or state.shape != (52,) or not np.isfinite(state).all():
        raise ValueError("Expected a measured EEF52 state at step zero")
    prompt = json.loads((episode / "PROMPT.json").read_text())["prompt"]
    packet = {"state": state, "prompt": np.asarray(prompt)}
    for role in ("main", "wrist_left", "wrist_right"):
        with Image.open(episode / f"initial_000_{role}.png") as frame:
            packet["front" if role == "main" else role] = np.asarray(frame.convert("RGB"))
    rows = []
    with (episode / "policy_000/steps.jsonl").open() as events:
        for line in events:
            row = json.loads(line)
            if row["request"] != 0:
                break
            if (row["step"], row["action_index"]) != (len(rows) + 1, len(rows)):
                raise ValueError("First request has missing or reordered actions")
            rows.append(row["action"])
    actions = np.asarray(rows, dtype=np.float32)
    if actions.shape != (16, 52) or not np.isfinite(actions).all():
        raise ValueError("Expected all 16 executed EEF52 commands of the first request")
    return packet, actions


def max_abs(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Shape mismatch or non-finite comparison")
    return float(np.max(np.abs(a - b)))


def geometry_error(packet, actions):
    anchor = geometry.encode_state(packet["state"])
    encoded = geometry.relative_actions(geometry.encode_state(actions), anchor)
    decoded = geometry.decode_actions(encoded, packet["state"])
    err = max_abs(decoded, actions)
    if err > 1e-6:
        raise ValueError(f"EEF52 round-trip error {err}")
    return err


# Run the reference in its own interpreter before allocating the public model.
REFERENCE = """
import importlib, pathlib, sys
import numpy as np
import torch
from unittest.mock import patch
root, checkpoint, cache, device, work, start, count = sys.argv[1:]
sys.path.insert(0, root)
package, = (d.name for d in pathlib.Path(root).iterdir() if (d / "deploy" / "handson_http.py").is_file())
http = importlib.import_module(f"{package}.deploy.handson_http")
attn = importlib.import_module(f"{package}.model.video_backbone.attention_backend")
if pathlib.Path(http.__file__).resolve() != pathlib.Path(root) / package / "deploy" / "handson_http.py":
    raise RuntimeError("Reference deploy module imported from outside the selected checkout")
work = pathlib.Path(work)
# Pin the evaluated backends during the reference policy's GPU-specific setup.
expected = ("torch", "sdpa")
configure = attn.configure_attention_backend
with patch.object(attn, "configure_attention_backend", lambda dit, vjepa: configure(*expected)):
    policy = http.HandsOnPolicy(checkpoint, cache, device, ode_steps=10)
effective = (policy.metadata["dit_backend"], policy.metadata["vjepa_backend"])
if effective != expected:
    raise RuntimeError(f"Expected reference backends {expected}, got {effective}")
print("reference backends:", *effective, file=sys.stderr)
with np.load(work / "packet.npz", allow_pickle=False) as packet, torch.inference_mode():
    result = []
    for seed in range(int(start), int(start) + int(count)):
        data = http.conditions_from_packet(packet, policy.contract, policy.video_stride)
        data["seed"] = seed
        result.append(np.asarray(policy.engine.generate(data)["actions"], dtype=np.float32)[:16])
    np.save(work / "reference.npy", np.stack(result))
"""


def original_actions(args, packet):
    with tempfile.TemporaryDirectory() as root:
        np.savez(Path(root) / "packet.npz", **packet)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                REFERENCE,
                str(args.reference_code.resolve()),
                str(args.reference_checkpoint.absolute()),
                str(args.text_cache.resolve()),
                args.device,
                root,
                str(args.seed),
                str(args.seed_count),
            ],
            check=True,
            timeout=600 + args.seed_count * 120,
        )
        return np.load(Path(root) / "reference.npy", allow_pickle=False)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint-dir", type=Path, required=True, help=f"Model root containing {WEIGHTS}")
    cli.add_argument("--text-cache", type=Path, required=True)
    cli.add_argument("--episode", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-contract-only", action="store_true")
    mode.add_argument("--device", help="CUDA device for a real ten-step replay")
    cli.add_argument("--reference-code", type=Path)
    cli.add_argument("--reference-checkpoint", type=Path)
    cli.add_argument(
        "--archive-only", action="store_true", help="Explicitly compare only to archived commands"
    )
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--seed-count", type=int, choices=range(1, 17), default=1)
    args = cli.parse_args()
    pair = (args.reference_code is not None, args.reference_checkpoint is not None)
    if args.cpu_contract_only:
        if any(pair) or args.archive_only:
            cli.error("Reference inference is available only in CUDA mode")
        args.device = "cpu"
    elif torch.device(args.device).type != "cuda" or pair[0] != pair[1] or args.archive_only == all(pair):
        cli.error("Use --device cuda:0 with both reference paths or explicit --archive-only")
    packet, archive = episode_inputs(args.episode)
    reference = original_actions(args, packet) if all(pair) else None
    policy = HandsOnPolicy(args.checkpoint_dir / WEIGHTS, args.text_cache, args.device)
    model = policy.model
    data = conditions_from_packet(packet, policy.contract, policy.video_stride)
    cache = model.video_backbone._text_embedding_cache
    context, length = cache.encode([data["prompt"]], device="cpu")
    report = dict(
        device=str(model.device),
        dit_backend=policy.metadata["dit_backend"],
        vjepa_backend=policy.metadata["vjepa_backend"],
        tensors=len(model.state_dict()),
        strict=True,
        contract=policy.contract,
        context_shape=list(context.shape),
        prompt_tokens=int(length.item()),
        eef52_max_abs=geometry_error(packet, archive),
    )
    if report["tensors"] != 2151:
        raise ValueError("Unexpected Gamma-Brain tensor count")
    if model.training or any(
        p.is_meta or p.requires_grad or p.dtype != torch.bfloat16 for p in model.parameters()
    ):
        raise ValueError("Model was not fully loaded and frozen")
    if args.cpu_contract_only:
        print(json.dumps({**report, "mode": "cpu-contract-only", "denoising_executed": False}))
        return
    trials = []
    for i in range(args.seed_count):
        seed = args.seed + i
        start = perf_counter()
        actions = policy.generate({**data, "seed": seed})
        row = dict(
            seed=seed,
            seconds=round(perf_counter() - start, 4),
            archived_first_max_abs=max_abs(actions[0], archive[0]),
            archived_chunk_max_abs=max_abs(actions, archive),
        )
        if reference is not None:
            row["original_max_abs"] = max_abs(actions, reference[i])
            row["bitwise_equal"] = int(
                np.count_nonzero(actions.view(np.uint32) == reference[i].view(np.uint32))
            )
            if row["original_max_abs"] != 0 or row["bitwise_equal"] != 16 * 52:
                raise RuntimeError(f"Same-seed action mismatch: {row}")
        trials.append(row)
    print(
        json.dumps(
            {
                **report,
                "denoise_steps": 10,
                "peak_gpu_mib": round(torch.cuda.max_memory_allocated(model.device) / 2**20, 1),
                "reference_compared": reference is not None,
                "trials": trials,
                "matching_seeds": [t["seed"] for t in trials if t["archived_chunk_max_abs"] == 0],
            }
        )
    )


if __name__ == "__main__":
    main()
