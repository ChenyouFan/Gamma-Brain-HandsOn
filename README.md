# Gamma-Brain (HandsOn v1.1 Inference)

Minimal inference and evaluation server for **Gamma-Brain** (**Gamma Robotics & TeleAI**) on the [HandsOn v1.1](https://github.com/TsinghuaC3I/HandsOn/tree/v1.1) `multi_task` benchmark (`handson-eval-v1`).

## 1. Installation & Weights

Use Linux x86-64 with Python 3.10 (keep the HandsOn v1.1 simulator in its own environment). Download the weights from [Chenu/Gamma-Brain-HandsOn](https://huggingface.co/Chenu/Gamma-Brain-HandsOn).

```bash
pip install -e ".[cache]"

export MODEL=/path/to/Gamma-Brain-HandsOn
export HANDSON=/path/to/HandsOn
export CACHE=/path/to/handson_text_cache
export TOKENIZER=/path/to/google/umt5-xxl
export ENCODER=/path/to/text_encoder

(cd "$MODEL" && sha256sum -c SHA256SUMS)
```

Keep `model.safetensors`, `config.yaml`, `manifest.json`, and `norm_stats.json` in `$MODEL`.

## 2. Build Prompt Cache

Download the original `google/umt5-xxl` tokenizer files from [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/google/umt5-xxl) and the `text_encoder` shards from [Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/main/text_encoder), then build the offline prompt cache (validated against fingerprint `ae01c4a07aab10a2635bc0e1df259e10cd83c3ed96fce09207ecfd50d22c7962`):

```bash
python scripts/build_text_cache.py   --umt5-dir "$TOKENIZER"   --encoder-dir "$ENCODER"   --handson-repo "$HANDSON"   --out "$CACHE"   --device cuda:0
```

## 3. Serve & Evaluate

### Single-replica server

```bash
export PIN="$PWD/expected.json"

python -m gamma_brain.deploy.handson_http   --checkpoint "$MODEL/model.safetensors"   --text-cache "$CACHE"   --ode-steps 10 --device cuda:0 --port 8765   --write-metadata "$PIN"
```

### Multi-replica server with local router

```bash
(
  set -eu
  children=()
  trap 'kill "${children[@]}" 2>/dev/null || true' EXIT
  for r in 0 1 2 3; do
    python -m gamma_brain.deploy.handson_http       --checkpoint "$MODEL/model.safetensors"       --text-cache "$CACHE"       --replica --port "$((8770+r))" --device "cuda:$((4+r))"       --ode-steps 10 &
    children+=("$!")
  done
  python -m gamma_brain.deploy.handson_router     --metadata-out "$PIN" --port 8765     --backends 127.0.0.1:8770,127.0.0.1:8771,127.0.0.1:8772,127.0.0.1:8773
)
```

### HandsOn v1.1 evaluation

Run from a clean HandsOn `v1.1` checkout using the same absolute `$PIN` path:

```bash
python -m handson.evaluation.suite run --track multi_task --output runs/gamma_brain   --gpus 0,1,2,3 --per-gpu 1 --max-attempts 6 --timeout 10800   -- --policy-url http://127.0.0.1:8765 --policy-metadata "$PIN"   --action-horizon 16 --render-stride 16 --history-frames 1 --history-stride 16

python -m handson.evaluation.suite summarize runs/gamma_brain --out "$SUB"
python -m handson.evaluation.suite check "$SUB" --git-repo . --git-ref origin/main
```

## 4. Verification

```bash
export GAMMA_MODEL="$MODEL" GAMMA_CACHE="$CACHE" GAMMA_EPISODE=/path/to/episode

CUDA_VISIBLE_DEVICES="" python scripts/verify_checkpoint_replay.py   --checkpoint-dir "$MODEL" --text-cache "$CACHE" --episode "$GAMMA_EPISODE" --cpu-contract-only
```

## License

This repository is licensed under Apache-2.0 (`LICENSE`). The vision encoder components under `gamma_brain/model/video_backbone/encoder/vjepa21_src/` retain their upstream MIT license.
