#!/usr/bin/env bash
# Serve an open-weights model with vLLM for `reins run --agent qwen` (docs/OPEN_MODELS.md).
#   MODEL_PATH=<dir or HF id> VLLM=<vllm binary> bash scripts/serve_vllm.sh <gpus e.g. 0,1> <port> [tp]
# Defaults are tuned for Qwen3.8-27B (BF16) on 2x A100-40GB: 192k context, MTP speculative decoding.
set -euo pipefail
GPUS=${1:-0,1}; PORT=${2:-8000}; TP=${3:-2}
MAXLEN=${MAXLEN:-196608}; MEMUTIL=${MEMUTIL:-0.93}; MAXSEQS=${MAXSEQS:-8}
SPEC=${SPEC:-3}   # e.g. SPEC=3 for MTP speculative decoding with 3 tokens
SPEC_ARGS=(); [ -n "$SPEC" ] && SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC}")
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3.8-27B}; VLLM=${VLLM:-vllm}; SERVED=${SERVED:-qwen3.8-27b}
export CUDA_VISIBLE_DEVICES=$GPUS
exec "$VLLM" serve "$MODEL_PATH" \
  --served-model-name "$SERVED" --port "$PORT" --host 127.0.0.1 \
  --tensor-parallel-size "$TP" --dtype bfloat16 \
  --max-model-len "$MAXLEN" --gpu-memory-utilization "$MEMUTIL" --max-num-seqs "$MAXSEQS" \
  --enable-prefix-caching --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"image":256,"video":0}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder "${SPEC_ARGS[@]}"
