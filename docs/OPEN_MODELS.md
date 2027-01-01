# Open-weights models

Reins can drive with an open-weights model served on your own GPUs. The model runs behind an
OpenAI-compatible endpoint (vLLM), and [Qwen Code](https://github.com/QwenLM/qwen-code), the Qwen team's
agent CLI, is its harness: `--agent qwen`. As for every family, the CLI starts with all of its own
tools excluded and only the `carla` MCP server, and the prompt and documents are unchanged.

The model must accept images (the agent opens camera frames with `read`) and call tools reliably over
long contexts. The reference model is **Qwen3.8-27B** (Apache-2.0, vision, 262k context).

## Set up

```bash
# the CLI
npm install -g @qwen-code/qwen-code

# vLLM in its own environment, and the weights (52 GB in BF16)
uv venv --python 3.12 ~/vllm-env && uv pip install --python ~/vllm-env/bin/python "vllm>=0.36"
~/vllm-env/bin/hf download Qwen/Qwen3.8-27B --local-dir ~/models/Qwen3.8-27B

# one replica on two GPUs (port 8000), then the usual checks
MODEL_PATH=~/models/Qwen3.8-27B VLLM=~/vllm-env/bin/vllm bash scripts/serve_vllm.sh 0,1 8000
.venv/bin/reins check-agent qwen --model qwen3.8-27b
.venv/bin/reins run 25378 --agent qwen --model qwen3.8-27b --config cam
```

The adapter reads the endpoint from `REINS_OPENAI_BASE_URL` (default `http://127.0.0.1:8000/v1`) and the
context window from `REINS_CONTEXT_WINDOW` (default 196608). Keep the latter equal to the server's
`--max-model-len`: Qwen Code compresses its history against it.

## Serving notes (A100-40GB)

- **Two GPUs per replica (TP2), BF16.** A full 262k context does not fit next to the weights on 2x40 GB;
  `scripts/serve_vllm.sh` serves 192k with `--max-num-seqs 8`. One drive per replica.
- **MTP speculative decoding** (`SPEC=3`, the default) doubles decoding speed (about 80 vs 40 tokens/s
  per replica) at the same output distribution. Drives are decoding-bound, so this halves their time.
- **Without NVLink** prefer several small replicas to one large one.

## Several drives at once

`scripts/run_local_lanes.sh` drives a route list with one lane per replica. Each lane has its own
endpoint, CARLA GPU, CARLA port and probe port, and the lanes share a queue:

```bash
LANES="8000:6 8001:6 8002:7" bash scripts/run_local_lanes.sh benchmark/routes/dev10.txt runs/dev10 cam
```

`LANES` lists `vllm_port:carla_gpu`. Run it again to drive the routes an infrastructure failure left
without a result; a route with a `result.json` is never driven again.

## What the adapter sets, and why

Qwen Code's defaults assume a hosted model and a coding session. For a local model in Reins:

| Setting | Why |
|---|---|
| `model.generationConfig.modalities.image = true` | Qwen Code looks up a model's modalities by name; a locally served name is unknown and every image would become a text placeholder |
| `model.generationConfig.contextWindowSize` | the served context, for history compression |
| `tools.truncateToolOutputThreshold = -1`, `toolOutputBatchBudget = -1` | otherwise outputs over 25k characters (the operator guide) are saved to a file the agent may not read |
| every built-in tool in `--exclude-tools`, only `mcp__carla__*` in `--allowed-tools` | isolation, checked by the preflight |
| `memory.*` off | no background side-queries to the model |

`REINS_QWEN_LOG_DIR=<dir>` records every request Qwen Code sends, to check what the model receives.
