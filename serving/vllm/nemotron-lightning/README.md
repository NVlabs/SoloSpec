# Serve Nemotron 3.5 Lightning with SoloSpec and LiteTree

The released rank-512 Lightning adapter at training step 5,000 drafts seven positions through 40 of the NVFP4 target's 52 layers. In each of the drafter's 15 MoE layers, the eight input rows share six routed experts. Its matched learned LiteTree head scores 20 candidates per draft position and selects an eight-node tree, including the pending token. The target verifies the tree through all 52 layers with its native per-token expert selection. [Adapter and learned head](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec/tree/f9c7def3ab037179d21803b6bc9315cfd827008f) · [NVFP4 base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/cc84af2fe71647d87f4486c064f320e1e7535243)

This recipe combines the public vLLM tree implementation and the shared-routing implementation at their tested commits. It serves one request at a time on a Linux arm64 host with a GB200 GPU. Install Docker with NVIDIA GPU access, Git, Python 3 and the Hugging Face CLI (`hf`) on that host. [Tree implementation](https://github.com/vllm-project/vllm/pull/71391) · [Shared routing](https://github.com/vllm-project/vllm/pull/71888) · [Common Nemotron worker](https://github.com/vllm-project/vllm/pull/71887)

The Docker image supplies the Linux arm64 wheel `0.35.0rc1.dev376+g899943466`, built from vLLM `899943466`. The installer links the wheel’s compiled extensions and files available only in that wheel. The Python source overlays the shared Nemotron worker at `272c94a3` with the LiteTree branch at `40bf9672` and the shared expert-routing branch at `f49c23c6`. The two source branches and the binary wheel come from different commits. The GB200 runs below exercise this exact combination with Lightning, its LoRA and prefix caching disabled. The upstream LiteTree PR reports separate validation for Nemotron 3.5 Super on GB300. [Source pins and package digests](runtime.py) · [Upstream validation scope](https://github.com/vllm-project/vllm/blob/40bf9672f46dc485bb08519dd16d1e6876934500/docs/features/speculative_decoding/litetree.md#limitations)

## Download and prepare

From the SoloSpec repository root, set `SOLOSPEC_DATA` to a writable absolute directory. Allow about 30 GB for the models, prepared adapter and sources, plus space for the container and runtime caches.

```bash
DATA="${SOLOSPEC_DATA:?Set SOLOSPEC_DATA to an absolute directory for this run}"
RECIPE="$PWD/serving/vllm/nemotron-lightning"
mkdir -p "$DATA"
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --revision cc84af2fe71647d87f4486c064f320e1e7535243 --local-dir "$DATA/base"
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec \
  adapter_config.json adapter_model.safetensors solospec_config.json tree_head/model.safetensors \
  --revision f9c7def3ab037179d21803b6bc9315cfd827008f --local-dir "$DATA/hub"
python3 "$RECIPE/runtime.py" compose --cache "$DATA/source-cache" --output "$DATA/source"
IMAGE=vllm/vllm-openai@sha256:c8f186a295a1b32d7b7a7fd0ce5848961e9a3bcab4b1e47a2f840a66450920d6
docker run --rm -it --gpus device=0 --ipc=host --network host \
  -v "$DATA:/data" -v "$RECIPE:/recipe:ro" --entrypoint /bin/bash "$IMAGE"
```

Inside the container, prepare the runtime and adapter once. `runtime.py` checks the contents of each extracted `vllm/` tree, the combined source digest and the installed wheel version. `prepare.py` checks both model files and both configuration files against the pinned release. Reuse the output directories when restarting the server.

```bash
python3 /recipe/runtime.py install --source /data/source --output /data/runtime
python3 /recipe/prepare.py --adapter /data/hub --output /data/adapter
export PYTHONPATH="/data/runtime${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1
vllm serve /data/base --served-model-name lightning \
  --host 127.0.0.1 --port 8000 --max-num-seqs 1 --max-model-len 4096 \
  --no-enable-prefix-caching --kv-cache-dtype fp8 --mamba-backend flashinfer \
  --speculative-config '{"method":"solospec","num_speculative_tokens":7,"speculator_options":{"adapter_path":"/data/adapter"}}'
```

The startup log reports `40 decoder layers`, `shared MoE routing (top-k 6) in 15 MoE layers` and `Building the LiteTree head tables for 131072 tokens.` The last message confirms the learned scorer initialized. For a linear SoloSpec comparison, prepare `/data/chain` with `python3 /recipe/prepare.py --adapter /data/hub --output /data/chain --chain` and point `adapter_path` to `/data/chain`. The chain uses the same LoRA, layer skips and expert selection. For autoregressive generation, omit the `--speculative-config` argument.

## Make a request

From a second terminal on the host, wait for `/health` to return HTTP 200. The first request uses greedy decoding. The second samples at temperature 1 with top-p 0.95, top-k 20 and seed 1246.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"lightning","prompt":"The first eight positive Fibonacci numbers, separated by commas, are","max_tokens":28,"temperature":0,"top_p":1,"seed":1246,"return_token_ids":true}'
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"lightning","prompt":"The first eight positive Fibonacci numbers, separated by commas, are","max_tokens":28,"temperature":1,"top_p":0.95,"top_k":20,"seed":1246,"return_token_ids":true}'
curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total'
```

Read the counters before and after each request to measure draft rounds, proposed tokens and accepted draft tokens. [Upstream LiteTree execution and supported sampling settings](https://github.com/vllm-project/vllm/blob/40bf9672f46dc485bb08519dd16d1e6876934500/docs/features/speculative_decoding/litetree.md#limitations)

## Trace a learned tree for one request

For a diagnostic run, restart the tree server inside the container with the worker extension enabled. Keep the same prepared adapter and runtime. The extension counts calls to the learned scoring network on the GPU, including CUDA graph replay. It records the proposed parents and the active verifier rows for the same worker request. The trace synchronizes the GPU, so use the ordinary server command above for timing.

```bash
export PYTHONPATH="/data/runtime:/recipe${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1
export SOLOSPEC_TREE_TRACE=/data/lightning-tree.jsonl
vllm serve /data/base --served-model-name lightning \
  --host 127.0.0.1 --port 8000 --max-num-seqs 1 --max-model-len 4096 \
  --no-enable-prefix-caching --kv-cache-dtype fp8 --mamba-backend flashinfer \
  --worker-extension-cls trace_tree.TraceTreeWorker \
  --speculative-config '{"method":"solospec","num_speculative_tokens":7,"speculator_options":{"adapter_path":"/data/adapter"}}'
```

In a second terminal on the host, send the 48-token train-station prompt. The report uses the returned completion ID. For every recorded speculative decode, `--require-all-learned` checks that a single scoring forward produced a valid parent tree, the verifier used its active rows unchanged, and the learned acceptance callback ran. Prefill steps with placeholder drafts are counted separately. `--require-branch` also checks that at least one verified tree had two children with the same parent. Node 0 is the root and has parent `-1`.

```bash
DATA="${SOLOSPEC_DATA:?Set SOLOSPEC_DATA to the same absolute directory}"
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"lightning","prompt":"Invent an unexpected opening line for a novel set at a train station.","max_tokens":48,"temperature":1,"top_p":0.95,"top_k":20,"seed":1246,"return_token_ids":true}' \
  -o "$DATA/lightning-completion.json"
python3 serving/vllm/nemotron-lightning/trace_tree.py --trace "$DATA/lightning-tree.jsonl" \
  --response "$DATA/lightning-completion.json" --require-branch
```

## Validation on GB200

Each completion below returned 28 token IDs. We repeated every request with the same seed. The table reports counters from one request and compares the complete token sequence with generation from the same base without speculation.

| Drafter | Decoding | Draft rounds | Accepted / proposed | Token IDs equal to autoregressive output |
| --- | --- | ---: | ---: | --- |
| LiteTree | Greedy | 4 | 24 / 28 | 28 of 28 |
| LiteTree | Sampled | 4 | 24 / 28 | 28 of 28 |
| Linear | Greedy | 4 | 24 / 28 | 28 of 28 |
| Linear | Sampled | 5 | 23 / 35 | 27 of 28 |

Only the 28th sampled linear token differed, with ID 1045 from the chain and ID 1784 from the autoregressive server. The linear reader uses vLLM rejection sampling. The tree reader draws the target token for each position and matches it along the tree. These procedures can produce different individual tokens at the same seed. [Linear sampler](https://github.com/vllm-project/vllm/blob/40bf9672f46dc485bb08519dd16d1e6876934500/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py) · [Tree sampler](https://github.com/vllm-project/vllm/blob/40bf9672f46dc485bb08519dd16d1e6876934500/vllm/v1/worker/gpu/spec_decode/tree_utils/acceptor.py)

For the 48-token train-station prompt, the paired GB200 servers reported the following changes in their Prometheus scheduler counters. A second start of the tree server gave a different acceptance count.

| 48-token run | Draft rounds | Accepted / proposed |
| --- | ---: | ---: |
| Learned tree | 17 | 30 / 119 |
| Linear chain on the same allocation | 23 | 25 / 161 |
| Learned tree on a second server start | 16 | 34 / 112 |

The original trace on that second start recorded 17 scoring forwards and 17 learned verification callbacks for the completion ID. Those 17 worker calls and the 16 Prometheus rounds describe the same 48-token completion. The scheduler counts accepted draft tokens before applying the output limit and can discard an in-flight result for a finished request. Use the response token IDs for the returned length and the worker trace for executed verifications. [Pinned vLLM scheduler](https://github.com/vllm-project/vllm/blob/40bf9672f46dc485bb08519dd16d1e6876934500/vllm/v1/core/sched/scheduler.py#L2582-L2666)

In a fresh run with the trace command above, the learned head supplied all 17 verified trees for the 48-token response. Sixteen had a branch among the verified rows. The worker ran the scoring network 18 times, including one final proposal that never reached verification. On a four-token greedy request, the verifier used both learned proposals and each selected tree was a chain.

A fixed seed did not always reproduce the 48-token text on an ordinary worker. With prefix caching disabled and one request in flight, one server reproduced all 48 IDs on four runs. A second server, warmed with seed 2718, reproduced seed 1246 on an immediate repeat. After intervening requests its third token changed from 1256 to 1065. The next repeat recovered the original 48 IDs.

A separate run loaded the released 19-tensor head after an anonymous Hub download. Across five requests, the worker used the learned head in all 37 verification calls. In 25 calls at least two nodes shared a parent.

GPU counters recorded every one of the 40 draft and 52 verifier layers. All 615 observations of draft MoE routing showed the same six experts across the eight rows in that block. All 23 verifier MoE layers selected different expert sets for different token rows.
