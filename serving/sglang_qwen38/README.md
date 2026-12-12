# Qwen3.8-27B SGLang guide

[Serve the rank-128 adapter with LiteTree](https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/serving/sglang_qwen38/README.md#serve-with-litetree) · [LiteTree serving source](https://github.com/NVlabs/SoloSpec/tree/baee614a813117fc24701cdeca544913b941e9fc/serving/sglang_qwen38)

## Original rank-512 setup

This directory makes SGLang run SoloSpec self-speculative decoding (tree verify, LinearSpec) for
Qwen3.8-27B. It contains diffs (including upstream source excerpts) and scripts, rather than full
SGLang or FlashInfer checkouts. Model weights and data are downloaded separately.

| File | What it is |
|---|---|
| `patches/sglang-solospec.patch` | Diff against upstream SGLang commit [`fec61318`](https://github.com/sgl-project/sglang/commit/fec613184480bd6fc5bfc9967bfb24a6125f684c) (2026-07-17). |
| `patches/flashinfer-0.6.15-solospec.patch` | Diff to 3 Python files of `flashinfer_python==0.6.15`. |
| `setup.sh` | Fetches the base SGLang commit and the FlashInfer wheel, then applies both patches. |
| `launch_qwen38_solospec.sh` | Starts the validated FP8, rank-512, two-pass tree-verification configuration. |
| `runtime_overrides/sitecustomize.py` | Import shims for the container (hides the prebuilt FlashInfer JIT/cubin packages; stubs `sgl_kernel` names missing in 0.4.6.post1). |

## Environment

[Download the original rank-512 serving source (ZIP)](../../downloads/SoloSpec-SGLang.zip) and extract the archive.

The serving tests used one NVIDIA GB200 on Linux arm64. The original SGLang image contains Python 3.12.3, PyTorch 2.13.0+cu130, CUDA 13.0, Triton 3.7.1, Transformers 5.12.1 and SGLang Kernel 0.4.6.post1.

On a GB200 host with Docker and the NVIDIA Container Toolkit, open a shell from the repository root. The digest below identifies the tested arm64 image. Its original nightly tag has expired. [Upstream Dockerfile](https://github.com/sgl-project/sglang/blob/d59c1ddf70ee17fcc41c053ed38bd60bc6cc28cc/docker/Dockerfile) · [Original image build](https://github.com/sgl-project/sglang/actions/runs/31445490400)

```bash
IMAGE=lmsysorg/sglang@sha256:ee63304703432429d55cf2e4579b70c5a334ed4cc49194fb5290c077fcbbd4a0
docker pull --platform linux/arm64 "$IMAGE"
docker run --rm -it --name solospec-qwen38 --platform linux/arm64 --gpus device=0 \
  --shm-size=16g --mount "type=bind,source=$PWD,target=/work" --workdir /work "$IMAGE" bash
```

## Run one request

From the repository root, in the environment above, download the FP8 target and the two-pass LoRA weights. The launcher reads local files and starts SGLang in offline mode.

```bash
cd serving/sglang_qwen38
hf download Qwen/Qwen3.8-27B-FP8 --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a --local-dir weights/target
hf download nvidia/Qwen3.8-27B-SoloSpec adapter_config.json adapter_model.safetensors \
  --revision 3bf490d9ffa3299740a0d436d933e90bf1565fd3 --local-dir weights/adapter
```

The setup script fetches the pinned SGLang source and FlashInfer Python wheel and applies both patches. Use a fresh runtime directory because the installer skips existing checkouts.

```bash
bash setup.sh "$PWD/runtime"
export SGLANG="$PWD/runtime/sglang" FLASHINFER_DIR="$PWD/runtime/flashinfer_0615"
MODEL="$PWD/weights/target" LORA="$PWD/weights/adapter" GPU=0 PORT=30000 OUT_DIR="$PWD/run" \
  bash launch_qwen38_solospec.sh
```

The first launch compiles kernels. Once the server reports ready, open a second terminal. If using Docker, run `docker exec -it solospec-qwen38 bash` to send the following request from inside the same container.

```bash
curl --fail-with-body http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Complete the sequence: one, two, three,","sampling_params":{"temperature":0,"max_new_tokens":16}}'
```

The response contains generated text in the `text` field. The launcher writes per-block acceptance statistics under `OUT_DIR`. This configuration uses tree verification without a learned LiteTree scoring head.

## Validation

**Startup and generation, December 11, 2026.** We pulled the image by its public digest on a GB200, compiled from empty caches and sent two greedy generation requests. The server-info endpoint and both requests returned HTTP 200. Each request produced the same 16 tokens as a separate run using the archived image. The sequence prompt above continued with `four, five, six, seven, eight, nine, ten, eleven,`. The server logged the SoloSpec device pipeline and wrote six per-block records.

**Decoding comparison, November 20, 2026.** Each configuration ran the same 12 coding prompts on one GB200 with the FP8 target, rank-512 adapter, temperature 1 and seed 1234.

| Runtime | Acceptance length | Decode tok/s | ms/block | Outputs |
|---|---|---|---|---|
| Original research tree (reference) | 9.08 | 418.8 | 21.5 | - |
| Original research tree (repeat) | 9.08 | 419.2 | 21.5 | identical to reference |
| This patch, original launcher | 9.08 | 413.4 | 21.8 | identical to reference |
| This patch + `launch_qwen38_solospec.sh` | 9.08 | 420.2 | 21.5 | identical to reference |

All four runs produced byte-identical text for each of the 12 prompts (3,709 tokens per run). Each throughput figure is from a single run.

## Credits

The SGLang and FlashInfer changes were written by Pavlo Molchanov (NVIDIA). SGLang and FlashInfer
are Apache-2.0 licensed. The patches are distributed under those projects' license terms.

Upstream copyrights and third-party license exceptions remain applicable. The [source ZIP](../../downloads/SoloSpec-SGLang.zip) includes THIRD-PARTY.txt, the license texts, and the patch attribution inventory.
