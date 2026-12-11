# SoloSpec inference for Qwen3.8-27B (SGLang patch)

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

The tested setup:
- GB200 (aarch64);
- container `lmsysorg/sglang` (arm64; torch 2.13 + CUDA 13.0, Python 3.12, transformers 5.12.1, sgl-kernel 0.4.6.post1);
- target model `Qwen/Qwen3.8-27B-FP8`;
- the SoloSpec drafter adapter for Qwen3.8-27B.

## Run one request

From the repository root, in the environment above, download the FP8 target and the two-pass LoRA weights. The launcher reads local files and starts SGLang in offline mode.

```bash
cd serving/sglang_qwen38
hf download Qwen/Qwen3.8-27B-FP8 --local-dir weights/target
hf download nvidia/Qwen3.8-27B-SoloSpec --revision 3bf490d9ffa3299740a0d436d933e90bf1565fd3 \
  --include adapter_config.json adapter_model.safetensors --local-dir weights/adapter
```

Build the pinned runtime in a fresh directory. If a previous setup was interrupted, choose a new directory: the installer skips existing checkouts.

```bash
bash setup.sh "$PWD/runtime"
export SGLANG="$PWD/runtime/sglang" FLASHINFER_DIR="$PWD/runtime/flashinfer_0615"
MODEL="$PWD/weights/target" LORA="$PWD/weights/adapter" GPU=0 PORT=30000 OUT_DIR="$PWD/run" \
  bash launch_qwen38_solospec.sh
```

The first launch compiles kernels. Once the server reports ready, use a second terminal to send a text prompt.

```bash
curl --fail-with-body http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The first three prime numbers are","sampling_params":{"temperature":0,"max_new_tokens":24}}'
```

The response contains generated text in the `text` field. The launcher writes per-block acceptance statistics under `OUT_DIR`. This configuration uses tree verification without a learned LiteTree scoring head.

## Validation

Tested on one GB200 on November 20, 2026, using a coding subset
(12 prompts), temperature 1, seed 1234, one GPU per lane, Qwen3.8-27B-FP8 with the SoloSpec adapter.

| Runtime | Acceptance length | Decode tok/s | ms/block | Outputs |
|---|---|---|---|---|
| Original research tree (reference) | 9.08 | 418.8 | 21.5 | - |
| Original research tree (repeat) | 9.08 | 419.2 | 21.5 | identical to reference |
| This patch, original launcher | 9.08 | 413.4 | 21.8 | identical to reference |
| This patch + `launch_qwen38_solospec.sh` | 9.08 | 420.2 | 21.5 | identical to reference |

All 12 generated texts (3,709 tokens) are byte-identical across the four runs. Speed differences
are within run-to-run noise (single run per lane, no variance estimate).

## Credits

The SGLang and FlashInfer changes were written by Pavlo Molchanov (NVIDIA). SGLang and FlashInfer
are Apache-2.0 licensed. The patches are distributed under those projects' license terms.

Upstream copyrights and third-party license exceptions remain applicable. See
[THIRD-PARTY.txt](../../THIRD-PARTY.txt), [LICENSES/](../../LICENSES/), and the
[patch attribution inventory](../../LICENSES/patch-attribution.json).
