# SoloSpec inference for Qwen3.8-27B (SGLang patch)

This directory makes SGLang run SoloSpec self-speculative decoding (tree verify, LinearSpec) for
Qwen3.8-27B. It contains diffs (including upstream source excerpts) and scripts, rather than full
SGLang or FlashInfer checkouts. Model weights and data are downloaded separately.

| File | What it is |
|---|---|
| `patches/sglang-solospec.patch` | Diff against upstream SGLang commit [`fec61318`](https://github.com/sgl-project/sglang/commit/fec613184480bd6fc5bfc9967bfb24a6125f684c) (2026-07-17). |
| `patches/flashinfer-0.6.15-solospec.patch` | Diff to 3 Python files of `flashinfer_python==0.6.15`. |
| `patches/sglang-litetree.patch` | Adds learned branch scoring to the SoloSpec verification tree. |
| `litetree_provider.py` | Loads the matched head and frozen target embedding for SGLang’s CUDA graph. |
| `setup.sh --litetree` | Builds SGLang with the SoloSpec and LiteTree patches and prepares FlashInfer. |
| `launch_litetree.py` | Starts the NVFP4 target with the matched rank-128 adapter and learned head. |
| `check_litetree.py` | Sends a generation request and counts its learned-head verification rounds. |
| `check_litetree_stops.py` | Checks stop tokens and generation limits inside verified LiteTree blocks in greedy and sampled decoding. |
| `launch_qwen38_solospec.sh` | Starts the validated FP8, rank-512, two-pass tree-verification configuration. |
| `runtime_overrides/sitecustomize.py` | Import shims for the container (hides the prebuilt FlashInfer JIT/cubin packages; stubs `sgl_kernel` names missing in 0.4.6.post1). |

## Environment

The serving tests used one NVIDIA GB200 on Linux arm64. The original SGLang image contains Python 3.12.3, PyTorch 2.13.0+cu130, CUDA 13.0, Triton 3.7.1, Transformers 5.12.1 and SGLang Kernel 0.4.6.post1.

On a GB200 host with Docker and the NVIDIA Container Toolkit, open a shell from the repository root. The digest below identifies the tested arm64 image. Its original nightly tag has expired. [Upstream Dockerfile](https://github.com/sgl-project/sglang/blob/d59c1ddf70ee17fcc41c053ed38bd60bc6cc28cc/docker/Dockerfile) · [Original image build](https://github.com/sgl-project/sglang/actions/runs/31445490400)

```bash
IMAGE=lmsysorg/sglang@sha256:ee63304703432429d55cf2e4579b70c5a334ed4cc49194fb5290c077fcbbd4a0
docker pull --platform linux/arm64 "$IMAGE"
docker run --rm -it --name solospec-qwen38 --platform linux/arm64 --gpus device=0 \
  --shm-size=16g --mount "type=bind,source=$PWD,target=/work" --workdir /work "$IMAGE" bash
```

## Serve with LiteTree

Use the same rank-128 adapter and head as the [PyTorch Fibonacci demo](../../docs/PYTORCH.md#reproduce-the-fibonacci-demo). SGLang serves the NVFP4 target on one GB200. At startup, the launcher verifies the paired weight files and target shards. The scorer reads and checks the frozen embedding from the target’s safetensors.

The launcher uses 32-token blocks, 20 candidates per draft position, branch top-k 8 and a hedge weight of 0.5.

From the repository root inside the container, run

```bash
cd serving/sglang_qwen38
bash setup.sh --litetree "$PWD/runtime"
python3 launch_litetree.py --pair nvidia/Qwen3.8-27B-SoloSpec --revision 2e1c77c5e46b2553cb15bafde6ea8a33852eb879 --runtime "$PWD/runtime" --output "$PWD/run"
```

To upgrade an existing LiteTree runtime, rerun the same `setup.sh --litetree` command before restarting the server. The launcher checks the scheduler's SHA-256 before loading weights and prints the setup command if the runtime needs an upgrade. The corrected scheduler honors a stop token inside a verified block when a later token reaches the request limit.

For a staged snapshot, pass its directory to `--pair`. A Hub ID can also take `--revision`. The launcher downloads `nvidia/Qwen3.8-27B-NVFP4` at revision `482ca0f3832238542f8f5295dde86b5f22711d80`. Use `--model-dir` for a local copy of that revision. The first launch compiles the kernels.

Once the server is ready, run `docker exec -it solospec-qwen38 bash` from a second host terminal. In that shell, send a greedy request and a seeded sampling request.

```bash
cd /work/serving/sglang_qwen38
python3 check_litetree.py --stats "$PWD/run/stats.jsonl"
python3 check_litetree.py --stats "$PWD/run/stats.jsonl" --temperature 1 --seed 1234
```

Run these checks against an idle server. Each one prints the generated text and compares the token counts in the streamed output blocks with the learned-head trace for that request. Coalesced stream events or missing route records make the check fail.

To check stop handling, run `python3 check_litetree_stops.py --stats "$PWD/run/stats.jsonl"` in the same shell. The default prompt requires three first-occurrence tokens in three different verified blocks for each temperature. Each token is tested with the cap just before, at and just after it, for 18 cases total. A stop before the cap must return `stop` with the requested token ID and a trace showing that the verifier accepted another token after it in the same block. A stop at or after the cap returns `length`. With a custom `--prompt`, the checker tests one to three eligible blocks per temperature and reports the number of cases.

The 32-token sequence prompt repeated token for token on one server. Earlier fresh GB200 launches produced different sampled text for that prompt, while the greedy output matched. In a separate 256-token coding test, two fresh GB200 servers reproduced every output ID for seed 1234, including after an unrelated request. Changing the seed to 4321 changed the output. All 366 sampled rounds in that test used the learned head and the device sampler.

### GB200 coding benchmark

We served 71 coding prompts from SPEED-Bench Qual with the same NVFP4 target using ordinary SGLang autoregressive decoding (AR) and the SoloSpec patch with the rank-128 adapter and matched LiteTree head. Ten entries in the public dataset are templates that require their upstream problem statement or starter code. The benchmark used the filled prompts. [SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench)

Each run used one GB200, batch size one, thinking off, temperature 1, top-k 20, top-p 0.95 and a 1,024-token limit. Request seeds ran from 1234 to 1304 in prompt order. The two sampling implementations produced different texts on all 71 prompts.

| Runtime | Completion tokens | Decode tokens/s | End-to-end tokens/s |
| --- | ---: | ---: | ---: |
| Ordinary SGLang AR | 27,133 | 168.29 (1.00×) | 155.65 (1.00×) |
| SoloSpec patch, first GB200 | 28,005 | 541.88 (3.22×) | 403.55 (2.59×) |
| SoloSpec patch, second GB200 | 28,005 | 540.00 (3.21×) | 402.51 (2.59×) |
| Our GB200 reference run, research runtime | 28,005 | 546.78 | — |

Decode throughput divides API completion tokens by the summed time after the first returned content. End-to-end throughput includes time to first content. The multiples compare each patch run with ordinary AR on these 71 prompts. The paper’s charts use a tuned AR baseline for each hardware and workload combination.

Both patch runs matched all 71 completion texts from our GB200 reference run. Each used the learned head for all 2,735 verifier rounds, averaging 10.24 API completion tokens per round. The original RTX PRO 6000 research run on the same prompts and seed sequence returned 29,589 tokens. Its 3,087 rounds averaged 9.59 API completion tokens or 9.652 server-counted block tokens.

## Serve with the rank-512 adapter

This archived FP8 profile reproduces the historical measurements below using its original scheduler. If a requested stop token and a later generation cap fall inside the same verified block, that scheduler checks the cap first and can emit past the stop. The rank-128 LiteTree profile above includes the corrected scheduler.

From the repository root, in the environment above, download the FP8 target and the two-pass LoRA weights. The launcher reads local files and starts SGLang in offline mode.

```bash
cd serving/sglang_qwen38
hf download Qwen/Qwen3.8-27B-FP8 --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a --local-dir weights/target
hf download nvidia/Qwen3.8-27B-SoloSpec adapter_config.json adapter_model.safetensors \
  --revision 3bf490d9ffa3299740a0d436d933e90bf1565fd3 --local-dir weights/adapter
```

Use a separate runtime directory for this FP8 example. The setup script fetches the pinned SGLang source and FlashInfer wheel and applies the original SoloSpec patches.

```bash
bash setup.sh "$PWD/runtime-fp8"
export SGLANG="$PWD/runtime-fp8/sglang" FLASHINFER_DIR="$PWD/runtime-fp8/flashinfer_0615"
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

## Rank-512 validation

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

Upstream copyrights and third-party license exceptions remain applicable. See
[THIRD-PARTY.txt](../../THIRD-PARTY.txt), [LICENSES/](../../LICENSES/), and the
[patch attribution inventory](../../LICENSES/patch-attribution.json).
