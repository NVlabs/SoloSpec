# Qwen3.8-27B SoloSpec on SGLang

[Download source (ZIP)](../../downloads/SoloSpec-SGLang.zip) · [GitHub guide](https://github.com/NVlabs/SoloSpec/blob/main/serving/sglang_qwen38/README.md) · [One-pass engine for local weights](../sglang_qwen38_onepass/)

Serve Qwen3.8-27B with SoloSpec and the NVFP4 target on one GB200. [Model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec)

## Environment

On a Linux arm64 GB200 host with Docker and the NVIDIA Container Toolkit, start the pinned SGLang image from the repository root. [Upstream Dockerfile](https://github.com/sgl-project/sglang/blob/d59c1ddf70ee17fcc41c053ed38bd60bc6cc28cc/docker/Dockerfile) · [Image build](https://github.com/sgl-project/sglang/actions/runs/31445490400)

```bash
IMAGE=lmsysorg/sglang@sha256:ee63304703432429d55cf2e4579b70c5a334ed4cc49194fb5290c077fcbbd4a0
docker pull --platform linux/arm64 "$IMAGE"
docker run --rm -it --name solospec-qwen38 --platform linux/arm64 --gpus device=0 \
  --shm-size=16g --mount "type=bind,source=$PWD,target=/work" --workdir /work "$IMAGE" bash
```

## Serve Qwen3.8-27B

From the repository root inside the container, run

```bash
cd serving/sglang_qwen38
bash setup.sh "$PWD/runtime"
python3 launch.py --runtime "$PWD/runtime" --output "$PWD/run"
```

The launcher downloads and verifies `nvidia/Qwen3.8-27B-SoloSpec` at `2e1c77c5e46b2553cb15bafde6ea8a33852eb879` and `nvidia/Qwen3.8-27B-NVFP4` at `482ca0f3832238542f8f5295dde86b5f22711d80`. The first launch compiles the kernels. To use local weights, pass the adapter and LiteTree head directory to `--pair` and the target directory to `--model-dir`. With a Hub ID, `--revision` selects the checkpoint revision. [Checkpoint files](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/main) · [NVFP4 target](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80)

Rerun the same setup command to upgrade an existing Qwen runtime. The launcher checks the digest of the scheduler that handles stop tokens inside verified blocks and prints the upgrade command if it differs.

Once the server is ready, run `docker exec -it solospec-qwen38 bash` from a second host terminal. In that shell, send a greedy request and a seeded sampling request.

```bash
cd /work/serving/sglang_qwen38
python3 check_litetree.py --stats "$PWD/run/stats.jsonl"
python3 check_litetree.py --stats "$PWD/run/stats.jsonl" --temperature 1 --seed 1234
```

Run these checks against an idle server. Each one prints the generated text and compares the token counts in the streamed output blocks with the learned-head trace for that request. Coalesced stream events or missing route records make the check fail. The trace identifies the configured provider and counts emitted tokens per block. To check the parents delivered to verification after changing the worker, capture those indices at both scoring and verification. Run `python3 test_check_litetree.py` to exercise the checker’s missing-round and fallback cases.

To check stop handling, run `python3 check_litetree_stops.py --stats "$PWD/run/stats.jsonl"` in the same shell. The checker places a stop token inside a verified block and tries output limits just before, at and after the token. A stop before the limit must return `stop` with the requested ID. Reaching the limit returns `length`. Use `--prompt` to test another prompt.

For sampled requests, omitting the seed draws a fresh seed for each request. Set `sampling_seed` on the native API or `seed` on the OpenAI-compatible API to repeat a run on the same server. Results can vary across server launches. At verification, this two-pass runtime renormalizes the top-k probabilities before applying top-p. Ordinary SGLang applies both filters jointly. The SoloSpec route returns HTTP 400 for active token bias, minimum length, repetition penalties or constrained output grammars. [Request parameters and defaults](https://github.com/NVlabs/SoloSpec/blob/main/serving/README.md#request-controls) · [Request-control checks](https://github.com/NVlabs/SoloSpec/blob/0c91261fa8c22c8a2a0e5e7adeee04ddece82ee1/serving/sglang_qwen38/check_request_controls.py)

### GB200 coding benchmark

We compared SoloSpec with ordinary SGLang autoregressive decoding (AR) on 71 SPEED-Bench Qual coding prompts using the same NVFP4 target. Ten entries in the public dataset are templates that require their upstream problem statement or starter code. The benchmark used the filled prompts. [SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench)

Each run used one GB200, batch size one, thinking off, temperature 1, top-k 20, top-p 0.95 and a 1,024-token limit. Request seeds ran from 1234 to 1304 in prompt order. The two sampling implementations produced different texts on all 71 prompts.

| Runtime | Completion tokens | Decode tokens/s | End-to-end tokens/s |
| --- | ---: | ---: | ---: |
| Ordinary SGLang AR | 27,133 | 168.29 (1.00×) | 155.65 (1.00×) |
| SoloSpec patch, first GB200 | 28,005 | 541.88 (3.22×) | 403.55 (2.59×) |
| SoloSpec patch, second GB200 | 28,005 | 540.00 (3.21×) | 402.51 (2.59×) |
| Our GB200 reference run, research runtime | 28,005 | 546.78 | — |

Decode throughput divides API completion tokens by the summed time after the first returned content. End-to-end throughput includes time to first content. The multiples compare each patch run with ordinary AR on these 71 prompts. The paper’s charts use a tuned AR baseline for each hardware and workload combination.

Both patch runs matched all 71 completion texts from our GB200 reference run. Each used the learned head for all 2,735 verifier rounds, averaging 10.24 API completion tokens per round. The original RTX PRO 6000 research run on the same prompts and seed sequence returned 29,589 tokens. Its 3,087 rounds averaged 9.59 API completion tokens or 9.652 server-counted block tokens.

## Runtime details

The adapter drafts a block of tokens. The LiteTree head scores candidates using the draft hidden states and frozen target embeddings. The NVFP4 target verifies the selected branches with the adapter disabled. The PyTorch demo uses the same adapter and head with a BF16 target. [Scoring provider](https://github.com/NVlabs/SoloSpec/blob/0c91261fa8c22c8a2a0e5e7adeee04ddece82ee1/serving/sglang_qwen38/litetree_provider.py) · [PyTorch Fibonacci demo](https://github.com/NVlabs/SoloSpec/blob/main/docs/PYTORCH.md#reproduce-the-fibonacci-demo)

The installer applies the SoloSpec, learned scoring and block-stop patches to the pinned SGLang source. It also patches three Python files in FlashInfer 0.6.15. The container import hooks select the patched FlashInfer package and provide stubs for optional kernels missing from SGLang Kernel 0.4.6.post1. [Upstream SGLang revision](https://github.com/sgl-project/sglang/commit/fec613184480bd6fc5bfc9967bfb24a6125f684c) · [Patches](https://github.com/NVlabs/SoloSpec/tree/0c91261fa8c22c8a2a0e5e7adeee04ddece82ee1/serving/sglang_qwen38/patches) · [Block-stop patch](https://github.com/NVlabs/SoloSpec/blob/0c91261fa8c22c8a2a0e5e7adeee04ddece82ee1/serving/diffusiongemma/sglang-block-stop.patch) · [Container import hooks](https://github.com/NVlabs/SoloSpec/blob/0c91261fa8c22c8a2a0e5e7adeee04ddece82ee1/serving/sglang_qwen38/runtime_overrides/sitecustomize.py)

## Credits

The SGLang and FlashInfer changes were written by Pavlo Molchanov (NVIDIA). SGLang and FlashInfer
are Apache-2.0 licensed. The patches are distributed under those projects' license terms.

Upstream copyrights and third-party license exceptions remain applicable. See
[THIRD-PARTY.txt](https://github.com/NVlabs/SoloSpec/blob/0c91261fa8c22c8a2a0e5e7adeee04ddece82ee1/THIRD-PARTY.txt), [LICENSES/](https://github.com/NVlabs/SoloSpec/tree/0c91261fa8c22c8a2a0e5e7adeee04ddece82ee1/LICENSES), and the
[patch attribution inventory](https://github.com/NVlabs/SoloSpec/blob/0c91261fa8c22c8a2a0e5e7adeee04ddece82ee1/LICENSES/patch-attribution.json).
