# Qwen3.8-27B SoloSpec on SGLang

[Download source (ZIP)](../../downloads/SoloSpec-SGLang.zip) · [GitHub guide](https://github.com/NVlabs/SoloSpec/blob/480082e0bfffc3e5fd697c44179e6ccfe11f5851/serving/sglang_qwen38/README.md)

Serve the Qwen3.8-27B SoloSpec checkpoint with the NVFP4 target on one GB200. The launcher downloads and verifies the released weights. [Model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec)

## Environment

The serving tests used one NVIDIA GB200 on Linux arm64. The original SGLang image contains Python 3.12.3, PyTorch 2.13.0+cu130, CUDA 13.0, Triton 3.7.1, Transformers 5.12.1 and SGLang Kernel 0.4.6.post1.

On a GB200 host with Docker and the NVIDIA Container Toolkit, open a shell from the repository root. The digest below identifies the tested arm64 image. Its original nightly tag has expired. [Upstream Dockerfile](https://github.com/sgl-project/sglang/blob/d59c1ddf70ee17fcc41c053ed38bd60bc6cc28cc/docker/Dockerfile) · [Original image build](https://github.com/sgl-project/sglang/actions/runs/31445490400)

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

The default checkpoint is `nvidia/Qwen3.8-27B-SoloSpec` at revision `2e1c77c5e46b2553cb15bafde6ea8a33852eb879`. The launcher verifies its rank-128 LoRA and matching LiteTree head. It downloads the target `nvidia/Qwen3.8-27B-NVFP4` at revision `482ca0f3832238542f8f5295dde86b5f22711d80` and checks its shards. The first launch compiles the kernels. To use locally staged weights, pass the checkpoint directory to `--pair` and the NVFP4 target directory to `--model-dir`. With a Hub ID, `--revision` selects the checkpoint revision. [Checkpoint files](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/2e1c77c5e46b2553cb15bafde6ea8a33852eb879) · [NVFP4 target](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80)

Rerun the same setup command to upgrade an existing Qwen runtime. The launcher checks the digest of the scheduler that handles stop tokens inside verified blocks and prints the upgrade command if it differs.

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

## Runtime details

During the draft pass, the base model uses the LoRA adapter to propose a 32-token block. The learned head scores 20 candidate tokens per position using the draft hidden states and frozen target embeddings. SGLang builds the verification tree with branch top-k 8 and hedge weight 0.5. The NVFP4 target verifies the selected branches with the adapter disabled. The PyTorch demo uses the same released adapter and head with a BF16 target. [Scoring provider](https://github.com/NVlabs/SoloSpec/blob/480082e0bfffc3e5fd697c44179e6ccfe11f5851/serving/sglang_qwen38/litetree_provider.py) · [PyTorch Fibonacci demo](https://github.com/NVlabs/SoloSpec/blob/480082e0bfffc3e5fd697c44179e6ccfe11f5851/docs/PYTORCH.md#reproduce-the-fibonacci-demo)

The installer applies the SoloSpec, learned scoring and block-stop patches to the pinned SGLang source. It also patches three Python files in FlashInfer 0.6.15. The container import hooks select the patched FlashInfer package and provide stubs for optional kernels missing from SGLang Kernel 0.4.6.post1. [Upstream SGLang revision](https://github.com/sgl-project/sglang/commit/fec613184480bd6fc5bfc9967bfb24a6125f684c) · [Patches](https://github.com/NVlabs/SoloSpec/tree/480082e0bfffc3e5fd697c44179e6ccfe11f5851/serving/sglang_qwen38/patches) · [Block-stop patch](https://github.com/NVlabs/SoloSpec/blob/480082e0bfffc3e5fd697c44179e6ccfe11f5851/serving/diffusiongemma/sglang-block-stop.patch) · [Container import hooks](https://github.com/NVlabs/SoloSpec/blob/480082e0bfffc3e5fd697c44179e6ccfe11f5851/serving/sglang_qwen38/runtime_overrides/sitecustomize.py)

## Credits

The SGLang and FlashInfer changes were written by Pavlo Molchanov (NVIDIA). SGLang and FlashInfer
are Apache-2.0 licensed. The patches are distributed under those projects' license terms.

Upstream copyrights and third-party license exceptions remain applicable. See
[THIRD-PARTY.txt](https://github.com/NVlabs/SoloSpec/blob/480082e0bfffc3e5fd697c44179e6ccfe11f5851/THIRD-PARTY.txt), [LICENSES/](https://github.com/NVlabs/SoloSpec/tree/480082e0bfffc3e5fd697c44179e6ccfe11f5851/LICENSES), and the
[patch attribution inventory](https://github.com/NVlabs/SoloSpec/blob/480082e0bfffc3e5fd697c44179e6ccfe11f5851/LICENSES/patch-attribution.json).
