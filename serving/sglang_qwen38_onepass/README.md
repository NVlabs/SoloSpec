# One-pass Qwen3.8-27B SoloSpec on SGLang

[Download source (ZIP)](../../downloads/SoloSpec-SGLang.zip) · [GitHub guide](https://github.com/NVlabs/SoloSpec/blob/main/serving/sglang_qwen38_onepass/README.md)

This SGLang integration runs one-pass decoding with a local LoRA adapter and matching LiteTree head. It uses one GB200, the NVFP4 target and one active request at a time.

## Start the server

Start the pinned Linux arm64 container in the [SGLang environment instructions](../sglang_qwen38/#environment). Set `PAIR_DIR` to the directory containing your local adapter and head inside the container. From the repository root, run

```bash
PAIR_DIR=/path/to/local/pair
bash serving/sglang_qwen38/setup.sh --qwen-onepass serving/sglang_qwen38_onepass/runtime
python3 serving/sglang_qwen38_onepass/launch.py --pair "$PAIR_DIR" --output "$PWD/onepass-run"
```

The launcher verifies the local files and the patched SGLang modules. It downloads the pinned NVFP4 target unless you pass a local target directory with `--model-dir`. The first start compiles kernels. [NVFP4 target](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80)

## Check a request

Open a second shell in the same container and run from the repository root

```bash
python3 serving/sglang_qwen38_onepass/check_onepass.py --stats "$PWD/onepass-run/stats.jsonl"
python3 serving/sglang_qwen38_onepass/check_onepass.py --stats "$PWD/onepass-run/stats.jsonl" --temperature 1 --seed 1234
```

The checker compares each streamed block with the matching request ID in the trace. It prints the generated text, the number of packed forwards and the number of verified trees with multiple children at a node. The initial block starts from the pending target token and an empty proposal. The live drafter rows in that forward supply the first learned tree for the following block.

When both filters are active, SGLang applies top-k and top-p jointly to the first output token. On subsequent tokens, the verifier renormalizes the top-k probabilities before applying top-p. [SGLang sampler](https://github.com/sgl-project/sglang/blob/fec613184480bd6fc5bfc9967bfb24a6125f684c/python/sglang/srt/layers/sampler.py#L255-L262) · [SGLang speculative verification](https://github.com/sgl-project/sglang/blob/fec613184480bd6fc5bfc9967bfb24a6125f684c/python/sglang/srt/speculative/eagle_utils.py#L677-L701)

## Packed forward

Each decode block runs one target-model forward over 64 physical rows. The first 32 rows verify a tree with the base weights. One row repeats the pending token, and the last 31 rows carry the row-selective LoRA updates. Each verifier node attends to its committed prefix and its own ancestry. The draft rows attend to the verifier and draft rows. The two recurrent lanes start from the committed prefix, and the server commits only the accepted verifier path.

The next block uses top-8 soft embeddings for the draft rows. The LiteTree head scores up to 20 candidate IDs per position from the draft logits, aligned hidden states and frozen target embeddings. Best-first selection produces a 32-node verifier tree. The sampled mode draws from the target distribution at the verifier nodes with the requested temperature, top-k and top-p. [Scorer](https://github.com/NVlabs/SoloSpec/blob/a9db7c9ab6a49493c67d7983e6979de25899cf67/serving/sglang_qwen38_onepass/head.py) · [Tree builder](https://github.com/NVlabs/SoloSpec/blob/a9db7c9ab6a49493c67d7983e6979de25899cf67/serving/sglang_qwen38_onepass/qwen_onepass_runtime.py) · [SGLang patch](https://github.com/NVlabs/SoloSpec/blob/a9db7c9ab6a49493c67d7983e6979de25899cf67/serving/sglang_qwen38_onepass/onepass.patch)
