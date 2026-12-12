# DiffusionGemma 26B-A4B two-pass SoloSpec

The rank-512 draft adapter was trained on the decoder weights of Google's DiffusionGemma-26B-A4B-it. The adapter proposes up to 32 tokens with bidirectional block attention. A second forward pass through the frozen causal decoder verifies the proposal. The chain carries the verifier’s top eight candidates per position into the next draft. It loads 367,656,960 trained adapter parameters across 115 attention projections.

The released 30,000-step adapter used an inclusive bidirectional radius of 1,024 on sliding-attention layers. A draft query sees the prefix key 1,024 positions back and every token in the 32-token draft block. Causal prefill, verification and AR decoding see at most 1,024 keys including the current token, so their maximum backward distance is 1,023. A tree verifier uses the depth of each node to locate that boundary. Full-attention layers see the entire eligible prefix.

Native DiffusionGemma generates a canvas by iterative denoising. The SoloSpec target uses the same decoder weights in the autoregressive Gemma 4 architecture. The Google Gemma 4 repository supplies the architecture configuration and tokenizer for both examples. The PyTorch loader maps DiffusionGemma’s `model.decoder.layers`, `embed_tokens` and `norm` into `model.language_model`, where the PEFT target expression matches. In the five full-attention layers (5, 11, 17, 23 and 29), Gemma reuses the key projection for values. This gives 115 independent attention projections across the 30 decoder layers.

## PyTorch

Run from the SoloSpec repository root. On an NVIDIA GB300, use Python 3.12, CUDA 13, PyTorch 2.9.0, Transformers 5.8.1 and PEFT 0.14.0. The BF16 download is about 52 GB. Install the packages using the [PyTorch installation instructions](../../docs/PYTORCH.md#install). The multimodal model class also imports Pillow.

```bash
python -m pip install 'pillow==13.0.0'
hf download google/diffusiongemma-26B-A4B-it \
  --revision cd40195554d3cfcb56f34b9adfb66efc790ed5b6 \
  --include '*.safetensors' '*.json' --local-dir weights/diffusiongemma-bf16
hf download google/gemma-4-26B-A4B-it config.json tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --local-dir weights/gemma4-config
hf download nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec adapter_model.safetensors adapter_config.json \
  --revision ab18a69696f6a0a3f3a9e730a4be987872cc5db2 --local-dir weights/diffusiongemma-adapter

# Verify the downloaded BF16 shard bytes once.
(cd weights/diffusiongemma-bf16 && sha256sum -c ../../serving/diffusiongemma/bf16-shards.sha256)

PYTHONPATH="$PWD/code" python serving/diffusiongemma/run_pytorch.py \
  --model weights/diffusiongemma-bf16 --stock weights/gemma4-config --adapter weights/diffusiongemma-adapter \
  --prompt 'Write a Python function that computes the n-th Fibonacci number and explain its time complexity.' \
  --max-new-tokens 96 --check
```

`--check` compares every generated token and the stop token with autoregressive decoding. It runs the first draft block with and without the loaded adapter and reports the largest absolute logit change over proposal positions. An identical or nonfinite result fails the check. Add `--temperature 1 --seed 1234 --check` to repeat a sampled request with top-k 20 and top-p 0.95. The JSON includes the text, token IDs and number of tokens committed per verifier call.

On a GB300, the Fibonacci command above produced 96 tokens in 9 verifier calls. All 96 token IDs matched autoregressive decoding. At temperature 1 and seed 1234, the same prompt produced 96 tokens in 11 calls, with identical IDs on a repeat. The prompt “What is 2 + 2? Answer only with the digit.” produced `4` followed by turn-end token 106 in both modes.

## SGLang on GB200

The SGLang example serves NVIDIA’s NVFP4 DiffusionGemma checkpoint with the same rank-512 adapter. It uses ModelOpt NVFP4 experts, BF16 attention and BF16 KV cache. Each server uses one GPU and handles one request at a time. The launcher supports a linear chain and a 32-node verification tree built from the draft logits with branch top-k 8. The tree carries ten verifier candidates between rounds. Training, the PyTorch reader and the SGLang chain carry eight. The published weights here contain the rank-512 adapter. The paper’s 4.7M-parameter LiteTree additionally requires a separately trained scoring head.

Open the [tested GB200 container](../sglang_qwen38/README.md#environment) and run these commands from the repository root inside it. The first launch compiles the FlashInfer MoE kernels. The launcher sets the algorithm options for the selected route and clears inherited `SGLANG_DLLM_*` and `SGLANG_TRITON_EXTEND_*` overrides.

```bash
hf download nvidia/diffusiongemma-26B-A4B-it-NVFP4 \
  --revision ec4ff3df205028f4e81c954c2227f9312b3ec2ea \
  --include '*.safetensors' '*.json' '*.jinja' --local-dir weights/diffusiongemma-nvfp4
hf download google/gemma-4-26B-A4B-it config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --local-dir weights/gemma4-config
hf download nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec adapter_model.safetensors adapter_config.json \
  --revision ab18a69696f6a0a3f3a9e730a4be987872cc5db2 --local-dir weights/diffusiongemma-adapter
bash serving/sglang_qwen38/setup.sh --diffusiongemma "$PWD/runtime-gemma"

python3 serving/diffusiongemma/launch_sglang.py \
  --model weights/diffusiongemma-nvfp4 --stock weights/gemma4-config --adapter weights/diffusiongemma-adapter \
  --runtime "$PWD/runtime-gemma" --output "$PWD/run-gemma"
```

From a second shell in the same container, check a greedy request and repeat a sampled request at temperature 1, top-k 20, top-p 0.95 and seed 1234. The checker reads the generated token IDs and validates the two-forward-pass trace on the idle server.

```bash
python3 serving/diffusiongemma/check_sglang.py \
  --tokenizer weights/gemma4-config --stats "$PWD/run-gemma/stats.jsonl"
python3 serving/diffusiongemma/check_sglang.py \
  --tokenizer weights/gemma4-config --stats "$PWD/run-gemma/stats.jsonl" --temperature 1
```

To use the verification tree, launch with `--tree --output "$PWD/run-gemma-tree"`, then use `--tree --stats "$PWD/run-gemma-tree/stats.jsonl"` on the checker. To compare greedy IDs with ordinary autoregressive generation, start a second launcher on another GPU using `CUDA_VISIBLE_DEVICES=1`, `--autoregressive --port 30001` and a separate `--output` directory. Add `--ar-url http://127.0.0.1:30001 --check-stops` to the default greedy check. This compares output IDs and finish reasons for requested stops before, at and after an eight-token cap. The container must have access to both GPUs for this comparison.

The short prompt below checks how the server handles a turn-end token inside an accepted block.

```bash
python3 serving/diffusiongemma/check_sglang.py \
  --tokenizer weights/gemma4-config --stats "$PWD/run-gemma/stats.jsonl" \
  --prompt 'What is 2 + 2? Answer only with the digit.'
```

On GB200, the chain and the headless tree matched all 32 greedy coding-prompt tokens from the independent AR server. Each took three verifier rounds. Both also matched AR’s IDs and finish reasons when the requested stop fell before, at or after the eight-token cap. With a 1,092-token arithmetic prompt, all three servers returned `4` followed by turn-end ID 106 at temperatures 0 and 1.

At temperature 1, the coding request took two verifier rounds on the chain and three on the tree. Every recorded round used two forward passes. Each server reproduced its own sampled coding and histogram IDs with seed 1234. On the histogram prompt, an intervening request with seed 4321 changed the continuation, and returning to 1234 reproduced the original IDs and finish reason. Sampled coding and histogram outputs differed across servers.

### Long-prompt greedy comparison

On the 1,088-token histogram prompt below, all three servers produced the same first eight greedy IDs. At token nine, ordinary AR chose ID 7132 (“frequency”) and both block verifiers chose ID 15779 (“identical”). The chain and tree first differed from each other at token 24. Both stopped at turn-end after 29 tokens, while AR reached the 32-token cap. On this GB200 NVFP4 example, the comparison below exits with a nonzero status and prints both token sequences. In the separate GB300 BF16 PyTorch check, the released adapter matched all 32 greedy AR tokens, and a freshly trained adapter matched all 24 on its held-out prompt.

The frozen NVFP4 target also changed its greedy output when the prefill boundary moved on the AR server alone. For example, supplying the first generated ID as part of the prompt changed the eighth ID from 506 to 1091. Supplying all eight shared IDs as part of the prompt gave the same next token, 7132, on all three servers.

With seven shared IDs supplied, both AR and the chain generated eighth ID 506. For that token, the first layer received identical query, key and value tensors for the current row. All 30 layers also read the same historical keys and values. The first layer’s BF16 attention outputs differed in 80 of 4,096 elements, by at most 0.0078125. Recomputing the row’s attention in FP64 at each layer gave both paths the same ninth ID, 7132. The native chain had chosen 67144 on this prefix.

A separate ordinary AR control enabled upstream SGLang’s `--enable-deterministic-inference` with the same Triton attention and FlashInfer CUTLASS NVFP4 experts. It repeated all nine requested greedy IDs. Its eighth ID was 1091 with uninterrupted decoding and 506 when the same first three generated IDs were supplied in prefill. The seven preceding IDs matched in both cases. [Upstream deterministic-inference guide](https://github.com/sgl-project/sglang/blob/fec613184480bd6fc5bfc9967bfb24a6125f684c/docs_new/docs/advanced_features/deterministic_inference.mdx)

```bash
prompt=$(python3 -c 'print("Read these color labels." + " blue" * 1060 + " Explain in one sentence how a histogram represents them.")')
python3 serving/diffusiongemma/check_sglang.py \
  --url http://127.0.0.1:30000 --ar-url http://127.0.0.1:30001 \
  --tokenizer weights/gemma4-config --stats "$PWD/run-gemma/stats.jsonl" \
  --prompt "$prompt" --max-new-tokens 32
```

The GPU regressions use identifiable KV values at distances 1,022 through 1,025 in the Triton kernels for draft, causal prefill, chain and tree verification, and one-token AR decode. They also exercise the request-owned random generator on all host-tree sampling paths.

```bash
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export PYTHONPATH="$PWD/serving/sglang_qwen38/runtime_overrides:$PWD/runtime-gemma/flashinfer_0615:$PWD/runtime-gemma/sglang/python"
python3 serving/diffusiongemma/test_sglang_window.py -v
python3 serving/diffusiongemma/test_tree_sampling.py -v
```

## Train a new adapter in PyTorch

Use the BF16 DiffusionGemma weights, Google Gemma 4 tokenizer and PyTorch environment from the PyTorch section. Supply a UTF-8 text file with one user prompt on each line. The trainer initializes a fresh attention LoRA and generates its targets as it trains. Rank 8 trains 5,744,640 parameters across the same 115 projections as the released rank-512 adapter.

```bash
printf '%s\n' 'Write a short Python function that reverses a list and explain how it works.' \
  'Describe why autumn leaves change color.' > gemma-prompts.txt
PYTHONPATH="$PWD/pytorch:$PWD/code" python serving/diffusiongemma/train_pytorch.py \
  --model weights/diffusiongemma-bf16 --stock weights/gemma4-config \
  --prompts gemma-prompts.txt --output runs/gemma-r8 --rank 8 --steps 3 --lr 3e-5 --max-new-tokens 64
```

Each step drafts a 32-token block with LoRA enabled. Full-attention layers see the whole block, and sliding-window layers apply Gemma’s window. The frozen causal decoder verifies the proposal with LoRA disabled. Its greedy accepted tokens advance the prompt, and its top-eight token distributions carry into the next draft. AdamW uses weight decay 0.01 and updates only the LoRA matrices using `2.7 × expected-length loss + 0.3 × position-weighted cross-entropy` through the first rejection. The trainer logs both terms and the pre-clipping gradient norm. Its training receipt records how many zero-initialized LoRA-B matrices became nonzero.

Load the saved PEFT weights in a fresh process and compare a held-out prompt against the frozen decoder. `--trained-adapter` validates the trainer’s file digests and model configurations. `--adapter` checks the published rank-512 weights against their fixed digest.

```bash
PYTHONPATH="$PWD/code" python serving/diffusiongemma/run_pytorch.py \
  --model weights/diffusiongemma-bf16 --stock weights/gemma4-config --trained-adapter runs/gemma-r8 \
  --prompt 'Explain how prefix sums help answer range queries.' --max-new-tokens 32 --check
```

On GB300, the three-step run above changed all 115 zero-initialized LoRA-B matrices. After reload, all 32 prefix-sum tokens matched frozen autoregressive decoding. The arithmetic prompt returned `4` and stopped at token 106.

A separate GB300 run trained on a 1,091-token prompt and reloaded the fresh rank-8 adapter on a 1,086-token held-out prompt. All 115 LoRA-B matrices changed. Enabling the reloaded adapter changed first-block draft logits by up to 2.21875, and all 24 generated tokens matched the frozen BF16 AR control. The published rank-512 adapter changed first-block logits by up to 34.0 and matched the AR control for all 32 tokens in its check. The checker rejected a freshly rehashed adapter with every LoRA-B matrix zeroed.

Run the CPU regressions for the mixed window, the training loss at each Gemma stop ID and the adapter-effect check with `PYTHONPATH="$PWD/pytorch:$PWD/code" python serving/diffusiongemma/test_pytorch.py -v`.
