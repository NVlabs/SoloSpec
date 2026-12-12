# DiffusionGemma 26B-A4B two-pass SoloSpec

The rank-512 draft adapter was trained on the decoder weights of Google's DiffusionGemma-26B-A4B-it. The adapter proposes up to 32 tokens with bidirectional block attention. A second forward pass through the frozen causal decoder verifies the proposal. The verifier carries its top-eight token distributions into the next draft. This example uses a chain and loads 367,656,960 trained adapter parameters across 115 attention projections.

Native DiffusionGemma generates a canvas by iterative denoising. The SoloSpec target uses the same decoder weights in the autoregressive Gemma 4 architecture. The Google Gemma 4 repository supplies the architecture configuration and tokenizer for the BF16 example. The language-model weights come from DiffusionGemma.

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

PYTHONPATH="$PWD/code" python serving/diffusiongemma/run_pytorch.py \
  --model weights/diffusiongemma-bf16 --stock weights/gemma4-config --adapter weights/diffusiongemma-adapter \
  --prompt 'Write a Python function that computes the n-th Fibonacci number and explain its time complexity.' \
  --max-new-tokens 96 --check
```

`--check` compares every generated token and the stop token with autoregressive decoding. Add `--temperature 1 --seed 1234 --check` to repeat a sampled request with top-k 20 and top-p 0.95. The JSON includes the text, token IDs and number of tokens committed per verifier call.

On a GB300, the Fibonacci command above produced 96 tokens in 9 verifier calls. All 96 token IDs matched autoregressive decoding. At temperature 1 and seed 1234, the same prompt produced 96 tokens in 11 calls, with identical IDs on a repeat. The prompt “What is 2 + 2? Answer only with the digit.” produced `4` followed by turn-end token 106 in both modes.
