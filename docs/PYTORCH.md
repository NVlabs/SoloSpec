# Decode a prompt with Qwen3.8-27B

This example runs a single copy of the BF16 Qwen3.8-27B model on one CUDA GPU. The SoloSpec adapter proposes a block, and the frozen base model verifies it. A second run generates ordinary greedy output from the same prompt. The example compares the token IDs and can replay both runs in a browser.

![The recorded greedy runs generate the same sequence with autoregressive decoding and two-pass SoloSpec](assets/qwen38-decode.gif)

## Install

Use a CUDA environment with a BF16-capable GPU and enough memory for the roughly 54 GB base weights, the adapter, and the prompt cache. A short prompt on an 80 GB or larger GPU is a practical starting point. Install a CUDA-compatible PyTorch build, then install the Python dependencies from the repository root.

```bash
python -m pip install 'transformers==5.8.1' 'peft==0.14.0' 'accelerate==1.15.0' 'safetensors==0.8.0'
export PYTHONPATH="$PWD/pytorch"
```

## Run and replay

```bash
python -m solospec.decode \
  --prompt "List the integers from one through twelve in ascending order, separated by commas." \
  --max-new-tokens 48 --trace decode.html --check
```

Open `decode.html` in a browser and press **Play**. Each highlight shows the text added by one autoregressive step or one verifier call. The two runs execute sequentially on the same GPU. The replay places them on a common clock using their recorded arrival times, including prefill and any first-run kernel overhead. The HTML contains the prompt and output, with no model or network dependency.

The included replay was recorded on one NVIDIA GB300 with PyTorch 2.9.0, CUDA 13.0, Transformers 5.8.1 and PEFT 0.14.0. The published rank-512 adapter produced the same 37 greedy token IDs as the base model in two verifier calls for this prompt. This is a single-prompt correctness check.

Omit `--prompt` and `--trace` to enter prompts interactively without reloading the model. An empty prompt exits. The default base and adapter IDs are `Qwen/Qwen3.8-27B` and `nvidia/Qwen3.8-27B-SoloSpec`. Use `--model` or `--adapter` for local snapshots, including an adapter saved by the training example.

To turn your recorded HTML into a looping GIF like the example above, install Pillow. The GIF shows six seconds of playback followed by a pause, and its clock shows the original measured time.

```bash
python -m pip install 'pillow>=10.1'
python -m solospec.replay_gif decode.html decode.gif
```

The eager PyTorch example uses two-pass chain verification with prediction carryover. Paper throughput measurements use separately configured serving engines, precisions, and tree settings. For FP8 serving, see the [SGLang setup and launcher](../serving/sglang_qwen38/README.md). For online training, see the [Qwen3.8 training walkthrough](TRAINING.md).
