# Decode a prompt with Qwen3.8-27B

Run Qwen3.8-27B on one CUDA GPU. Its SoloSpec adapter drafts a block and the base model verifies it. The Fibonacci demo records both greedy runs and checks their output token IDs before saving the replay.

## Install

The BF16 model snapshot contains 55.6 GB of weights. An 80 GB or larger BF16-capable NVIDIA GPU is a practical starting point for a short prompt. On Linux GB300, use Python 3.12 and a CUDA 13-compatible driver. The first command installs PyTorch 2.9.0 with CUDA 13.0 and Triton 3.5.0. For another CUDA environment, select the PyTorch and Triton builds for your platform. Run the remaining commands from the repository root.

```bash
python -m pip install 'torch==2.9.0' --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'transformers==5.8.1' 'peft==0.14.0' 'accelerate==1.15.0' 'safetensors==0.8.0' 'huggingface-hub==1.33.0'
export PYTHONPATH="$PWD/pytorch"
```

On GB300, select the CUDA 13 assembler bundled with the arm64 PyTorch wheel.

```bash
export TRITON_PTXAS_PATH="$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "bin" / "ptxas")')"
```

## Reproduce the Fibonacci demo

The prompt is “Write a Python function that returns the n-th Fibonacci number using memoization, with a short docstring.” Both decoders use greedy decoding with the BF16 base. LiteTree scores candidates from the paired adapter and builds a 32-node tree. The base verifies all root-to-leaf paths in one batch. The recorder checks every output token ID, including the first EOS selected from the base model’s configured stop IDs. When a run reaches its token limit, the trace records a null terminal ID.

By default the recorder downloads [the released adapter and LiteTree head](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/2e1c77c5e46b2553cb15bafde6ea8a33852eb879). To use another Hub ID or a local snapshot, pass `--pair` with a directory or repository containing `adapter_config.json`, `adapter_model.safetensors`, `litetree/config.json` and `litetree/head.safetensors`. For a Hub snapshot, add `--revision <commit>`. The scorer verifies the matched rank-128 adapter, learned head and frozen base embedding at startup. The default BF16 base is pinned to [the revision used for the recording](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0). Use `--model` for a local or Hub base, and `--model-revision` to choose a Hub revision.

```bash
python -m pip install 'pillow==13.0.0'
python -m solospec.litetree_replay --revision 2e1c77c5e46b2553cb15bafde6ea8a33852eb879 --trace fibonacci.html --gif fibonacci.gif
```

Open `fibonacci.html` to replay the measured token arrivals. Omit `--gif` to skip Pillow and font rendering. If needed, pass a monospace TrueType font with `--font`.

On one GB300, both decoders produced the same 101 output tokens and the same EOS. Greedy AR took 10.33 s and SoloSpec took 9.29 s across 8 tree-verification calls. The block average excludes the first token, which comes from prefill. The replay starts each draft with the verifier’s next token and masks the other 31 positions. It recomputes each verified prefix. The SGLang implementation reuses state and carries verifier predictions into the next draft.

![Greedy Qwen3.8-27B Fibonacci generation. Each color on the right shows one verified block.](assets/qwen38-fibonacci.gif)

## Run and replay with the rank-512 adapter

For the earlier rank-512 adapter, `python -m solospec.sampled_replay --greedy --trace fibonacci.html` records the same prompt with chain verification. You can also pass an arbitrary prompt to the decoder.

```bash
python -m solospec.decode \
  --prompt "List the integers from one through twelve in ascending order, separated by commas." \
  --max-new-tokens 48 --trace decode.html --check
```

Open `decode.html` in a browser and press **Play**. Each highlight shows the text added by one autoregressive step or one verifier call. The clock includes prefill and any first-run kernel overhead. The HTML contains the prompt and output, with no model or network dependency.

The integer-list example was tested on one NVIDIA GB300 with PyTorch 2.9.0, CUDA 13.0, Transformers 5.8.1 and PEFT 0.14.0. The rank-512 adapter produced the same 37 greedy token IDs as the base model in two verifier calls for this prompt.

Omit `--prompt` and `--trace` to enter prompts interactively without reloading the model. An empty prompt exits. Both chain commands load the [rank-512 checkpoint at its original revision](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/3bf490d9ffa3299740a0d436d933e90bf1565fd3). Pass `--adapter` to use a different Hub ID or a local adapter saved by the training example. For a custom Hub adapter, `--adapter-revision` selects a specific revision.

To export this greedy comparison as a compact GIF, install Pillow. The GIF shows six seconds of playback followed by a pause, and its clock shows the original measured time.

```bash
python -m pip install 'pillow==13.0.0'
python -m solospec.replay_gif decode.html decode.gif
```

The rank-512 chain decoder uses two-pass verification with prediction carryover. Paper throughput measurements use separately configured serving engines, precisions, and tree settings. For FP8 serving, see the [SGLang setup and launcher](../serving/sglang_qwen38/README.md). For online training, see the [Qwen3.8 training walkthrough](TRAINING.md).
