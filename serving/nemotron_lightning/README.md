# Nemotron 3.5 Lightning in PyTorch

Use Nemotron 3.5 Lightning in PyTorch to generate text with SoloSpec.

## Install

Use Python 3.12 and a BF16-capable CUDA GPU. The reference expands the NVFP4 target weights to BF16, which peaked at 64.2 GB while loading on GB200. Run these commands from the repository root.

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install transformers==5.8.1 safetensors huggingface_hub
export PYTHONPATH="$PWD/pytorch"
```

## Run the released pair

```bash
python serving/nemotron_lightning/run_pytorch.py generate \
  --prompt 'What is the capital of France? Answer in one word.' --max-new-tokens 24 --check
```

The command downloads the target, adapter and matching LiteTree head. The PyTorch reference recomputes the prefix and branches so you can inspect the proposed tokens, their parent nodes and the accepted path. `--check` compares every generated ID with greedy autoregressive decoding, including the stop token when reached. For an offline run, pass the downloaded target as `--model` and the adapter directory as `--pair`. For serving throughput, use the vLLM integration. [Model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec) · [vLLM guide](../vllm/nemotron-lightning/README.md)

To use chain verification with a compatible local adapter, pass `--trained-adapter /path/to/adapter` to the generation command. For adapter training, see the [NVIDIA Model Optimizer recipes](https://github.com/NVIDIA/Model-Optimizer/blob/0da4b4473e8a4ddd68bac783af53cd62e7929053/examples/speculative_decoding/doc/solospec.md#recipes).
