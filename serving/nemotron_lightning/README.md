# Nemotron 3.5 Lightning in PyTorch

Use Nemotron 3.5 Lightning in PyTorch to generate text with SoloSpec or train a draft adapter on your own prompts.

## Install

Use Python 3.12 and a BF16-capable CUDA GPU. The reference expands the NVFP4 target weights to BF16, which peaked at 64.2 GB while loading on GB200. Training needs additional memory for activations, gradients and the optimizer. Run these commands from the repository root.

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

## Train a draft adapter

```bash
printf '%s\n' 'What is the capital of France? Answer in one word.' \
  'Write a short sentence about winter.' > prompts.txt
python serving/nemotron_lightning/run_pytorch.py train \
  --prompts prompts.txt --output runs/lightning-r8 --rank 8 --steps 3 --max-new-tokens 12
python serving/nemotron_lightning/run_pytorch.py generate \
  --trained-adapter runs/lightning-r8 --prompt 'What is 2 + 2? Answer with the digit only.' \
  --max-new-tokens 12 --check
```

On each update, the draft adapter proposes a block and the frozen target supplies the accepted prefix and the first correction. The trainer updates the LoRA weights with expected-length loss and position-weighted cross-entropy. It saves the PEFT adapter, draft settings and loss history.

To continue an existing adapter, replace `--rank 8` with `--init-adapter released` or `--init-adapter runs/lightning-r8` and choose a new output directory. This starts a new optimizer. The `--trained-adapter` command uses chain verification for locally trained weights.
