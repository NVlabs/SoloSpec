# Nemotron 3.5 Lightning in PyTorch

Run a short greedy decode with the two-pass Lightning checkpoint or train a draft adapter on your own prompts. The reference expands the public NVFP4 target weights to BF16 on one CUDA GPU. It recomputes prefix and branch states for inspection. Use the [serving integrations](../README.md) for inference-engine throughput.

## Install

Use Python 3.12 and a BF16-capable CUDA GPU. Loading the target peaked at 64.2 GB on GB200. All 6,243 verifier tensors matched the training target bit for bit. Training needs additional memory for activations, LoRA gradients and optimizer state. We ran the training example on one GB300. Start in the repository root.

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

The command downloads the pinned target and the matched adapter and scorer. Each round reports the proposed tokens, their parent nodes and the committed path. `--check` compares every generated ID with greedy autoregressive decoding, including the stop token when reached. For an offline run, pass the downloaded target as `--model` and the matched adapter directory as `--pair`. [Model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec)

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

On each update, the current draft LoRA proposes a block, and the frozen target supplies the accepted prefix and the first correction. Training uses expected-length loss and position-weighted cross-entropy. The draft reuses the release’s skipped layers and shared top-six expert routing. The verifier uses its complete model and per-token routing.

The released adapter used 32-position training blocks and offline recovery examples. This on-policy example uses eight-row blocks (one pending token and seven draft positions) and saves the PEFT adapter, draft settings and loss history. To continue an existing LoRA, replace `--rank 8` with `--init-adapter released` or `--init-adapter runs/lightning-r8` and choose a new output directory. Continuation starts a new optimizer. This walkthrough trains LoRA only. Locally trained adapters use chain verification. The release command loads the learned scorer paired with the published LoRA.
