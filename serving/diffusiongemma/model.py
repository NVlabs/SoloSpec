# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Model identifiers and checks shared by the DiffusionGemma examples."""
import hashlib
import json

ADAPTER_SHA256 = "70b7b67d56767abd8dbed73bf9f1116c6e8f1f06df988135c96fa7a7cb5fe125"
ATTENTION_LORA = r'^model\.language_model\.layers\.[0-9]+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$'
NVFP4_SHARDS = {
    "model-00001-of-00002.safetensors": "24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554",
    "model-00002-of-00002.safetensors": "5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e",
}


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(path, expected):
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual}")


def verify_adapter(directory):
    config = json.loads((directory / "adapter_config.json").read_text())
    if (config.get("r"), config.get("lora_alpha")) != (512, 1024):
        raise ValueError("This example uses the rank-512, alpha-1024 two-pass adapter.")
    verify_file(directory / "adapter_model.safetensors", ADAPTER_SHA256)


def verify_trained_adapter(directory, model, stock):
    receipt = json.loads((directory / 'training.json').read_text())
    for name in ('adapter_model.safetensors', 'adapter_config.json'):
        verify_file(directory / name, receipt[name])
    verify_file(model / 'config.json', receipt['diffusion_config_sha256'])
    verify_file(stock / 'config.json', receipt['causal_config_sha256'])
    config = json.loads((directory / 'adapter_config.json').read_text())
    if (config['peft_type'], config['target_modules'], config['r']) != ('LORA', ATTENTION_LORA, receipt['rank']):
        raise ValueError('Expected the DiffusionGemma trainer’s text-attention LoRA configuration')


def causal_text_config(diffusion, stock):
    native = json.loads((diffusion / "config.json").read_text())
    causal = json.loads((stock / "config.json").read_text())
    if native["model_type"] != "diffusion_gemma" or causal["model_type"] != "gemma4":
        raise ValueError("Expected the DiffusionGemma 26B weights and Gemma 4 26B configuration.")
    text = causal["text_config"]
    for key in ("num_hidden_layers", "hidden_size", "num_experts", "layer_types", "vocab_size"):
        if native["text_config"][key] != text[key]:
            raise ValueError(f"Incompatible decoder configuration at {key}")
    if (text["num_hidden_layers"], text["hidden_size"], text["num_experts"]) != (30, 2816, 128):
        raise ValueError("Expected the 26B-A4B decoder.")
    return text
