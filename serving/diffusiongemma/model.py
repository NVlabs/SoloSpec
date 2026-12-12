# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Model identifiers and checks shared by the DiffusionGemma examples."""
import hashlib
import json

ADAPTER_SHA256 = "70b7b67d56767abd8dbed73bf9f1116c6e8f1f06df988135c96fa7a7cb5fe125"


def verify_file(path, expected):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual}")


def verify_adapter(directory):
    config = json.loads((directory / "adapter_config.json").read_text())
    if (config.get("r"), config.get("lora_alpha")) != (512, 1024):
        raise ValueError("This example uses the rank-512, alpha-1024 two-pass adapter.")
    verify_file(directory / "adapter_model.safetensors", ADAPTER_SHA256)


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
