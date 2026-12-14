# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check the pinned SGLang request and sampling code used by the public launchers."""
import hashlib


def verify_request_runtime(srt_dir, profile, setup):
    tokenizer_manager = {
        "qwen-two-pass": "458d09e9c4172eea4f66c67412f7f72a49c980fb46e65d64c37716758e2bee59",
        "qwen-one-pass": "2a919a729573967c3f12a085a1b5b221ce237782f7e4db5cec23304e32d2ff2b",
        "gemma": "2d6cf1bd9493f859ed6579c71d6d9c02210fa1ab7750bf0d0f6edb72ecae84a3",
    }
    files = {
        "entrypoints/http_server.py": "505accbf9f2c07ea2c6da78b3fd1d4b6a386dda1a659cd2d8208b5fce5234d24",
        "entrypoints/openai/serving_tokenize.py": "a2420e414adb55061e9663be099c56840c4fdf81bfaa048f27762bbd30a29a4d",
        "managers/tokenizer_manager.py": tokenizer_manager[profile],
    }
    if profile == "qwen-two-pass":
        files.update({
            "entrypoints/anthropic/serving.py": "1371e2109c23428080ebd1bb4d17fca1a082bce6210bbd543747baa7f3ca8caf",
            "entrypoints/ollama/serving.py": "a8aedb1502a7c7971c881c6ac4ddd831ebc0ff16520931af2237eb53722ac40b",
            "entrypoints/openai/serving_responses.py": "9deb0e91fc22dd9089e963826587ee4e843ab117a4c0de0863a1b250f8264554",
            "dllm/algorithm/linear_spec.py": "e8cb392fa8fc86ea0fcaaea1de957c79abf8ab709ba306da62af8da20f07e8f3",
            "layers/hedge_accept.py": "a235635f7f9a73aa5c7ffd4bc9437f2f76816998ef5d4279887a4ec365e29e7c",
        })
    for name, expected in files.items():
        path = srt_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Incorrect SGLang runtime file at {path}. Run {setup} and relaunch.")
