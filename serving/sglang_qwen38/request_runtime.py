# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check the pinned SGLang HTTP and tokenizer code used by the public launchers."""
import hashlib


def verify_request_runtime(srt_dir, profile, setup):
    tokenizer_manager = {
        "qwen": "5d52e0411ae5e1ee22ba4390f9dbabdf4217ca02fbebe813607f0ed5365f5165",
        "gemma": "31408cafa5ac9213f4ed7ca7fc83d1fbd4d913f035a1099a4f262d86bf03ff8b",
    }
    files = {
        "entrypoints/http_server.py": "505accbf9f2c07ea2c6da78b3fd1d4b6a386dda1a659cd2d8208b5fce5234d24",
        "entrypoints/openai/serving_tokenize.py": "a2420e414adb55061e9663be099c56840c4fdf81bfaa048f27762bbd30a29a4d",
        "managers/tokenizer_manager.py": tokenizer_manager[profile],
    }
    for name, expected in files.items():
        path = srt_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Incorrect SGLang request handling in {path}. Run {setup} and relaunch.")
