# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Resolve a single local PEFT adapter from a directory or an immutable Hub snapshot."""

from pathlib import Path

from huggingface_hub import constants, snapshot_download


from . import ADAPTER_ID, LITETREE_REVISION


def resolve_adapter(source, revision=None):
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    if path.is_absolute() or str(source).startswith(("./", "../", "~")):
        raise FileNotFoundError(f"Adapter directory does not exist: {path}")
    # Older PEFT releases pass retired arguments to the Hub client when loading an ID directly.
    if revision is None and str(source) == ADAPTER_ID:
        revision = LITETREE_REVISION
    return Path(snapshot_download(str(source), revision=revision, local_files_only=constants.HF_HUB_OFFLINE,
                                  allow_patterns=["adapter_config.json", "adapter_model*"]))
