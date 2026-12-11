#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Build the SoloSpec SGLang runtime for Qwen3.8-27B:
#   upstream SGLang at commit fec613184480bd6fc5bfc9967bfb24a6125f684c + patches/sglang-solospec.patch
#   FlashInfer 0.6.15 (python package from PyPI) + patches/flashinfer-0.6.15-solospec.patch
# usage: bash setup.sh [DEST]      (default DEST=./solospec_sglang; creates DEST/sglang and DEST/flashinfer_0615)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEST=$(mkdir -p "${1:-solospec_sglang}" && cd "${1:-solospec_sglang}" && pwd)
BASE=fec613184480bd6fc5bfc9967bfb24a6125f684c
PYTHON=${PYTHON:-python3}

if [ ! -d "$DEST/sglang/.git" ]; then
  git init -q "$DEST/sglang"
  git -C "$DEST/sglang" fetch -q --depth 1 https://github.com/sgl-project/sglang.git "$BASE"
  git -C "$DEST/sglang" checkout -q FETCH_HEAD
  git -C "$DEST/sglang" apply --whitespace=nowarn "$HERE/patches/sglang-solospec.patch"
  echo "SGLang $BASE + SoloSpec patch -> $DEST/sglang"
fi

if [ ! -d "$DEST/flashinfer_0615/flashinfer" ]; then
  W=$(mktemp -d)
  "$PYTHON" -m pip download -q --no-deps flashinfer_python==0.6.15 -d "$W"
  mkdir -p "$DEST/flashinfer_0615"
  "$PYTHON" -m zipfile -e "$W"/flashinfer_python-0.6.15-*.whl "$DEST/flashinfer_0615"
  patch -s -d "$DEST/flashinfer_0615" -p1 < "$HERE/patches/flashinfer-0.6.15-solospec.patch"
  rm -rf "$W"
  echo "FlashInfer 0.6.15 + SoloSpec patch -> $DEST/flashinfer_0615"
fi
echo "export SGLANG=$DEST/sglang FLASHINFER_DIR=$DEST/flashinfer_0615"
