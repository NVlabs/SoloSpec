#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Build the SoloSpec SGLang runtime for SoloSpec:
#   upstream SGLang at commit fec613184480bd6fc5bfc9967bfb24a6125f684c + patches/sglang-solospec.patch
#   FlashInfer 0.6.15 (python package from PyPI) + patches/flashinfer-0.6.15-solospec.patch
# usage: bash setup.sh [--litetree|--diffusiongemma] [DEST]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROFILE=
EXTRA_PATCHES=()
case ${1:-} in
  --litetree)
    PROFILE=LiteTree
    EXTRA_PATCHES=("$HERE/patches/sglang-litetree.patch" "$HERE/../diffusiongemma/sglang-block-stop.patch")
    shift ;;
  --diffusiongemma)
    PROFILE=DiffusionGemma
    EXTRA_PATCHES=(
      "$HERE/../diffusiongemma/sglang-block-stop.patch"
      "$HERE/../diffusiongemma/sglang-gemma-window.patch"
      "$HERE/../diffusiongemma/sglang-tree-sampling.patch"
    )
    shift ;;
esac
if [[ $# -gt 1 || ${1:-} == -* ]]; then
  echo "Usage: bash setup.sh [--litetree|--diffusiongemma] [DEST]" >&2
  exit 2
fi
DEST=$(mkdir -p "${1:-solospec_sglang}" && cd "${1:-solospec_sglang}" && pwd)
BASE=fec613184480bd6fc5bfc9967bfb24a6125f684c
PYTHON=${PYTHON:-python3}
SGLANG_SRC="$DEST/sglang"
BASE_PATCH="$HERE/patches/sglang-solospec.patch"

# Serialize setup against other installers using this destination. The shell holds the descriptor.
exec 9>>"$DEST/.solospec-setup.lock"
"$PYTHON" -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'

checkout_sglang() {
  git -C "$1" fetch -q --depth 1 https://github.com/sgl-project/sglang.git "$BASE"
  git -C "$1" checkout -q --detach FETCH_HEAD
  git -C "$1" apply --whitespace=nowarn "$BASE_PATCH"
}

if [[ ! -e "$SGLANG_SRC" && ! -L "$SGLANG_SRC" ]] ||
   [[ -d "$SGLANG_SRC" && ! -L "$SGLANG_SRC" && -z $(ls -A "$SGLANG_SRC") ]]; then
  (
    stage=$(mktemp -d "$DEST/.sglang.XXXXXX")
    trap 'rm -rf "$stage"' EXIT
    git init -q "$stage/checkout"
    checkout_sglang "$stage/checkout"
    if [[ -n $PROFILE ]]; then
      git -C "$stage/checkout" apply --whitespace=nowarn "${EXTRA_PATCHES[@]}"
    fi
    "$PYTHON" -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$stage/checkout" "$SGLANG_SRC"
  )
  echo "Prepared SGLang $BASE -> $SGLANG_SRC"
elif [[ ! -e "$SGLANG_SRC/.git" ||
        $(git -C "$SGLANG_SRC" rev-parse --show-toplevel 2>/dev/null) != "$(cd "$SGLANG_SRC" && pwd -P)" ]]; then
  echo "SGLang destination contains existing files. Use a fresh destination." >&2
  exit 1
elif ! git -C "$SGLANG_SRC" rev-parse --verify --quiet HEAD >/dev/null; then
  # Earlier installers created .git before their fetch. Resume an empty checkout only.
  if [[ ! -d "$SGLANG_SRC/.git" || -n $(git -C "$SGLANG_SRC" for-each-ref) ||
        -n $(git -C "$SGLANG_SRC" status --porcelain --untracked-files=all --ignored) ]]; then
    echo "SGLang destination contains existing files or Git refs. Use a fresh destination." >&2
    exit 1
  fi
  checkout_sglang "$SGLANG_SRC"
fi

if [[ -n $PROFILE ]]; then
  if [[ $(git -C "$SGLANG_SRC" rev-parse HEAD) != "$BASE" ]]; then
    echo "$PROFILE requires SGLang at $BASE. Use a fresh destination." >&2
    exit 1
  fi
  # Upgrade only a recognized start tree. Leave existing edits and the user's index intact.
  (
    CHECK_DIR=$(mktemp -d "$DEST/.check-sglang.XXXXXX")
    trap 'rm -rf "$CHECK_DIR"' EXIT
    export GIT_INDEX_FILE="$CHECK_DIR/index"
    cd "$SGLANG_SRC"
    matches_index() {
      git update-index --refresh >/dev/null && git diff-files --quiet
    }
    git read-tree "$BASE"
    start=
    for patch in "$BASE_PATCH" "${EXTRA_PATCHES[@]}"; do
      if matches_index; then start=$(git write-tree); fi
      git apply --cached --whitespace=nowarn "$patch"
    done
    if ! matches_index; then
      if [[ -z $start ]]; then
        echo "SGLang contains local changes. Use a fresh destination." >&2
        exit 1
      fi
      git diff --cached --binary "$start" > "$CHECK_DIR/combined.patch"
      git apply --whitespace=nowarn "$CHECK_DIR/combined.patch"
    fi
    if ! matches_index; then
      echo "SGLang differs from the documented $PROFILE build. Use a fresh destination." >&2
      exit 1
    fi
    echo "Verified SoloSpec $PROFILE SGLang tree $(git write-tree)"
  )
fi

FLASHINFER="$DEST/flashinfer_0615"
FLASH_PATCH="$HERE/patches/flashinfer-0.6.15-solospec.patch"
if [[ ! -d "$FLASHINFER" ]]; then
  (
    work=$(mktemp -d "$DEST/.flashinfer.XXXXXX")
    trap 'rm -rf "$work"' EXIT
    "$PYTHON" -m pip download -q --only-binary=:all: --no-deps flashinfer_python==0.6.15 -d "$work"
    "$PYTHON" -m zipfile -e "$work"/flashinfer_python-0.6.15-*.whl "$work/package"
    patch -s -d "$work/package" -p1 < "$FLASH_PATCH"
    # Publish the directory only after extraction and patching both complete.
    "$PYTHON" - "$work/package" "$FLASHINFER" <<'PYTHON'
import errno
import os
import sys

try:
    os.rename(sys.argv[1], sys.argv[2])
except OSError as error:
    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
        raise
PYTHON
  )
fi
if ! patch --dry-run -s -f -R -d "$FLASHINFER" -p1 < "$FLASH_PATCH" > /dev/null 2>&1; then
  echo "FlashInfer differs from the documented build. Use a fresh destination." >&2
  exit 1
fi
echo "Verified FlashInfer 0.6.15 + SoloSpec patch -> $FLASHINFER"
echo "export SGLANG=$DEST/sglang FLASHINFER_DIR=$DEST/flashinfer_0615"
