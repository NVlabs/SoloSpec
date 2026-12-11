# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""GB200 (HSG, lmsysorg/sglang arm64 image + overlay venv) startup hooks for the RTX Qwen runtime trees.
Replaces dllm-selfspeculation/scripts/runtime_overrides/sitecustomize.py in the GB200 path mirror (same role as the GB300
box-2 qwen_ws/gb300_overrides/sitecustomize.py, which this file follows):
1. RTX hook kept verbatim: SGLANG_FLASHINFER_LOAD_EXISTING_JIT=1 loads a built FlashInfer JIT library without a Ninja
   freshness rebuild.
2. Hide the prebuilt FlashInfer packages (flashinfer-jit-cache / flashinfer-cubin of the overlay venv or the image) from
   the trees' bundled flashinfer_0615 (version 0.6.15): its env.py picks AOT / cubin dirs with importlib.util.find_spec
   and would load 0.6.17 / 0.6.15.post1 binaries into 0.6.15 code. Hidden, it JIT-compiles every kernel for sm_100a
   from its own (patched mamba / GDN) sources into the per-runtime cache dirs the launchers set (first start slow, cached).
3. sgl_kernel API gap: the trees were written against sglang-kernel 0.4.4 (RTX venv); the image has 0.4.6.post1, which no
   longer exports the QoQ / QServe W4A8 GEMMs (imported at module level by layers/quantization/qoq.py) nor bmm_fp8 /
   flash_mla_* (DeepSeek MLA modules imported during MTP draft graph setup). Those names get stubs that raise if called
   (no Qwen path uses them) - the GB300 import-probe list."""
import importlib.util
import os
import sys


def _load_existing_flashinfer_jit() -> None:
    if os.environ.get("SGLANG_FLASHINFER_LOAD_EXISTING_JIT", "0") != "1":
        return
    try:
        from flashinfer.jit.core import JitSpec
    except Exception:
        return
    if getattr(JitSpec, "_sglang_load_existing_installed", False):
        return
    original = JitSpec.build_and_load

    def build_and_load_existing(self):
        if self.jit_library_path.is_file():
            return self.load(self.jit_library_path)
        return original(self)

    JitSpec.build_and_load = build_and_load_existing
    JitSpec._sglang_load_existing_installed = True
    sys.stderr.write("sitecustomize (gb200): loading existing FlashInfer JIT libraries without a Ninja freshness rebuild\n")


_HIDDEN = {"flashinfer_jit_cache", "flashinfer_cubin"}
_orig_find_spec = importlib.util.find_spec


def _find_spec(name, package=None):
    if name in _HIDDEN:
        return None
    return _orig_find_spec(name, package)


importlib.util.find_spec = _find_spec
_load_existing_flashinfer_jit()

_SGL_KERNEL_STUBS = ("qserve_w4a8_per_chn_gemm", "qserve_w4a8_per_group_gemm", "bmm_fp8", "flash_mla_decode",
                     "flash_mla_get_workspace_size")


class _SglKernelStubFinder:
    """After sgl_kernel is imported, add raising stubs for the names in _SGL_KERNEL_STUBS that it lacks."""

    def find_spec(self, name, path=None, target=None):
        if name != "sgl_kernel":
            return None
        sys.meta_path.remove(self)
        try:
            spec = _orig_find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            for n in _SGL_KERNEL_STUBS:
                if not hasattr(module, n):
                    def _missing(*args, _n=n, **kwargs):
                        raise RuntimeError(f"sgl_kernel.{_n} is not in the GB200 image's sglang-kernel build (GB200 stub)")
                    setattr(module, n, _missing)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _SglKernelStubFinder())
