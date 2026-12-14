# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check request admission with the pinned two-pass SGLang runtime on PYTHONPATH."""

import asyncio
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("sglang"), "requires the pinned two-pass SGLang runtime")
class TwoPassControlsTest(unittest.TestCase):
    def setUp(self):
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.sampling.sampling_params import SamplingParams

        self.request = GenerateReqInput
        self.vocab_size = 248320
        self.config = SimpleNamespace(architectures=["Qwen3_5ForConditionalGeneration"])
        self.manager = SimpleNamespace(
            server_args=SimpleNamespace(dllm_algorithm="LinearSpec"),
            model_config=SimpleNamespace(vocab_size=self.vocab_size, hf_config=self.config),
            preferred_sampling_params=None,
            sampling_params_class=SamplingParams,
        )
        self.validate = TokenizerManager.validate_solospec_sampling.__get__(self.manager)
        self.generate = TokenizerManager.generate_request.__get__(self.manager)
        bridge = patch.dict("os.environ", {"SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_BRIDGE": "1"})
        bridge.start()
        self.addCleanup(bridge.stop)

    def test_supported_sampling_and_greedy_normalization(self):
        for fields in (
            None, {}, {"top_k": None, "min_p": None}, {"top_k": -1}, {"top_k": 1},
            {"top_k": 64, "top_p": 0.95, "min_p": 0},
            {"top_k": self.vocab_size}, {"top_k": self.vocab_size + 1}, {"top_k": 2**30},
            {"top_k": 65, "temperature": 0}, {"top_k": 65, "temperature": 0.5e-6},
        ):
            with self.subTest(fields=fields):
                self.validate(self.request(text="hello", sampling_params=fields))

    def test_rejected_bounds_and_unsupported_filter(self):
        for fields, control in (
            ({"top_k": 65}, "top_k"), ({"top_k": self.vocab_size - 1}, "top_k"),
            ({"top_k": 65, "temperature": 1e-6}, "top_k"), ({"top_k": 2**31}, "top_k"),
            ({"min_p": 0.001}, "min_p"), ({"min_p": 1}, "min_p"), ({"min_p": 0.5, "temperature": 0}, "min_p"),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, control):
                self.validate(self.request(text="hello", sampling_params=fields))

    def test_every_batch_entry_uses_its_effective_defaults(self):
        self.manager.preferred_sampling_params = {"top_k": 65, "min_p": 0.5}
        allowed = {"top_k": None, "min_p": 0}
        self.validate(self.request(text=["a", "b"], sampling_params=[allowed, allowed]))
        for entry, control in (({"min_p": None}, "top_k"), ({"temperature": 0}, "min_p")):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, control):
                self.validate(self.request(text=["a", "b"], sampling_params=[allowed, entry]))

    def test_batch_rejected_before_normalization_or_dispatch(self):
        self.manager.auto_create_handle_loop = Mock()
        self.manager.validate_solospec_sampling = self.validate
        obj = self.request(text=["a", "b"], sampling_params=[{"top_k": 20}, {"top_k": 65}])
        with patch.object(obj, "normalize_batch_and_arguments") as normalize:
            with self.assertRaisesRegex(ValueError, "top_k"):
                asyncio.run(self.generate(obj).__anext__())
            normalize.assert_not_called()

    def test_other_algorithms_models_and_sampling_paths(self):
        obj = self.request(text="hello", sampling_params={"top_k": 65, "min_p": 0.5})
        for algorithm in (None, "GemmaSelfSpec"):
            self.manager.server_args.dllm_algorithm = algorithm
            self.validate(obj)
        self.manager.server_args.dllm_algorithm = "LinearSpec"
        with patch.dict("os.environ", {"SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_BRIDGE": "0"}):
            self.validate(obj)
        self.config.architectures = ["NemotronHForCausalLM"]
        self.validate(obj)


if __name__ == "__main__":
    unittest.main()
