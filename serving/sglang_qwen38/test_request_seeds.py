# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exercise request admission with the pinned Qwen SGLang runtime on PYTHONPATH."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("sglang"), "requires the pinned Qwen SGLang runtime")
class RequestSeedTest(unittest.TestCase):
    def setUp(self):
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.sampling.sampling_params import SamplingParams

        self.request_type = TokenizedGenerateReqInput
        self.params = SamplingParams
        self.assign = TokenizerManager._assign_dllm_sampling_seed
        self.manager = SimpleNamespace(server_args=SimpleNamespace(dllm_algorithm="LinearSpec"))

    def request(self, params):
        req = Mock(spec=self.request_type)
        req.sampling_params = params
        return req

    def test_parallel_completions_get_independent_stable_seeds(self):
        shared = self.params(top_k=20)
        first, second = self.request(shared), self.request(shared)
        with patch("sglang.srt.managers.tokenizer_manager.secrets.randbits", side_effect=[13, 29]) as random_seed:
            for req in (first, first, second, second):
                self.assign(self.manager, req)
            self.assertEqual(random_seed.call_count, 2)
        self.assertEqual(first.sampling_params.sampling_seed, 13)
        self.assertEqual(second.sampling_params.sampling_seed, 29)
        self.assertIsNone(shared.sampling_seed)

    def test_disabling_deterministic_batch_tensors_preserves_request_seeding(self):
        with patch.dict("os.environ", {"SGLANG_DLLM_DETERMINISTIC_SAMPLING": "0"}):
            req = self.request(self.params(temperature=0.8))
            self.assign(self.manager, req)
            self.assertIsInstance(req.sampling_params.sampling_seed, int)
            self.assertLess(req.sampling_params.sampling_seed, 1 << 63)

    def test_explicit_seeds_greedy_and_ordinary_ar(self):
        for seed in (0, 42, 1234):
            params = self.params(top_k=20, sampling_seed=seed)
            req = self.request(params)
            self.assign(self.manager, req)
            self.assertIs(req.sampling_params, params)
            self.assertEqual(req.sampling_params.sampling_seed, seed)
        for mode, temperature in [("LinearSpec", 0.0), (None, 1.0)]:
            self.manager.server_args.dllm_algorithm = mode
            params = self.params(temperature=temperature)
            req = self.request(params)
            self.assign(self.manager, req)
            self.assertIs(req.sampling_params, params)
            self.assertIsNone(req.sampling_params.sampling_seed)


if __name__ == "__main__":
    unittest.main()
