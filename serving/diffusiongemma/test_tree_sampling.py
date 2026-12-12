# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exercise each host-tree sampling path with an independent request generator."""
import unittest

import torch
from sglang.srt.dllm.algorithm.linear_spec import _sample_verify_rows


class TreeSamplingTest(unittest.TestCase):
    def test_rng_is_owned_by_the_request(self):
        for vocab, top_k, top_p in [(512, 20, 0.95), (64, 0, 1.0), (512, 0, 0.4), (512, 0, 0.95)]:
            with self.subTest(vocab=vocab, top_k=top_k, top_p=top_p):
                # With uniform logits the 256-token slice covers top_p=0.4 and falls back for 0.95.
                logits = torch.zeros((32, vocab), device='cuda')
                def sample(seed):
                    rng = torch.Generator(device='cuda').manual_seed(seed)
                    return _sample_verify_rows(logits, 1.0, top_p, top_k, generator=rng)

                first = sample(1234)
                torch.rand(8192, device='cuda')
                self.assertEqual(first, sample(1234))
                self.assertNotEqual(first, sample(4321))


if __name__ == '__main__':
    unittest.main()
