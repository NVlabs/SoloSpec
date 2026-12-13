# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("PIL"), "GIF rendering requires Pillow")
class GreedyReplayTest(unittest.TestCase):
    def test_status_counts_prefill_and_terminal_steps_from_the_trace(self):
        from solospec.terminal_gif import lane_status

        events = [{"time": 0.1, "ids": [3]}, {"time": 0.5, "ids": [5]}]
        run = {"ar": events, "blocks": events, "ar_end": 1.0, "spec_end": 2.0, "ar_terminal_id": 6}
        self.assertEqual(lane_status(run, "ar", events, 0.5), "2 tokens in 2 steps, 0.5 s, 4.0 tok/s")
        self.assertEqual(lane_status(run, "ar", events, 2.0), "2 tokens in 3 steps, 1.0 s, 2.0 tok/s")
        self.assertEqual(lane_status(run, "blocks", events, 2.0), "2 tokens in 2 blocks (1.0 per block), 2.0 s, 1.0 tok/s")
        tree = [dict(events[0], prefill=True), events[1], {"time": 1.5, "ids": []}]
        run["blocks"] = tree
        self.assertEqual(lane_status(run, "blocks", tree, 2.0), "2 tokens in 2 blocks (0.5 per block), 2.0 s, 1.0 tok/s")

    def test_older_trace_uses_last_arrivals_and_handles_an_empty_lane(self):
        from solospec.terminal_gif import lane_status

        event = {"time": 0.5, "ids": [3]}
        run = {"ar": [event], "blocks": [event], "ar_terminal_id": 6}
        self.assertEqual(lane_status(run, "ar", [event], 1.0), "1 token in 1 visible step, 0.5 s, 2.0 tok/s")
        self.assertEqual(lane_status(run, "blocks", [event], 1.0), "1 token in 1 block (1.0 per block), 0.5 s, 2.0 tok/s")
        run["ar_end"] = 1.0
        del run["ar_terminal_id"]
        self.assertEqual(lane_status(run, "ar", [event], 1.0), "1 token in 1 visible step, 1.0 s, 1.0 tok/s")
        run["blocks"] = []
        self.assertEqual(lane_status(run, "blocks", [], 1.0), "0 tokens in 0 blocks, timing unavailable")

    def test_empty_trace_renders_with_and_without_measured_stop_times(self):
        from PIL import Image, ImageFont
        from solospec.terminal_gif import lane_status, render

        run = {"prompt": "test", "ar": [], "blocks": [], "matches": True, "ar_terminal_id": 6, "verifier_terminal_id": 6}
        with tempfile.TemporaryDirectory() as work:
            for ends in ({}, {"ar_end": 0.2, "spec_end": 0.4}):
                trace = dict(run, **ends)
                path = Path(work) / "empty.gif"
                render(trace, path, ImageFont.load_default())
                with Image.open(path) as gif:
                    self.assertEqual(gif.size, (1344, 648))
                    self.assertEqual(gif.n_frames, 3 if ends else 1)
                expected = ("0 tokens in 1 step, 0.2 s, 0.0 tok/s" if ends else
                            "0 tokens in 0 visible steps, timing unavailable")
                self.assertEqual(lane_status(trace, "ar", [], 1.0), expected)


if __name__ == "__main__":
    unittest.main()
