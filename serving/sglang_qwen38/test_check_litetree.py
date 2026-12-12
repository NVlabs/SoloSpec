# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exercise the request/route join without starting a server."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_litetree import check_rounds


class RouteCheckTest(unittest.TestCase):
    def check(self, records):
        with TemporaryDirectory() as work:
            stats = Path(work, "stats.jsonl")
            stats.write_text("".join(json.dumps(row) + "\n" for row in records))
            return check_rounds(stats, 0, "request-A", {"meta_info": {"spec_verify_ct": 2}}, [3, 1])

    def setUp(self):
        source = "file:/reader/litetree_provider.py"
        self.first = {"request_id": "request-A", "tree_lattice": source, "tokens": 3}
        self.last = {"request_id": "request-A", "tree_lattice": source, "tokens": 2}

    def test_complete_request_with_clipped_final_block(self):
        other = dict(self.first, request_id="request-B")
        self.assertEqual(self.check([self.first, other, self.last]), 2)

    def test_missing_route_record(self):
        with self.assertRaisesRegex(ValueError, "found 1 route records"):
            self.check([self.first])

    def test_fallback_in_a_count_matched_trace(self):
        with self.assertRaisesRegex(ValueError, "did not supply block 2"):
            self.check([self.first, dict(self.last, tree_lattice="stock_eager")])


if __name__ == "__main__":
    unittest.main()
