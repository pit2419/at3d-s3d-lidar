#!/usr/bin/env python3
"""Tests for full-file dedup, CDC and shared dictionary helpers."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import dedup_benchmark as dd


class TestDedup(unittest.TestCase):
    def test_duplicate_and_shifted_files(self):
        rng = np.random.default_rng(9)
        base = rng.integers(0, 256, size=80_000, dtype=np.uint8).tobytes()
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for name, data in [
                ("a.bin", base),
                ("b.bin", base),
                ("c.bin", b"prefix" * 100 + base + b"suffix" * 100),
            ]:
                p = os.path.join(td, name)
                with open(p, "wb") as f:
                    f.write(data)
                paths.append(p)
            ff = dd.full_file_dedup(paths)
            self.assertEqual(ff["duplicate_files"], 1)
            self.assertEqual(ff["duplicate_bytes"], len(base))
            cdc, chunks, _manifest = dd.cdc_dedup(paths)
            self.assertTrue(cdc["reconstruction_ok"])
            self.assertGreater(cdc["duplicate_bytes"], 40_000)
            self.assertLess(cdc["unique_bytes"], cdc["raw_bytes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
