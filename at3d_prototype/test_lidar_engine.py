#!/usr/bin/env python3
"""Tests for the LiDAR-specific container and special float bit patterns."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import lidar_engine as le


class TestLidarEngine(unittest.TestCase):
    def test_special_float_bits_roundtrip(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(2000, 4)).astype(np.float32)
        # Special IEEE patterns must survive bit-exactly.
        specials = np.array(
            [
                [0.0, -0.0, np.nan, np.inf],
                [-np.inf, 1e-38, -1e-38, 3.4e38],
                [np.nan, 0.0, np.inf, -0.0],
            ],
            dtype=np.float32,
        )
        a = np.vstack([a, specials])
        raw = a.tobytes()
        for profile in ("fast", "balanced", "archive"):
            with tempfile.TemporaryDirectory() as td:
                src = os.path.join(td, "in.bin")
                comp = os.path.join(td, "out.ldr")
                dec = os.path.join(td, "dec.bin")
                with open(src, "wb") as f:
                    f.write(raw)
                info = le.compress_file(src, comp, profile=profile)
                le.decompress_file(comp, dec)
                with open(dec, "rb") as f:
                    self.assertEqual(f.read(), raw)
                if profile != "fast":
                    self.assertLess(info["packed_bytes"], len(raw))

    def test_truncated_container_is_rejected(self):
        rng = np.random.default_rng(8)
        raw = rng.normal(size=(1000, 4)).astype(np.float32).tobytes()
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            comp = os.path.join(td, "out.ldr")
            dec = os.path.join(td, "dec.bin")
            with open(src, "wb") as f:
                f.write(raw)
            le.compress_file(src, comp)
            with open(comp, "rb") as f:
                blob = f.read()
            bad = os.path.join(td, "bad.ldr")
            with open(bad, "wb") as f:
                f.write(blob[:-10])
            with self.assertRaises(Exception):
                le.decompress_file(bad, dec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
