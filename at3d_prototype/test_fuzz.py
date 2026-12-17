#!/usr/bin/env python3
"""Deterministic mutation fuzz tests for AT3D, S3D and LiDAR containers."""

from __future__ import annotations

import os
import random
import tempfile
import unittest

import numpy as np

import at3d as at
import lidar_engine as le
import structured_engine as s3d


def mutate(blob: bytes, rng: random.Random) -> bytes:
    b = bytearray(blob)
    mode = rng.randrange(3)
    if mode == 0 and b:
        pos = rng.randrange(len(b))
        b[pos] ^= 1 << rng.randrange(8)
    elif mode == 1 and b:
        pos = rng.randrange(len(b))
        b[pos] = rng.randrange(256)
    elif len(b) > 1:
        del b[rng.randrange(1, len(b)):]
    return bytes(b)


class TestFuzz(unittest.TestCase):
    def test_at3d_fuzz(self):
        rng = random.Random(301)
        data = bytes(rng.randrange(256) for _ in range(4000))
        cfg = at.Config(unit=at.UNIT_BYTE, shape=(8, 8, 8))
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            comp = os.path.join(td, "out.at3d")
            bad = os.path.join(td, "bad.at3d")
            dec = os.path.join(td, "dec.bin")
            with open(src, "wb") as f:
                f.write(data)
            at.compress_file(src, comp, cfg)
            with open(comp, "rb") as f:
                blob = f.read()
            for _ in range(100):
                mutated = mutate(blob, rng)
                with open(bad, "wb") as f:
                    f.write(mutated)
                try:
                    at.decompress_file(bad, dec)
                except Exception:
                    continue
                with open(dec, "rb") as f:
                    self.assertEqual(f.read(), data)

    def test_s3d_fuzz(self):
        rng = random.Random(302)
        arr = np.frombuffer(
            bytes(rng.randrange(256) for _ in range(8 * 8 * 8 * 4)), dtype=np.float32
        ).reshape(8, 8, 8)
        raw = arr.tobytes()
        blob, _ = s3d.compress_raw(
            raw,
            "float32",
            (8, 8, 8),
            tuple(sorted(s3d.TRANSFORM_NAMES)),
            (at.CODEC_ZLIB, at.CODEC_LZMA),
            selection="fast",
        )
        for _ in range(100):
            mutated = mutate(blob, rng)
            try:
                restored, _ = s3d.decompress_raw(mutated)
            except Exception:
                continue
            self.assertEqual(restored, raw)

    def test_lidar_fuzz(self):
        rng = random.Random(303)
        points = np.empty((1000, 4), dtype=np.float32)
        for i in range(1000):
            points[i] = [rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-5, 5), rng.random()]
        raw = points.tobytes()
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            comp = os.path.join(td, "out.ldr")
            bad = os.path.join(td, "bad.ldr")
            dec = os.path.join(td, "dec.bin")
            with open(src, "wb") as f:
                f.write(raw)
            le.compress_file(src, comp)
            with open(comp, "rb") as f:
                blob = f.read()
            # Fuzz the field payloads/headers after the fixed container header.
            prefix = le.HEADER.size
            for _ in range(100):
                mutated = bytearray(blob)
                start = prefix if len(blob) > prefix + 1 else 0
                pos = rng.randrange(start, len(mutated))
                if rng.randrange(2):
                    mutated[pos] ^= 1 << rng.randrange(8)
                else:
                    mutated[pos] = rng.randrange(256)
                if rng.randrange(3) == 0:
                    mutated = mutated[: rng.randrange(1, len(mutated))]
                with open(bad, "wb") as f:
                    f.write(mutated)
                try:
                    le.decompress_file(bad, dec)
                except Exception:
                    continue
                with open(dec, "rb") as f:
                    self.assertEqual(f.read(), raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
