#!/usr/bin/env python3
"""Tests for the structured 3-D numeric engine."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import at3d as at
import structured_engine as s3d


class TestTransforms(unittest.TestCase):
    def test_byte_shuffle_roundtrip(self):
        rng = np.random.default_rng(1)
        for elem_size in (1, 2, 4, 8):
            data = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
            shuffled = s3d.byte_shuffle(data, elem_size)
            self.assertEqual(s3d.byte_unshuffle(shuffled, elem_size), data)

    def test_bitshuffle_roundtrip(self):
        rng = np.random.default_rng(2)
        for elem_size in (1, 2, 4, 8):
            for n_elements in (1, 3, 17, 256):
                data = rng.integers(
                    0, 256, size=n_elements * elem_size, dtype=np.uint8
                ).tobytes()
                shuffled = s3d.bitshuffle(data, elem_size)
                self.assertEqual(s3d.bitunshuffle(shuffled, elem_size), data)

    def test_lorenzo_roundtrip(self):
        rng = np.random.default_rng(3)
        for dtype in (np.int16, np.int32):
            shape = (4, 5, 6)  # z,x,y
            arr = rng.integers(-1000, 1000, size=shape, dtype=dtype)
            res = s3d.lorenzo3d_forward(arr)
            self.assertIsNotNone(res)
            restored = s3d.lorenzo3d_inverse(res, shape, np.dtype(dtype))
            np.testing.assert_array_equal(arr, restored)

    def test_lorenzo_smooth_is_smaller(self):
        z, x, y = np.mgrid[0:8, 0:8, 0:8]
        arr = (x * 10 + y * 3 + z * 50).astype(np.int16)
        res = s3d.lorenzo3d_forward(arr)
        self.assertLess(np.abs(res).max(), 1000)  # linear field -> small residuals

    def test_sparse_roundtrip(self):
        rng = np.random.default_rng(4)
        shape = (4, 5, 6)
        for dtype in (np.bool_, np.uint16, np.int32):
            arr = np.zeros(shape, dtype=dtype)
            idx = rng.random(shape) < 0.15
            if dtype == np.bool_:
                arr[idx] = True
            else:
                arr[idx] = rng.integers(1, 100, size=int(idx.sum()), dtype=dtype)
            payload = s3d.sparse_encode(arr)
            restored = s3d.sparse_decode(payload, shape, np.dtype(dtype))
            np.testing.assert_array_equal(arr, restored)


class TestFileRoundtrip(unittest.TestCase):
    def test_structured_file_roundtrip(self):
        rng = np.random.default_rng(5)
        shape = (8, 8, 8)  # nx,ny,nz
        z, x, y = np.mgrid[0:shape[2], 0:shape[0], 0:shape[1]]
        arr = (x * 13 + y * 7 + z * 31).astype(np.int16)
        arr = arr + rng.integers(-2, 3, size=arr.shape, dtype=np.int16)
        raw = arr.tobytes()
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.raw")
            comp = os.path.join(td, "out.s3d")
            dec = os.path.join(td, "dec.raw")
            with open(src, "wb") as f:
                f.write(raw)
            info = s3d.compress_file(src, comp, "int16", shape)
            s3d.decompress_file(comp, dec)
            with open(dec, "rb") as f:
                self.assertEqual(f.read(), raw)
            self.assertLess(info["packed_bytes"], len(raw))

    def test_sparse_volume_roundtrip(self):
        shape = (32, 32, 32)
        arr = np.zeros(shape, dtype=np.bool_)
        arr[1:6, 2:8, 3:9] = True
        raw = arr.tobytes()
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.raw")
            comp = os.path.join(td, "out.s3d")
            dec = os.path.join(td, "dec.raw")
            with open(src, "wb") as f:
                f.write(raw)
            info = s3d.compress_file(src, comp, "bool", shape, profile="archive")
            s3d.decompress_file(comp, dec)
            with open(dec, "rb") as f:
                self.assertEqual(f.read(), raw)
            self.assertEqual(info["transform"], "SPARSE")

    def test_native_fast_and_balanced_profiles_roundtrip(self):
        shape = (16, 16, 16)
        rng = np.random.default_rng(77)
        arr = rng.normal(size=(shape[2], shape[0], shape[1])).astype(np.float32)
        raw = arr.tobytes()
        transforms = tuple(sorted(s3d.TRANSFORM_NAMES))
        codecs = (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD)
        for profile in ("fast", "balanced"):
            blob, info = s3d.compress_raw(
                raw,
                "float32",
                shape,
                transforms,
                codecs,
                profile=profile,
            )
            restored, _ = s3d.decompress_raw(blob)
            self.assertEqual(restored, raw)
            self.assertEqual(info["profile"], profile)
            self.assertEqual(info["codec"], "blosc2")

    def test_optimized_archive_profile_roundtrip(self):
        shape = (16, 16, 16)
        arr = np.arange(shape[0] * shape[1] * shape[2], dtype=np.int32).reshape(
            shape[2], shape[0], shape[1]
        )
        raw = arr.tobytes()
        blob, info = s3d.compress_raw(
            raw,
            "int32",
            shape,
            tuple(sorted(s3d.TRANSFORM_NAMES)),
            (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD),
            profile="archive",
            archive_preset=1,
        )
        restored, _ = s3d.decompress_raw(blob)
        self.assertEqual(restored, raw)
        self.assertEqual(info["profile"], "archive")


if __name__ == "__main__":
    unittest.main(verbosity=2)
