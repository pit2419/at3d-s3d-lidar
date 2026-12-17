#!/usr/bin/env python3
"""Tests for the public S3D API and the independent format decoder."""

from __future__ import annotations

import unittest
import zlib
import os
import tempfile

import numpy as np

import at3d as at
import s3d
import s3d_independent
import structured_engine as s3d_engine
import structured_stream


class TestPublicAPI(unittest.TestCase):
    def test_public_modes_and_independent_decoder(self):
        rng = np.random.default_rng(501)
        arr = rng.normal(size=(4, 4, 4)).astype(np.float32)
        for mode in ("fast", "balanced", "archive", "archive_max"):
            blob = s3d.compress(arr, mode=mode, archive_preset=1)
            self.assertEqual(s3d.decompress(blob), arr.tobytes())
            raw, info = s3d_independent.decode(blob)
            self.assertEqual(raw, arr.tobytes())
            self.assertEqual(info["dtype"], "float32")

    def test_independent_decoder_all_transform_and_codec_family(self):
        nx, ny, nz = 5, 6, 7
        arr = np.zeros((nz, nx, ny), dtype=np.int16)
        arr[0, 0, 0] = 7
        arr[3, 4, 5] = -9
        raw = arr.tobytes()
        transforms = tuple(sorted(s3d_engine.TRANSFORM_NAMES))
        codecs = (
            at.CODEC_STORE,
            at.CODEC_ZLIB,
            at.CODEC_LZMA,
            at.CODEC_BZ2,
            at.CODEC_LZMA_X86,
            at.CODEC_ZSTD,
            at.CODEC_BLOSC2,
        )
        for transform in transforms:
            transformed = s3d_engine.apply_transform(
                arr.reshape(nz, nx, ny), transform
            )
            if transformed is None:
                continue
            for codec in codecs:
                payload = at.encode_payload(transformed, codec)
                blob = s3d_engine.HEADER_STRUCT.pack(
                    s3d_engine.MAGIC,
                    s3d_engine.VERSION,
                    s3d_engine.DTYPES["int16"][0],
                    transform,
                    codec,
                    nx,
                    ny,
                    nz,
                    len(raw),
                    len(payload),
                    zlib.crc32(raw) & 0xFFFFFFFF,
                )
                blob += payload
                decoded, info = s3d_independent.decode(blob)
                self.assertEqual(decoded, raw)
                self.assertEqual(info["transform"], transform)
                self.assertEqual(info["codec"], codec)

    @unittest.skipUnless(at.seven_zip_available(), "7zr is not installed")
    def test_independent_decoder_7z_codec(self):
        raw = bytes((i * 37) & 0xFF for i in range(4 * 4 * 10))
        blob, _ = s3d_engine.compress_raw(
            raw,
            "uint8",
            (4, 4, 10),
            (0,),
            (at.CODEC_7Z_LZMA2,),
            selection="full",
            profile="archive_max",
        )
        decoded, _ = s3d_independent.decode(blob)
        self.assertEqual(decoded, raw)

    def test_independent_decoder_chunked_stream(self):
        rng = np.random.default_rng(503)
        arr = rng.normal(size=(8, 8, 17)).astype(np.float32)
        raw = arr.tobytes()
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.raw")
            out = os.path.join(td, "out.s3s")
            with open(src, "wb") as f:
                f.write(raw)
            structured_stream.compress_stream(
                src, out, "float32", (8, 8, 17), chunk_z=8, profile="fast"
            )
            with open(out, "rb") as f:
                blob = f.read()
        decoded, info = s3d_independent.decode_stream(blob)
        self.assertEqual(decoded, raw)
        self.assertEqual(info["chunks"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
