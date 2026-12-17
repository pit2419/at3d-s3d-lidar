#!/usr/bin/env python3
"""Serialization endianness checks for the three core containers.

The repository cannot execute on a big-endian host in this environment, so
these tests pin down the on-disk contract: headers are explicit little-endian
structs, multi-byte core arrays use explicit little-endian dtypes, and float
field bytes round-trip independently of native dtype interpretation.
"""

from __future__ import annotations

import os
import struct
import tempfile
import unittest

import numpy as np

import at3d as at
import lidar_engine as le
import structured_engine as s3d


class TestEndianness(unittest.TestCase):
    def test_dtype_declarations_are_little_endian(self):
        self.assertEqual(s3d.DTYPES["float32"][1].str, "<f4")
        self.assertEqual(s3d.DTYPES["int32"][1].str, "<i4")
        self.assertEqual(s3d.DTYPES["float64"][1].str, "<f8")
        self.assertEqual(s3d.LORENZO_RESIDUAL_DTYPE[4].str, "<i8")
        a = np.arange(64, dtype=np.int32).reshape(4, 4, 4) * 100
        residual = s3d.lorenzo3d_forward(a)
        self.assertEqual(residual.dtype.str, "<i8")

    def test_at3d_header_is_little_endian(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            out = os.path.join(td, "out.at3d")
            with open(src, "wb") as f:
                f.write(bytes(range(256)) * 2)
            at.compress_file(
                src,
                out,
                at.Config(unit=at.UNIT_BYTE, shape=(8, 8, 8), cube_size=8),
                enable_whole=False,
            )
            with open(out, "rb") as f:
                blob = f.read()
        magic, version = struct.unpack_from("<4sB", blob, 0)
        self.assertEqual(magic, b"AT3D")
        self.assertEqual(version, 2)
        # The fixed-size little-endian header parses with the explicit `<` format.
        values = at.HEADER_STRUCT_V2.unpack_from(blob, 0)
        self.assertEqual(values[0], b"AT3D")

    def test_lidar_field_bytes_are_little_endian(self):
        # Explicit little-endian float byte patterns, including -0.0 and NaN.
        patterns = [
            struct.pack("<I", 0x00000000),
            struct.pack("<I", 0x80000000),
            struct.pack("<I", 0x7FC00000),
            struct.pack("<I", 0x3F800000),
        ]
        raw = b"".join(patterns)
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            comp = os.path.join(td, "out.ldr")
            dec = os.path.join(td, "dec.bin")
            with open(src, "wb") as f:
                f.write(raw)
            le.compress_file(src, comp)
            with open(comp, "rb") as f:
                head = f.read(le.HEADER.size)
            magic, version, n, crc = le.HEADER.unpack(head)
            self.assertEqual((magic, version, n), (b"LDR1", 1, 1))
            le.decompress_file(comp, dec)
            with open(dec, "rb") as f:
                self.assertEqual(f.read(), raw)

    def test_s3d_header_is_little_endian(self):
        rng = np.random.default_rng(401)
        arr = rng.normal(size=(4, 4, 4)).astype("<f4")
        blob, _ = s3d.compress_raw(
            arr.tobytes(),
            "float32",
            (4, 4, 4),
            (s3d.TRANSFORM_VALUES["NONE"],),
            (at.CODEC_ZLIB,),
            selection="full",
        )
        magic, version = struct.unpack_from("<4sB", blob, 0)
        self.assertEqual(magic, b"S3D1")
        self.assertEqual(version, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
