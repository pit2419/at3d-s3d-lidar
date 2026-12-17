#!/usr/bin/env python3
"""Reliability / corruption tests for AT3D and S3D containers."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import at3d as at
import archive_checksum
import structured_engine as s3d
import structured_stream


class TestReliability(unittest.TestCase):
    def test_at3d_bit_flip_and_truncation_are_detected(self):
        rng = np.random.default_rng(101)
        data = rng.integers(0, 256, size=3000, dtype=np.uint8).tobytes()
        cfg = at.Config(unit=at.UNIT_BYTE, shape=(8, 8, 8), cube_size=8)
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            comp = os.path.join(td, "out.at3d")
            dec = os.path.join(td, "dec.bin")
            with open(src, "wb") as f:
                f.write(data)
            at.compress_file(src, comp, cfg)
            with open(comp, "rb") as f:
                blob = bytearray(f.read())

            bad = bytearray(blob)
            bad[-1] ^= 0x01
            bad_path = os.path.join(td, "bad.at3d")
            with open(bad_path, "wb") as f:
                f.write(bad)
            with self.assertRaises(Exception):
                at.decompress_file(bad_path, dec)

            trunc = os.path.join(td, "trunc.at3d")
            with open(trunc, "wb") as f:
                f.write(blob[:-5])
            with self.assertRaises(Exception):
                at.decompress_file(trunc, dec)

    def test_s3d_special_float_bits(self):
        rng = np.random.default_rng(102)
        a = rng.normal(size=(4, 5, 6)).astype(np.float32)
        a.flat[0] = np.nan
        a.flat[1] = np.inf
        a.flat[2] = -np.inf
        a.flat[3] = -0.0
        raw = a.tobytes()
        shape = (a.shape[1], a.shape[2], a.shape[0])
        blob, info = s3d.compress_raw(
            raw,
            "float32",
            shape,
            tuple(sorted(s3d.TRANSFORM_NAMES)),
            tuple(c for c in (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD) if c in at.CODEC_NAMES),
            selection="full",
        )
        restored, _ = s3d.decompress_raw(blob)
        self.assertEqual(restored, raw)

    def test_s3d_truncation_is_detected(self):
        rng = np.random.default_rng(103)
        a = rng.normal(size=(4, 5, 6)).astype(np.float32)
        raw = a.tobytes()
        shape = (a.shape[1], a.shape[2], a.shape[0])
        blob, _ = s3d.compress_raw(
            raw,
            "float32",
            shape,
            tuple(sorted(s3d.TRANSFORM_NAMES)),
            (at.CODEC_ZLIB,),
            selection="full",
        )
        with self.assertRaises(Exception):
            s3d.decompress_raw(blob[:-5])

    def test_v1_container_still_readable(self):
        cfg = at.Config(
            unit=at.UNIT_BYTE,
            shape=(8, 8, 8),
            cube_size=8,
            modes=("NONE_FILTER",),
            codecs=(at.CODEC_STORE,),
        )
        data = bytes(range(256)) * 2
        block, _ = at.compress_block(data, cfg)
        with tempfile.TemporaryDirectory() as td:
            v1 = os.path.join(td, "v1.at3d")
            out = os.path.join(td, "out.bin")
            with open(v1, "wb") as f:
                f.write(
                    at.HEADER_STRUCT_V1.pack(
                        at.MAGIC,
                        1,
                        at.UNIT_BYTE,
                        8,
                        8,
                        8,
                        8,
                        512,
                        len(data),
                        1,
                    )
                )
                f.write(block)
            at.decompress_file(v1, out)
            with open(out, "rb") as f:
                self.assertEqual(f.read(), data)

    def test_at3d_resumable_after_interruption(self):
        rng = np.random.default_rng(104)
        data = rng.integers(0, 256, size=6000, dtype=np.uint8).tobytes()
        cfg = at.Config(unit=at.UNIT_BYTE, shape=(8, 8, 8), cube_size=8)
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            out = os.path.join(td, "out.at3d")
            dec = os.path.join(td, "dec.bin")
            with open(src, "wb") as f:
                f.write(data)
            first = at.compress_file_resumable(
                src, out, cfg, selection="fast", max_new_blocks=3
            )
            self.assertFalse(first["complete"])
            self.assertFalse(os.path.exists(out))
            part = out + ".part"
            self.assertTrue(os.path.exists(part))
            # Simulate a torn tail from an interrupted write.
            with open(part, "ab") as f:
                f.write(b"\x01\x02\x03\x04\x05\x06\x07")
            second = at.compress_file_resumable(src, out, cfg, selection="fast")
            self.assertTrue(second["complete"])
            self.assertGreater(second["resumed_from_blocks"], 0)
            self.assertFalse(os.path.exists(part))
            self.assertTrue(os.path.exists(out))
            at.decompress_file(out, dec)
            with open(dec, "rb") as f:
                self.assertEqual(f.read(), data)

    def test_archive_sha256_and_blake3_sidecars(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "archive.bin")
            with open(path, "wb") as f:
                f.write(b"archive contents")
            for alg in ("sha256", "blake3"):
                archive_checksum.write_sidecar(path, alg)
                self.assertTrue(archive_checksum.verify_sidecar(path, alg))
            with open(path, "ab") as f:
                f.write(b"!")
            for alg in ("sha256", "blake3"):
                self.assertFalse(archive_checksum.verify_sidecar(path, alg))

    def test_s3d_stream_resume_after_interruption(self):
        rng = np.random.default_rng(105)
        arr = rng.normal(size=(16, 16, 32)).astype(np.float32)
        raw = arr.tobytes()
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.raw")
            out = os.path.join(td, "out.s3s")
            dec = os.path.join(td, "dec.raw")
            with open(src, "wb") as f:
                f.write(raw)
            first = structured_stream.compress_stream(
                src, out, "float32", (16, 16, 32), chunk_z=8,
                profile="fast", max_new_chunks=2,
            )
            self.assertFalse(first["complete"])
            part = out + ".part"
            with open(part, "ab") as f:
                f.write(b"\x01\x02\x03\x04\x05")
            second = structured_stream.compress_stream(
                src, out, "float32", (16, 16, 32), chunk_z=8,
                profile="fast",
            )
            self.assertTrue(second["complete"])
            self.assertFalse(os.path.exists(part))
            structured_stream.decompress_stream(out, dec)
            with open(dec, "rb") as f:
                self.assertEqual(f.read(), raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
