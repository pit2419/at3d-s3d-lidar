#!/usr/bin/env python3
"""Basic correctness tests for the AT3D prototype."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import at3d as at


def make_cfg(unit: int, shape: tuple[int, int, int], modes=None, codecs=None) -> at.Config:
    return at.Config(
        unit=unit,
        shape=shape,
        cube_size=8,
        modes=tuple(modes) if modes is not None else at.DEFAULT_MODES,
        codecs=tuple(codecs) if codecs is not None else at.DEFAULT_CODECS,
    )


class TestTransforms(unittest.TestCase):
    def test_xor_inverse_all_direction_masks(self):
        rng = np.random.default_rng(20261217)
        for shape in [(4, 5, 6), (8, 8, 8)]:
            grid = rng.integers(0, 256, size=shape, dtype=np.uint8)
            for mode in range(1, 8):
                axes = at.mode_axes(mode)
                transformed = at.apply_xor_delta(grid, axes)
                restored = at.invert_xor_delta(transformed, axes)
                np.testing.assert_array_equal(grid, restored)

    def test_bit_grid_pack_unpack(self):
        rng = np.random.default_rng(7)
        shape = (8, 8, 8)
        grid = rng.integers(0, 2, size=shape, dtype=np.uint8)
        data = at.grid_to_bytes(grid, at.UNIT_BIT)
        restored = at.bytes_to_grid(data, at.UNIT_BIT, (8, 8, 8))
        np.testing.assert_array_equal(grid, restored)

    def test_all_modes_decode_directly(self):
        rng = np.random.default_rng(1234)
        cfg = make_cfg(at.UNIT_BYTE, (16, 16, 16))  # 4096 bytes
        raw = rng.integers(0, 256, size=2000, dtype=np.uint8).tobytes()
        padded = raw + b"\x00" * (cfg.block_bytes - len(raw))
        grid = at.bytes_to_grid(padded, cfg.unit, cfg.shape)

        for mode in list(range(1, 8)) + [at.MODE_DICT]:
            if mode == at.MODE_DICT:
                transformed = at.encode_dict(grid, cfg.unit, cfg.cube_size)
            else:
                transformed = at.grid_to_bytes(
                    at.apply_xor_delta(grid, at.mode_axes(mode)), cfg.unit
                )
            self.assertIsNotNone(transformed)
            payload = at.encode_payload(transformed, at.CODEC_NONE)
            restored = at.decompress_block(
                mode, at.CODEC_NONE, len(raw), payload, cfg
            )
            self.assertEqual(raw, restored)


class TestFileRoundtrip(unittest.TestCase):
    def _roundtrip(self, data: bytes, cfg: at.Config):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            comp = os.path.join(td, "out.at3d")
            dec = os.path.join(td, "dec.bin")
            with open(src, "wb") as f:
                f.write(data)
            stats = at.compress_file(src, comp, cfg)
            self.assertEqual(stats["original_bytes"], len(data))
            at.decompress_file(comp, dec)
            with open(dec, "rb") as f:
                self.assertEqual(f.read(), data)
            return stats

    def test_empty_file(self):
        for unit, shape in [
            (at.UNIT_BYTE, (8, 8, 8)),
            (at.UNIT_BIT, (16, 16, 16)),
        ]:
            self._roundtrip(b"", make_cfg(unit, shape))

    def test_sizes_and_units(self):
        rng = np.random.default_rng(99)
        cases = [
            (at.UNIT_BYTE, (8, 8, 8), [1, 7, 511, 512, 513, 1000]),
            (at.UNIT_BIT, (16, 16, 16), [1, 7, 511, 512, 513, 1000]),
        ]
        for unit, shape, sizes in cases:
            cfg = make_cfg(unit, shape)
            self.assertEqual(cfg.block_bytes, 512)
            for size in sizes:
                data = rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()
                self._roundtrip(data, cfg)

    def test_specific_codecs(self):
        rng = np.random.default_rng(5)
        data = rng.integers(0, 256, size=700, dtype=np.uint8).tobytes()
        cfg = make_cfg(at.UNIT_BYTE, (8, 8, 8), modes=("x", "y", "z"), codecs=(0, 1, 2, 3))
        stats = self._roundtrip(data, cfg)
        self.assertEqual(stats["original_bytes"], len(data))

    def test_repeated_3d_cubes_select_dictionary(self):
        # 128 x 128 x 128 bits = 256 KiB, 4096 aligned 8x8x8-bit cubes,
        # but only 8 distinct cube patterns.  This is the special case
        # from the proposal document.
        rng = np.random.default_rng(20261217)
        shape = (128, 128, 128)  # nx, ny, nz
        nz, nx, ny = shape[2], shape[0], shape[1]
        c = 8
        nzb, nxb, nyb = nz // c, nx // c, ny // c
        patterns = [
            rng.integers(0, 2, size=(c, c, c), dtype=np.uint8)
            for _ in range(8)
        ]
        grid = np.empty((nz, nx, ny), dtype=np.uint8)
        for iz in range(nzb):
            for ix in range(nxb):
                for iy in range(nyb):
                    k = int(rng.integers(0, 8))
                    grid[iz * c:(iz + 1) * c, ix * c:(ix + 1) * c, iy * c:(iy + 1) * c] = patterns[k]
        data = np.packbits(grid.reshape(-1), bitorder="little").tobytes()

        cfg = make_cfg(
            at.UNIT_BIT,
            shape,
            modes=("NONE_FILTER", "XOR_X", "XOR_Y", "XOR_Z", "DICT_3D"),
            codecs=(at.CODEC_ZLIB, at.CODEC_LZMA),
        )
        stats = self._roundtrip(data, cfg)
        self.assertIn("DICT_3D", stats["modes"], stats)
        # The constructed dictionary case must be dramatically smaller.
        self.assertLess(stats["packed_bytes"], len(data) // 10)

    def test_whole_file_baseline_wins_for_small_random_file(self):
        rng = np.random.default_rng(11)
        data = rng.integers(0, 256, size=10000, dtype=np.uint8).tobytes()
        cfg = make_cfg(at.UNIT_BYTE, (8, 8, 8), modes=(), codecs=(at.CODEC_STORE,))
        stats = self._roundtrip(data, cfg)
        self.assertEqual(stats["container"], "whole", stats)

    def test_new_codecs_roundtrip(self):
        data = (b"AT3D test data " * 1000) + bytes(range(256))
        codecs = [at.CODEC_LZMA_X86]
        if at.zstd is not None:
            codecs.append(at.CODEC_ZSTD)
        for codec in codecs:
            payload = at.encode_payload(data, codec)
            self.assertEqual(at.decode_payload(payload, codec), data)

    def test_parallel_jobs_and_fast_selection(self):
        rng = np.random.default_rng(21)
        data = rng.integers(0, 256, size=6000, dtype=np.uint8).tobytes()
        cfg = make_cfg(at.UNIT_BYTE, (8, 8, 8))
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.bin")
            comp = os.path.join(td, "out.at3d")
            dec = os.path.join(td, "dec.bin")
            with open(src, "wb") as f:
                f.write(data)
            stats = at.compress_file(src, comp, cfg, jobs=2)
            self.assertEqual(stats["jobs"], 2)
            at.decompress_file(comp, dec)
            with open(dec, "rb") as f:
                self.assertEqual(f.read(), data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
