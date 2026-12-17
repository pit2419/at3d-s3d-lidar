#!/usr/bin/env python3
"""Small benchmark harness for the AT3D prototype.

Generates a few synthetic cases and compares AT3D against plain zlib/LZMA.
This is intentionally a tiny sanity benchmark, not a replacement for a
real-world corpus test.
"""

from __future__ import annotations

import lzma
import os
import tempfile
import time
import zlib
import bz2

import numpy as np

import at3d as at
try:
    import zstandard as zstd
except ImportError:
    zstd = None


def make_cfg(unit: int, shape: tuple[int, int, int], modes=None, codecs=None) -> at.Config:
    return at.Config(
        unit=unit,
        shape=shape,
        cube_size=8,
        modes=tuple(modes) if modes is not None else at.DEFAULT_MODES,
        codecs=tuple(codecs) if codecs is not None else at.DEFAULT_CODECS,
    )


def pack_bits(grid: np.ndarray) -> bytes:
    return np.packbits(np.ascontiguousarray(grid).reshape(-1), bitorder="little").tobytes()


def dataset_random_bytes(seed: int = 20261217, size: int = 262144) -> tuple[bytes, at.Config]:
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()
    return data, make_cfg(
        at.UNIT_BYTE,
        (64, 64, 64),
        modes=("NONE_FILTER", "XOR_X", "XOR_Y", "XOR_Z", "DICT_3D"),
    )


def dataset_repeated_cubes(seed: int = 20261217) -> tuple[bytes, at.Config]:
    rng = np.random.default_rng(seed)
    shape = (128, 128, 128)
    nx, ny, nz = shape
    c = 8
    patterns = [
        rng.integers(0, 2, size=(c, c, c), dtype=np.uint8) for _ in range(8)
    ]
    grid = np.empty((nz, nx, ny), dtype=np.uint8)
    for iz in range(nz // c):
        for ix in range(nx // c):
            for iy in range(ny // c):
                k = int(rng.integers(0, 8))
                grid[iz * c:(iz + 1) * c, ix * c:(ix + 1) * c, iy * c:(iy + 1) * c] = patterns[k]
    return pack_bits(grid), make_cfg(
        at.UNIT_BIT,
        shape,
        modes=("NONE_FILTER", "XOR_X", "XOR_Y", "XOR_Z", "XOR_XYZ", "DICT_3D"),
        codecs=tuple(c for c in at.DEFAULT_CODECS if c in (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD)),
    )


def dataset_layer_similar(seed: int = 20261217) -> tuple[bytes, at.Config]:
    rng = np.random.default_rng(seed)
    shape = (128, 128, 128)
    nx, ny, nz = shape
    base = rng.integers(0, 2, size=(nx, ny), dtype=np.uint8)
    grid = np.empty((nz, nx, ny), dtype=np.uint8)
    for z in range(nz):
        noise = (rng.random((nx, ny)) < 0.01).astype(np.uint8)
        grid[z] = base ^ noise
    return pack_bits(grid), make_cfg(
        at.UNIT_BIT,
        shape,
        modes=("NONE_FILTER", "XOR_X", "XOR_Y", "XOR_Z", "XOR_XYZ", "DICT_3D"),
        codecs=tuple(c for c in at.DEFAULT_CODECS if c in (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD)),
    )


def plain_best(data: bytes) -> int:
    candidates = [
        len(data),
        len(zlib.compress(data, 6)),
        len(lzma.compress(data, preset=6)),
        len(bz2.compress(data, 9)),
    ]
    if zstd is not None:
        candidates.append(len(zstd.ZstdCompressor(level=3).compress(data)))
        candidates.append(len(zstd.ZstdCompressor(level=19).compress(data)))
    return min(candidates)


def run_case(name: str, data: bytes, cfg: at.Config) -> None:
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in.bin")
        comp = os.path.join(td, "out.at3d")
        dec = os.path.join(td, "dec.bin")
        with open(src, "wb") as f:
            f.write(data)
        t0 = time.perf_counter()
        stats = at.compress_file(src, comp, cfg)
        t1 = time.perf_counter()
        at.decompress_file(comp, dec)
        t2 = time.perf_counter()
        with open(dec, "rb") as f:
            ok = f.read() == data
    plain = plain_best(data)
    print(
        f"{name:22s} raw={len(data):8d}  plain={plain:8d}  at3d={stats['packed_bytes']:8d}  "
        f"container={stats['container']} modes={stats['modes']} codecs={stats['codecs']}  "
        f"enc={t1-t0:.2f}s dec={t2-t1:.2f}s  lossless={ok}"
    )


def main() -> int:
    cases = [
        ("random bytes", *dataset_random_bytes()),
        ("repeated 3d cubes", *dataset_repeated_cubes()),
        ("layer similar bits", *dataset_layer_similar()),
    ]
    for name, data, cfg in cases:
        run_case(name, data, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
