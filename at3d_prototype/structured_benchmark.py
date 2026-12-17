#!/usr/bin/env python3
"""Synthetic benchmark for the structured 3-D numeric engine."""

from __future__ import annotations

import time

import numpy as np

import at3d as at
import structured_engine as s3d


def plain_best(data: bytes, codecs: tuple[int, ...]) -> int:
    return min(len(data), *(len(at.encode_payload(data, c)) for c in codecs))


def run(name: str, arr: np.ndarray, dtype_name: str, codecs: tuple[int, ...]) -> None:
    nz, nx, ny = arr.shape
    shape = (nx, ny, nz)
    data = np.ascontiguousarray(arr).tobytes()
    t0 = time.perf_counter()
    blob, info = s3d.compress_raw(data, dtype_name, shape, tuple(sorted(s3d.TRANSFORM_NAMES)), codecs)
    t1 = time.perf_counter()
    restored, _ = s3d.decompress_raw(blob)
    t2 = time.perf_counter()
    plain = plain_best(data, codecs)
    print(
        f"{name:26s} raw={len(data):8d} plain={plain:8d} s3d={len(blob):8d} "
        f"transform={info['transform']:12s} codec={info['codec']:5s} "
        f"enc={t1-t0:.2f}s dec={t2-t1:.2f}s lossless={restored == data}"
    )


def main() -> int:
    codecs = tuple(
        c for c in (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD) if c in at.CODEC_NAMES
    )
    rng = np.random.default_rng(20261217)

    n = 64
    z, x, y = np.mgrid[0:n, 0:n, 0:n]
    smooth16 = (x * 13 + y * 7 + z * 41 + rng.integers(-2, 3, size=(n, n, n))).astype(np.int16)
    run("smooth int16 64^3", smooth16, "int16", codecs)

    n = 48
    z, x, y = np.mgrid[0:n, 0:n, 0:n]
    smooth32 = (x * 1000 + y * 300 + z * 50000 + rng.integers(-50, 51, size=(n, n, n))).astype(np.int32)
    run("smooth int32 48^3", smooth32, "int32", codecs)

    n = 64
    vox = np.zeros((n, n, n), dtype=np.bool_)
    # a few compact occupied blobs, plus a little random scatter
    vox[5:12, 8:15, 10:17] = True
    vox[30:34, 20:24, 40:44] = True
    vox[rng.random((n, n, n)) < 0.003] = True
    run("sparse bool 64^3", vox, "bool", codecs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
