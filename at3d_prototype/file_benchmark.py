#!/usr/bin/env python3
"""Run the AT3D prototype on real files and compare with plain built-in codecs.

Usage:
    python file_benchmark.py FILE [FILE ...]
    python file_benchmark.py --unit byte --shape 64,64,64 FILE ...
"""

from __future__ import annotations

import argparse
import bz2
import lzma
import os
import tempfile
import time
import zlib

import at3d as at
try:
    import zstandard as zstd
except ImportError:
    zstd = None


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


def parse_shape(text: str) -> tuple[int, int, int]:
    parts = [int(p) for p in text.replace("X", "x").replace("x", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("shape must be NX,NY,NZ")
    return parts[0], parts[1], parts[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--unit", choices=("byte", "bit"), default="byte")
    ap.add_argument("--shape", default=None)
    ap.add_argument("--cube-size", type=int, default=8)
    ap.add_argument("--modes", default=",".join(at.DEFAULT_MODES))
    ap.add_argument("--codecs", default="auto")
    args = ap.parse_args()

    unit = at.UNIT_BYTE if args.unit == "byte" else at.UNIT_BIT
    shape = parse_shape(args.shape) if args.shape else ((64, 64, 64) if unit == at.UNIT_BYTE else (128, 128, 128))
    modes = tuple(p.strip() for p in args.modes.split(",") if p.strip())
    if args.codecs.strip().lower() == "auto":
        codecs = at.DEFAULT_CODECS
    else:
        codecs = tuple(at.CODEC_IDS[p.strip().lower()] for p in args.codecs.split(",") if p.strip())
    cfg = at.Config(unit=unit, shape=shape, cube_size=args.cube_size, modes=modes, codecs=codecs)

    print(
        f"config: unit={args.unit} shape={shape} block_bytes={cfg.block_bytes} "
        f"modes={modes} codecs={[at.CODEC_NAMES[c] for c in codecs]}"
    )
    print(f"{'file':42s} {'raw':>10s} {'plain':>10s} {'at3d':>10s} {'ratio':>7s}  modes")
    for path in args.files:
        size = os.path.getsize(path)
        if size == 0:
            print(f"{os.path.basename(path):42s} {size:10d}  (empty, skipped)")
            continue
        with tempfile.TemporaryDirectory() as td:
            comp = os.path.join(td, "out.at3d")
            dec = os.path.join(td, "dec.bin")
            t0 = time.perf_counter()
            stats = at.compress_file(path, comp, cfg)
            t1 = time.perf_counter()
            at.decompress_file(comp, dec)
            t2 = time.perf_counter()
            with open(path, "rb") as f:
                original = f.read()
            with open(dec, "rb") as f:
                ok = f.read() == original
            plain = plain_best(original)
        name = os.path.basename(path)
        ratio = (size / stats["packed_bytes"]) if stats["packed_bytes"] else 0
        print(
            f"{name[:42]:42s} {size:10d} {plain:10d} {stats['packed_bytes']:10d} "
            f"{ratio:7.3f}  container={stats['container']}  {stats['modes']} {stats['codecs']}  "
            f"enc={t1-t0:.1f}s dec={t2-t1:.1f}s lossless={ok}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
