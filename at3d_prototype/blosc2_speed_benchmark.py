#!/usr/bin/env python3
"""Speed + ratio comparison: S3D versus Blosc2 fixed configurations."""

from __future__ import annotations

import json
import os
import time

import numpy as np

try:
    import blosc2
except ImportError:
    blosc2 = None

import real_3d_stability as r3s

ROOT = r3s.ROOT


def bench_combo(volumes, filt, codec, clevel):
    total_raw = 0
    total_packed = 0
    enc_total = 0.0
    dec_total = 0.0
    all_ok = True
    for name, arr, category, dtype_name in volumes:
        raw = np.ascontiguousarray(arr).tobytes()
        itemsize = np.dtype(dtype_name).itemsize
        t0 = time.perf_counter()
        out = blosc2.compress(
            raw, typesize=itemsize, clevel=clevel, filter=filt, codec=codec
        )
        t1 = time.perf_counter()
        back = blosc2.decompress(out)
        t2 = time.perf_counter()
        total_raw += len(raw)
        total_packed += len(out)
        enc_total += t1 - t0
        dec_total += t2 - t1
        if back != raw:
            all_ok = False
    return {
        "raw_bytes": total_raw,
        "packed_bytes": total_packed,
        "ratio": total_raw / total_packed if total_packed else 0,
        "encode_seconds": enc_total,
        "decode_seconds": dec_total,
        "encode_mb_s": (total_raw / 1048576) / enc_total if enc_total else 0,
        "decode_mb_s": (total_raw / 1048576) / dec_total if dec_total else 0,
        "all_lossless": all_ok,
    }


def main() -> int:
    if blosc2 is None:
        raise SystemExit("blosc2 not installed")
    volumes = r3s.load_large_cases()
    combos = [
        ("SHUFFLE/ZSTD/3", blosc2.Filter.SHUFFLE, blosc2.Codec.ZSTD, 3),
        ("SHUFFLE/ZSTD/9", blosc2.Filter.SHUFFLE, blosc2.Codec.ZSTD, 9),
        ("BITSHUFFLE/ZSTD/9", blosc2.Filter.BITSHUFFLE, blosc2.Codec.ZSTD, 9),
    ]
    results = {}
    for label, filt, codec, clevel in combos:
        results[label] = bench_combo(volumes, filt, codec, clevel)
        print(label, json.dumps(results[label], ensure_ascii=False))
    out = os.path.join(ROOT, "at3d_prototype", "blosc2_speed_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
