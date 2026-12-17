#!/usr/bin/env python3
"""Temporal prediction test on adjacent Ouster OS2 scans.

The Ouster scan is organized (32 rows x 1024 columns), so adjacent frames
have the same pixel layout.  We compare independent per-frame coding with
XOR residuals against the previous frame, for range and reflectivity.
"""

from __future__ import annotations

import json
import os

import numpy as np

import lidar_ablation as la

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANGES = os.path.join(ROOT, "real_3d_data", "ouster_frames", "ouster_ranges.npy")
REFL = os.path.join(ROOT, "real_3d_data", "ouster_frames", "ouster_reflectivity.npy")


def codec_size(data: bytes, codec: str) -> int:
    if codec == "zstd3":
        return len(la.Z3.compress(data))
    if codec == "zstd19":
        return len(la.Z19.compress(data))
    if codec == "lzma":
        return len(la.lzma.compress(data, preset=6))
    if codec == "lz4":
        return len(la.lz4.block.compress(data, store_size=False))
    raise ValueError(codec)


def benchmark(ranges: np.ndarray, refl: np.ndarray, codec: str) -> dict:
    n = len(ranges)
    intra = 0
    temporal = 0
    for t in range(n):
        rb = np.ascontiguousarray(ranges[t]).tobytes()
        fb = np.ascontiguousarray(refl[t]).tobytes()
        intra += codec_size(rb, codec) + codec_size(fb, codec)
        if t == 0:
            temporal += codec_size(rb, codec) + codec_size(fb, codec)
        else:
            rres = np.bitwise_xor(ranges[t], ranges[t - 1]).tobytes()
            fres = np.bitwise_xor(refl[t], refl[t - 1]).tobytes()
            temporal += codec_size(rres, codec) + codec_size(fres, codec)
    return {
        "frames": int(n),
        "codec": codec,
        "intra_bytes": intra,
        "temporal_xor_bytes": temporal,
        "saving_pct": 100.0 * (intra - temporal) / intra if intra else 0.0,
    }


def main() -> int:
    ranges = np.load(RANGES)
    refl = np.load(REFL)
    # The first ~100 frames were recorded while stationary; the later
    # frames cover the moving segment.
    result = {
        "all_frames": {},
        "moving_segment_100_146": {},
    }
    for codec in ("zstd3", "zstd19", "lzma", "lz4"):
        result["all_frames"][codec] = benchmark(ranges, refl, codec)
    # Moving segment with frame 100 as the reference for frame 101 onward.
    for codec in ("zstd3", "zstd19", "lzma", "lz4"):
        result["moving_segment_100_146"][codec] = benchmark(
            ranges[100:147], refl[100:147], codec
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "ouster_temporal_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
