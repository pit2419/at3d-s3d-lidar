#!/usr/bin/env python3
"""Compare S3D with Blosc2 on real 3-D volumes (microscopy, MRI, etc.)."""

from __future__ import annotations

import json
import os

import numpy as np

try:
    import blosc2
except ImportError:
    blosc2 = None

import real_3d_stability as r3s

ROOT = r3s.ROOT


def main() -> int:
    if blosc2 is None:
        raise SystemExit("blosc2 is not installed")
    report = json.load(
        open(
            os.path.join(ROOT, "at3d_prototype", "real_3d_stability_fast2_report.json"),
            encoding="utf-8",
        )
    )
    s3d_by_name = {r["name"]: r["s3d_bytes"] for r in report["large_volumes"]}
    cases = r3s.load_large_cases()
    results = []
    print(f"{'name':24s} {'raw':>9s} {'blosc2_best':>11s} {'combo':18s} {'s3d':>9s} {'blosc2_vs_s3d':>14s}")
    for name, arr, category, dtype_name in cases:
        raw = np.ascontiguousarray(arr).tobytes()
        itemsize = np.dtype(dtype_name).itemsize
        best_size = None
        best_combo = None
        for filter_name, filt in (
            ("NOFILTER", blosc2.Filter.NOFILTER),
            ("SHUFFLE", blosc2.Filter.SHUFFLE),
            ("BITSHUFFLE", blosc2.Filter.BITSHUFFLE),
        ):
            for codec_name, codec in (
                ("ZSTD", blosc2.Codec.ZSTD),
                ("LZ4", blosc2.Codec.LZ4),
                ("LZ4HC", blosc2.Codec.LZ4HC),
            ):
                for clevel in (3, 9):
                    try:
                        out = blosc2.compress(
                            raw,
                            typesize=itemsize,
                            clevel=clevel,
                            filter=filt,
                            codec=codec,
                        )
                    except Exception:
                        continue
                    size = len(out)
                    if best_size is None or size < best_size:
                        best_size = size
                        best_combo = f"{filter_name}/{codec_name}/{clevel}"
        s3d_size = s3d_by_name[name]
        print(
            f"{name:24s} {len(raw):9d} {best_size:11d} {best_combo:18s} "
            f"{s3d_size:9d} {100.0 * (best_size - s3d_size) / s3d_size:13.2f}%"
        )
        results.append(
            {
                "name": name,
                "raw_bytes": len(raw),
                "blosc2_bytes": best_size,
                "blosc2_combo": best_combo,
                "s3d_bytes": s3d_size,
                "blosc2_vs_s3d_pct": 100.0 * (best_size - s3d_size) / s3d_size,
            }
        )
    out = os.path.join(ROOT, "at3d_prototype", "blosc2_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
