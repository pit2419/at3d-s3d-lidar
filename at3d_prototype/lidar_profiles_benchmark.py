#!/usr/bin/env python3
"""Benchmark fast/balanced/archive profiles of lidar_engine on KITTI frames."""

from __future__ import annotations

import glob
import json
import os
import tempfile
import time

import lidar_engine as le

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "real_3d_data", "lidar", "*.bin")))


def main() -> int:
    report = {}
    for profile in ("fast", "balanced", "archive"):
        total_raw = 0
        total_packed = 0
        encode_total = 0.0
        decode_total = 0.0
        ok_all = True
        with tempfile.TemporaryDirectory() as td:
            for path in FILES:
                comp = os.path.join(td, "x.ldr")
                dec = os.path.join(td, "x.bin")
                t0 = time.perf_counter()
                info = le.compress_file(path, comp, profile=profile)
                t1 = time.perf_counter()
                le.decompress_file(comp, dec)
                t2 = time.perf_counter()
                total_raw += info["raw_bytes"]
                total_packed += info["packed_bytes"]
                encode_total += t1 - t0
                decode_total += t2 - t1
                if open(path, "rb").read() != open(dec, "rb").read():
                    ok_all = False
        report[profile] = {
            "frames": len(FILES),
            "raw_bytes": total_raw,
            "packed_bytes": total_packed,
            "ratio": total_raw / total_packed,
            "encode_seconds": encode_total,
            "decode_seconds": decode_total,
            "encode_mb_s": (total_raw / 1048576) / encode_total if encode_total else 0,
            "decode_mb_s": (total_raw / 1048576) / decode_total if decode_total else 0,
            "all_lossless": ok_all,
        }
        print(profile, json.dumps(report[profile], ensure_ascii=False))
    out = os.path.join(ROOT, "at3d_prototype", "lidar_profiles_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
