#!/usr/bin/env python3
"""Compare S3D against Zstandard and 7-Zip (py7zr) on real 3-D volumes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np

try:
    import zstandard as zstd
except ImportError:
    zstd = None

import dedup_benchmark as dd
import real_3d_stability as r3s

try:
    import py7zr
except ImportError:
    py7zr = None

SEVENZR = os.path.join(r3s.ROOT, "tools", "7zr.exe")


def zstd_size(raw: bytes, level: int) -> int | None:
    if zstd is None:
        return None
    return len(zstd.ZstdCompressor(level=level).compress(raw))


def sevenzip_single(raw: bytes) -> int | None:
    if os.path.exists(SEVENZR):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "volume.raw")
            with open(p, "wb") as f:
                f.write(raw)
            arc = os.path.join(td, "out.7z")
            subprocess.run(
                [SEVENZR, "a", "-t7z", "-mx=9", arc, p, "-y"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            return os.path.getsize(arc)
    if py7zr is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "volume.raw")
        with open(p, "wb") as f:
            f.write(raw)
        return dd.sevenzip_solid_size([p])


def main() -> int:
    report_path = os.path.join(r3s.ROOT, "at3d_prototype", "real_3d_stability_report.json")
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    by_name = {r["name"]: r for r in report["large_volumes"]}
    large = r3s.load_large_cases()
    results = []
    print("=== large real volumes: S3D vs zstd vs 7-Zip ===")
    print(f"{'name':24s} {'raw':>9s} {'s3d':>9s} {'zstd3':>9s} {'zstd19':>9s} {'7zip':>9s} {'s3d_vs_best':>12s}")
    for name, arr, category, dtype in large:
        raw = np.ascontiguousarray(arr).tobytes()
        s3d_size = by_name[name]["s3d_bytes"]
        z3 = zstd_size(raw, 3)
        z19 = zstd_size(raw, 19)
        seven = sevenzip_single(raw)
        best_standard = min(x for x in (len(raw), z3, z19, seven) if x is not None)
        diff_pct = 100.0 * (s3d_size - best_standard) / best_standard if best_standard else 0.0
        print(
            f"{name:24s} {len(raw):9d} {s3d_size:9d} "
            f"{(z3 if z3 is not None else -1):9d} {(z19 if z19 is not None else -1):9d} "
            f"{(seven if seven is not None else -1):9d} {diff_pct:11.2f}%"
        )
        results.append(
            {
                "name": name,
                "category": category,
                "raw_bytes": len(raw),
                "s3d_bytes": s3d_size,
                "s3d_transform": by_name[name]["s3d_transform"],
                "zstd3_bytes": z3,
                "zstd19_bytes": z19,
                "7zip_bytes": seven,
                "s3d_vs_best_standard_pct": diff_pct,
            }
        )

    model_cases = r3s.load_modelnet(128)
    scan = report["modelnet32_sample"]
    print("\n=== ModelNet32 scan sample (128 objects) ===")
    total_z3 = 0
    total_z19 = 0
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, (name, arr, category, dtype) in enumerate(model_cases):
            raw = np.ascontiguousarray(arr).tobytes()
            total_z3 += zstd_size(raw, 3) or 0
            total_z19 += zstd_size(raw, 19) or 0
            p = os.path.join(td, f"{i:04d}.raw")
            with open(p, "wb") as f:
                f.write(raw)
            paths.append(p)
        if os.path.exists(SEVENZR):
            arc = os.path.join(td, "scan.7z")
            subprocess.run(
                [SEVENZR, "a", "-t7z", "-mx=9", arc, td + os.sep + "*.raw", "-y"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            solid7z = os.path.getsize(arc)
        else:
            solid7z = dd.sevenzip_solid_size(paths)
    print(
        json.dumps(
            {
                "objects": len(model_cases),
                "s3d_bytes": scan["s3d_bytes"],
                "zstd3_per_object_sum": total_z3,
                "zstd19_per_object_sum": total_z19,
                "7zip_solid_bytes": solid7z,
                "plain_sum": scan["plain_bytes"],
                "chosen": scan["chosen"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    report_out = {
        "large_volumes": results,
        "modelnet32": {
            "objects": len(model_cases),
            "s3d_bytes": scan["s3d_bytes"],
            "zstd3_per_object_sum": total_z3,
            "zstd19_per_object_sum": total_z19,
            "7zip_solid_bytes": solid7z,
            "plain_sum": scan["plain_bytes"],
        },
    }
    out = os.path.join(r3s.ROOT, "at3d_prototype", "real_3d_compare_official_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report_out, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
