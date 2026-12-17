#!/usr/bin/env python3
"""LASzip/LAZ comparison for KITTI float32 XYZI frames.

Two modes are measured:
  * exact: LAS point format 3 with zero geometry fields and four float32
    extra dimensions carrying the original XYZI values bit-exactly.
  * lossy standard: LAS geometry coordinates quantized at 1e-4 m and
    intensity quantized to uint16; reported only to show why a standard
    LAS conversion cannot be compared as lossless.
"""

from __future__ import annotations

import glob
import json
import os
import tempfile
import time

import numpy as np

try:
    import laspy
except ImportError:
    laspy = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "real_3d_data", "lidar", "*.bin")))


def write_laz_exact(a: np.ndarray, path: str) -> None:
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([0.0001, 0.0001, 0.0001])
    header.offsets = np.array([0.0, 0.0, 0.0])
    for name in ("xo", "yo", "zo", "io"):
        header.add_extra_dim(laspy.ExtraBytesParams(name=name, type=np.float32))
    las = laspy.LasData(header)
    n = len(a)
    las.x = np.zeros(n, dtype=np.float64)
    las.y = np.zeros(n, dtype=np.float64)
    las.z = np.zeros(n, dtype=np.float64)
    las.intensity = np.zeros(n, dtype=np.uint16)
    las.xo = a[:, 0]
    las.yo = a[:, 1]
    las.zo = a[:, 2]
    las.io = a[:, 3]
    las.write(path, do_compress=True, laz_backend=laspy.LazBackend.Lazrs)


def write_laz_standard_lossy(a: np.ndarray, path: str) -> None:
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([0.0001, 0.0001, 0.0001])
    header.offsets = np.array([0.0, 0.0, 0.0])
    las = laspy.LasData(header)
    las.x = a[:, 0].astype(np.float64)
    las.y = a[:, 1].astype(np.float64)
    las.z = a[:, 2].astype(np.float64)
    las.intensity = np.clip(np.rint(a[:, 3] * 65535.0), 0, 65535).astype(np.uint16)
    las.write(path, do_compress=True, laz_backend=laspy.LazBackend.Lazrs)


def main() -> int:
    if laspy is None:
        raise SystemExit("laspy is not installed")
    exact_total = 0
    lossy_total = 0
    raw_total = 0
    exact_ok = True
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        for path in FILES:
            raw = open(path, "rb").read()
            a = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4)
            raw_total += len(raw)
            p1 = os.path.join(td, "exact.laz")
            p2 = os.path.join(td, "lossy.laz")
            write_laz_exact(a, p1)
            exact_total += os.path.getsize(p1)
            back = laspy.read(p1)
            for name, k in (("xo", 0), ("yo", 1), ("zo", 2), ("io", 3)):
                got = np.asarray(getattr(back, name), dtype=np.float32)
                if not np.array_equal(got.view(np.uint32), a[:, k].view(np.uint32)):
                    exact_ok = False
            write_laz_standard_lossy(a, p2)
            lossy_total += os.path.getsize(p2)
    elapsed = time.perf_counter() - t0
    result = {
        "frames": len(FILES),
        "raw_bytes": raw_total,
        "laszip_exact_laz_bytes": exact_total,
        "laszip_standard_lossy_laz_bytes": lossy_total,
        "laszip_exact_bit_exact": exact_ok,
        "seconds": elapsed,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "laszip_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
