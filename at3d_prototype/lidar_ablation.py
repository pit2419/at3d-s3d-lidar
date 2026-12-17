#!/usr/bin/env python3
"""Controlled ablation for KITTI LiDAR point clouds.

Separates the contributions of:
  AoS raw layout
  AoS -> SoA field split
  reversible float32 bit-pattern XOR delta per field
  field-independent codec/predictor selection
  Zstandard 3/19, LZ4, LZMA, official 7zr -mx=9
"""

from __future__ import annotations

import glob
import json
import lzma
import os
import subprocess
import tempfile
import time

import numpy as np

try:
    import zstandard as zstd
except ImportError:
    zstd = None
try:
    import lz4.block
except ImportError:
    lz4 = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIDAR_DIR = os.path.join(ROOT, "real_3d_data", "lidar")
SEVENZR = os.path.join(ROOT, "tools", "7zr.exe")

if zstd is not None:
    Z3 = zstd.ZstdCompressor(level=3)
    Z19 = zstd.ZstdCompressor(level=19)
else:
    Z3 = Z19 = None


def codec_sizes(data: bytes) -> dict[str, int]:
    out = {
        "raw": len(data),
        "zstd3": len(Z3.compress(data)) if Z3 is not None else 10**18,
        "zstd19": len(Z19.compress(data)) if Z19 is not None else 10**18,
        "lz4": len(lz4.block.compress(data, store_size=False)) if lz4 is not None else 10**18,
        "lzma": len(lzma.compress(data, preset=6)),
    }
    return out


def xor_delta_float_field(data: bytes) -> bytes:
    u = np.frombuffer(data, dtype=np.uint32).copy()
    d = u.copy()
    d[1:] = u[1:] ^ u[:-1]
    return d.tobytes()


def xor_undo_float_field(data: bytes) -> bytes:
    d = np.frombuffer(data, dtype=np.uint32).copy()
    return np.bitwise_xor.accumulate(d).tobytes()


def sevenzip_len(data: bytes) -> int | None:
    if not os.path.exists(SEVENZR):
        return None
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "scan.raw")
        with open(p, "wb") as f:
            f.write(data)
        arc = os.path.join(td, "scan.7z")
        subprocess.run(
            [SEVENZR, "a", "-t7z", "-mx=9", arc, p, "-y"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return os.path.getsize(arc)


def best_of(sizes: dict[str, int]) -> int:
    return min(sizes.values())


def main() -> int:
    files = sorted(glob.glob(os.path.join(LIDAR_DIR, "*.bin")))
    if not files:
        raise SystemExit("no lidar files")
    totals = {
        "aos_best": 0,
        "aos_zstd3": 0,
        "aos_zstd19": 0,
        "aos_lz4": 0,
        "aos_lzma": 0,
        "aos_7z": 0,
        "soa_best": 0,
        "soa_zstd3": 0,
        "soa_zstd19": 0,
        "soa_lz4": 0,
        "soa_lzma": 0,
        "soa_7z": 0,
        "soa_xor_best": 0,
        "soa_xor_zstd3": 0,
        "soa_xor_zstd19": 0,
        "soa_xor_lz4": 0,
        "soa_xor_lzma": 0,
        "per_field_best": 0,
        "raw_bytes": 0,
    }
    per_frame = []
    t0 = time.perf_counter()
    for path in files:
        raw = open(path, "rb").read()
        a = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4)
        n = len(a)
        # AoS codecs
        aos = codec_sizes(raw)
        aos_z = sevenzip_len(raw)
        if aos_z is not None:
            aos["7z"] = aos_z
        # SoA combined fields
        fields = [np.ascontiguousarray(a[:, k]).tobytes() for k in range(4)]
        soa = b"".join(fields)
        soa_c = codec_sizes(soa)
        soa_z = sevenzip_len(soa)
        if soa_z is not None:
            soa_c["7z"] = soa_z
        # SoA + XOR delta all fields
        xor_fields = [xor_delta_float_field(f) for f in fields]
        # check inverse on this frame
        for f, x in zip(fields, xor_fields):
            assert xor_undo_float_field(x) == f
        soa_xor = b"".join(xor_fields)
        soa_xor_c = codec_sizes(soa_xor)
        # Field-independent adaptive selection.
        per_field_total = 0
        per_field_detail = []
        for f, x in zip(fields, xor_fields):
            base_c = codec_sizes(f)
            xor_c = codec_sizes(x)
            best = min(best_of(base_c), best_of(xor_c))
            per_field_total += best
            per_field_detail.append(
                {
                    "plain_best": best_of(base_c),
                    "xor_best": best_of(xor_c),
                    "best": best,
                    "mode": "xor" if best_of(xor_c) < best_of(base_c) else "plain",
                }
            )
        per_field_total += 4 * 2  # tiny per-field transform/codec ids
        row = {
            "file": os.path.basename(path),
            "points": n,
            "raw_bytes": len(raw),
            "aos": aos,
            "soa": soa_c,
            "soa_xor": soa_xor_c,
            "per_field": per_field_detail,
            "per_field_best": per_field_total,
        }
        per_frame.append(row)
        totals["raw_bytes"] += len(raw)
        totals["aos_best"] += best_of(aos)
        for k in ("zstd3", "zstd19", "lz4", "lzma", "7z"):
            if k in aos:
                totals["aos_" + k] += aos[k]
        totals["soa_best"] += best_of(soa_c)
        for k in ("zstd3", "zstd19", "lz4", "lzma", "7z"):
            if k in soa_c:
                totals["soa_" + k] += soa_c[k]
        totals["soa_xor_best"] += best_of(soa_xor_c)
        for k in ("zstd3", "zstd19", "lz4", "lzma"):
            totals["soa_xor_" + k] += soa_xor_c[k]
        totals["per_field_best"] += per_field_total
    elapsed = time.perf_counter() - t0
    summary = {
        "frames": len(files),
        "elapsed_seconds": elapsed,
        "totals": totals,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "lidar_ablation_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "frames": per_frame}, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
