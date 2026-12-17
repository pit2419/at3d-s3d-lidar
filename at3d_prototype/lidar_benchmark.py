#!/usr/bin/env python3
"""Test S3D / field-split compression on real KITTI LiDAR scans.

Each .bin is KITTI Velodyne format: float32 rows (x, y, z, intensity).
The script tests:
  * plain codecs on the original interleaved binary;
  * S3D transforms on the original interleaved array;
  * a reversible field-split layout (all x, all y, all z, all intensity)
    followed by S3D;
  * Zstandard level 3/19 and official 7zr -mx=9 baselines.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import tempfile

import numpy as np

import at3d as at
import structured_engine as s3d

try:
    import zstandard as zstd
except ImportError:
    zstd = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEVENZR = os.path.join(ROOT, "tools", "7zr.exe")
LIDAR_DIR = os.path.join(ROOT, "real_3d_data", "lidar")


def zstd_len(data: bytes, level: int) -> int | None:
    if zstd is None:
        return None
    return len(zstd.ZstdCompressor(level=level).compress(data))


def sevenzip_len(raw: bytes) -> int | None:
    if not os.path.exists(SEVENZR):
        return None
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "scan.raw")
        with open(p, "wb") as f:
            f.write(raw)
        arc = os.path.join(td, "scan.7z")
        subprocess.run(
            [SEVENZR, "a", "-t7z", "-mx=9", arc, p, "-y"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return os.path.getsize(arc)


def main() -> int:
    files = sorted(glob.glob(os.path.join(LIDAR_DIR, "*.bin")))
    if not files:
        raise SystemExit("no KITTI .bin files found")
    codecs = tuple(
        c for c in (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD) if c in at.CODEC_NAMES
    )
    transforms = tuple(sorted(s3d.TRANSFORM_NAMES))

    rows = []
    print(f"{'file':38s} {'N':>7s} {'raw':>9s} {'plain':>9s} {'zstd19':>9s} {'7zip':>9s} {'raw_s3d':>9s} {'field_s3d':>9s}  lossless")
    for path in files:
        raw = open(path, "rb").read()
        a = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4)
        n = len(a)
        plain = min(
            len(raw),
            *(len(at.encode_payload(raw, c)) for c in codecs),
        )
        z19 = zstd_len(raw, 19)
        z3 = zstd_len(raw, 3)
        seven = sevenzip_len(raw)

        # 1) S3D directly on original interleaved array.
        blob_raw, info_raw = s3d.compress_raw(
            raw, "float32", (n, 4, 1), transforms, codecs,
            selection="fast", fast_candidates=2,
        )
        ok_raw, _ = s3d.decompress_raw(blob_raw)

        # 2) Reversible field-split layout: x[N], y[N], z[N], intensity[N].
        fields = np.ascontiguousarray(a.T).tobytes()
        blob_field, info_field = s3d.compress_raw(
            fields, "float32", (4, n, 1), transforms, codecs,
            selection="fast", fast_candidates=2,
        )
        decoded_fields, _ = s3d.decompress_raw(blob_field)
        restored = np.frombuffer(decoded_fields, dtype=np.float32).reshape(4, n).T.tobytes()
        ok_field = restored == raw

        name = os.path.basename(path)
        print(
            f"{name:38s} {n:7d} {len(raw):9d} {plain:9d} {(z19 or -1):9d} "
            f"{(seven or -1):9d} {len(blob_raw):9d} {len(blob_field):9d}  "
            f"{ok_raw and ok_field}"
        )
        rows.append(
            {
                "file": name,
                "points": n,
                "raw_bytes": len(raw),
                "plain_best": plain,
                "zstd3_bytes": z3,
                "zstd19_bytes": z19,
                "7zip_bytes": seven,
                "raw_s3d_bytes": len(blob_raw),
                "raw_s3d_transform": info_raw["transform"],
                "raw_s3d_codec": info_raw["codec"],
                "field_s3d_bytes": len(blob_field),
                "field_s3d_transform": info_field["transform"],
                "field_s3d_codec": info_field["codec"],
                "lossless": ok_raw and ok_field,
            }
        )

    total_raw = sum(r["raw_bytes"] for r in rows)
    total_plain = sum(r["plain_best"] for r in rows)
    total_z3 = sum(r["zstd3_bytes"] or 0 for r in rows)
    total_z19 = sum(r["zstd19_bytes"] or 0 for r in rows)
    total_7z = sum(r["7zip_bytes"] or 0 for r in rows)
    total_raw_s3d = sum(r["raw_s3d_bytes"] for r in rows)
    total_field_s3d = sum(r["field_s3d_bytes"] for r in rows)
    summary = {
        "frames": len(rows),
        "raw_bytes": total_raw,
        "plain_best": total_plain,
        "zstd3_bytes": total_z3,
        "zstd19_bytes": total_z19,
        "7zip_bytes": total_7z,
        "raw_s3d_bytes": total_raw_s3d,
        "field_s3d_bytes": total_field_s3d,
        "raw_s3d_vs_best_pct": 100.0 * (total_raw_s3d - min(total_plain, total_z19, total_7z)) / min(total_plain, total_z19, total_7z),
        "field_s3d_vs_best_pct": 100.0 * (total_field_s3d - min(total_plain, total_z19, total_7z)) / min(total_plain, total_z19, total_7z),
        "all_lossless": all(r["lossless"] for r in rows),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "lidar_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "frames": rows}, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
