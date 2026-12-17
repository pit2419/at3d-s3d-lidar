#!/usr/bin/env python3
"""Same-quantization comparison on KITTI 52 frames.

Both methods operate on the same representation:
  qx,qy,qz = round(x,y,z * 1000) as int32 (1 mm grid)
  qi       = round(intensity * 65535) as uint16

G-PCC/TMC13 encodes integer-valued PLY positions + uint16 reflectance.
Our side encodes the same four fields with field-wise reversible XOR/plain
selection and LZMA, and verifies exact reconstruction of the quantized
fields.
"""

from __future__ import annotations

import argparse
import glob
import json
import lzma
import os
import subprocess
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIDAR_DIR = os.path.join(ROOT, "real_3d_data", "lidar")
TMC3 = os.path.join(
    ROOT, "tools", "tmc13", "mpeg-pcc-tmc13-master", "build", "tmc3", "tmc3.exe"
)


def quantify(a: np.ndarray):
    q = np.rint(a[:, :3] * 1000.0).astype(np.int32)
    qi = np.clip(np.rint(a[:, 3] * 65535.0), 0, 65535).astype(np.uint16)
    return q, qi


def xor_delta_bytes(data: bytes, width: int) -> bytes:
    dt = np.uint32 if width == 4 else np.uint16
    u = np.frombuffer(data, dtype=dt).copy()
    d = u.copy()
    d[1:] = u[1:] ^ u[:-1]
    return d.tobytes()


def xor_undo_bytes(data: bytes, width: int) -> bytes:
    dt = np.uint32 if width == 4 else np.uint16
    d = np.frombuffer(data, dtype=dt).copy()
    return np.bitwise_xor.accumulate(d).tobytes()


def our_field_size(fields: list[bytes], widths: list[int]) -> tuple[int, list[dict]]:
    total = 0
    details = []
    for field, width in zip(fields, widths):
        candidates = []
        for transform, transformed in ((0, field), (1, xor_delta_bytes(field, width))):
            payload = lzma.compress(transformed, preset=6)
            data = lzma.decompress(payload)
            if transform == 1:
                data = xor_undo_bytes(data, width)
            if data != field:
                raise AssertionError("field transform failed verification")
            candidates.append((len(payload), transform, payload))
        size, transform, payload = min(candidates, key=lambda x: x[0])
        total += size
        details.append({"width": width, "transform": transform, "bytes": size})
    return total, details


def write_ply_quantized(path: str, q: np.ndarray, qi: np.ndarray) -> None:
    n = len(q)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uint16 reflectance\n"
        "end_header\n"
    ).encode("ascii")
    rec = np.empty(
        n,
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("reflectance", "<u2")],
    )
    rec["x"] = q[:, 0].astype(np.float32)
    rec["y"] = q[:, 1].astype(np.float32)
    rec["z"] = q[:, 2].astype(np.float32)
    rec["reflectance"] = qi
    with open(path, "wb") as f:
        f.write(header)
        f.write(rec.tobytes())


def gpcc_size(ply: str, out: str) -> int:
    cmd = [
        TMC3,
        "--mode=0",
        f"--uncompressedDataPath={ply}",
        f"--compressedStreamPath={out}",
        "--mergeDuplicatedPoints=0",
        "--inputScale=1",
        "--positionQuantizationScale=1",
        "--bitdepth=16",
        "--attribute=reflectance",
    ]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-500:])
    return os.path.getsize(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=0)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(LIDAR_DIR, "*.bin")))
    if args.frames:
        files = files[: args.frames]
    results = []
    total_raw = 0
    total_ours = 0
    total_gpcc = 0
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        for i, path in enumerate(files):
            raw = open(path, "rb").read()
            a = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4)
            q, qi = quantify(a)
            widths = [4, 4, 4, 2]
            fields = [
                np.ascontiguousarray(q[:, 0]).tobytes(),
                np.ascontiguousarray(q[:, 1]).tobytes(),
                np.ascontiguousarray(q[:, 2]).tobytes(),
                np.ascontiguousarray(qi).tobytes(),
            ]
            our_payload, details = our_field_size(fields, widths)
            our_total = our_payload + 13 + 4 * 16  # compact header/field metadata
            ply = os.path.join(td, f"q_{i:04d}.ply")
            gpcc = os.path.join(td, f"q_{i:04d}.gpcc")
            write_ply_quantized(ply, q, qi)
            gpcc_bytes = gpcc_size(ply, gpcc)
            total_raw += len(raw)
            total_ours += our_total
            total_gpcc += gpcc_bytes
            results.append(
                {
                    "file": os.path.basename(path),
                    "raw_bytes": len(raw),
                    "ours_quantized_bytes": our_total,
                    "gpcc_quantized_bytes": gpcc_bytes,
                    "fields": details,
                }
            )
            if (i + 1) % 10 == 0 or i + 1 == len(files):
                print(f"processed {i + 1}/{len(files)}")
    summary = {
        "frames": len(files),
        "raw_bytes": total_raw,
        "ours_quantized_bytes": total_ours,
        "gpcc_quantized_bytes": total_gpcc,
        "ours_vs_gpcc_pct": 100.0 * (total_ours - total_gpcc) / total_gpcc,
        "seconds": time.perf_counter() - t0,
        "quantization": "1 mm integer XYZ + uint16 reflectance; both methods must be lossless on this quantized representation",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "quantized_compare_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "frames": results}, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
