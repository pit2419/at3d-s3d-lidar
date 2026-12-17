#!/usr/bin/env python3
"""G-PCC (TMC13) comparison harness for KITTI XYZI frames.

TMC13 is now built locally.  Standard G-PCC cannot preserve arbitrary
float32 XYZI bit patterns: positions are quantized to an integer grid and
reflectance is limited to 16-bit.  This script therefore runs a clearly
labelled *lossy reference* configuration:

    geometry: inputScale=1000 (1 mm grid)
    attribute: uint16 reflectance = round(intensity * 65535)
    attribute coding: TMC13 default, qp=0

The output is useful as a professional point-cloud-compression baseline,
but it is not a bit-exact comparison against the lossless AT3D/LASzip
extra-dimension mode.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIDAR_DIR = os.path.join(ROOT, "real_3d_data", "lidar")
DEFAULT_TMC3 = os.path.join(
    ROOT,
    "tools",
    "tmc13",
    "mpeg-pcc-tmc13-master",
    "build",
    "tmc3",
    "tmc3.exe",
)


def write_ply(path: str, points: np.ndarray) -> None:
    """Write binary PLY with float32 x,y,z and uint16 reflectance."""
    n = len(points)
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
    rec["x"] = points[:, 0]
    rec["y"] = points[:, 1]
    rec["z"] = points[:, 2]
    rec["reflectance"] = np.clip(
        np.rint(points[:, 3] * 65535.0), 0, 65535
    ).astype(np.uint16)
    with open(path, "wb") as f:
        f.write(header)
        f.write(rec.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=1, help="0 means all frames")
    ap.add_argument("--tmc3", default=DEFAULT_TMC3)
    ap.add_argument("--keep-ply", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(LIDAR_DIR, "*.bin")))
    if args.frames and args.frames > 0:
        files = files[: args.frames]
    if not os.path.exists(args.tmc3):
        raise SystemExit(f"TMC13 not found: {args.tmc3}")
    print("TMC13:", args.tmc3)

    results = []
    total_raw = 0
    total_gpcc = 0
    t0 = time.perf_counter()
    keep_dir = os.path.join(ROOT, "real_3d_data", "gpcc_ply")
    if args.keep_ply:
        os.makedirs(keep_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        for i, path in enumerate(files):
            raw = open(path, "rb").read()
            a = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4)
            ply = os.path.join(keep_dir if args.keep_ply else td, f"frame_{i:04d}.ply")
            gpcc = os.path.join(td, f"frame_{i:04d}.gpcc")
            write_ply(ply, a)
            cmd = [
                args.tmc3,
                "--mode=0",
                f"--uncompressedDataPath={ply}",
                f"--compressedStreamPath={gpcc}",
                "--mergeDuplicatedPoints=0",
                "--inputScale=1000",
                "--positionQuantizationScale=1",
                "--bitdepth=16",
                "--attribute=reflectance",
            ]
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"TMC13 failed on {path}: {r.stderr[-500:]}")
            size = os.path.getsize(gpcc)
            total_raw += len(raw)
            total_gpcc += size
            results.append({"file": os.path.basename(path), "raw_bytes": len(raw), "gpcc_bytes": size})
            if (i + 1) % 10 == 0 or i + 1 == len(files):
                print(f"encoded {i + 1}/{len(files)} frames")
    elapsed = time.perf_counter() - t0
    summary = {
        "frames": len(files),
        "raw_bytes": total_raw,
        "gpcc_lossy_reference_bytes": total_gpcc,
        "ratio": total_raw / total_gpcc if total_gpcc else 0,
        "seconds": elapsed,
        "configuration": "inputScale=1000 (1 mm), uint16 reflectance, qp=0; lossy vs original float32",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "gpcc_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "frames": results}, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
