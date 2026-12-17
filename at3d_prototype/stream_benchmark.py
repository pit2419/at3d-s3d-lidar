#!/usr/bin/env python3
"""Large-file streaming benchmark: >512 MiB input, blockwise path, memory peak."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AT3D = os.path.join(ROOT, "at3d_prototype", "at3d.py")
SIZE_MIB = 640


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_measured(cmd: list[str], stdout_path: str) -> tuple[int, float, float]:
    with open(stdout_path, "wb") as out:
        p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.PIPE)
        peak = 0
        t0 = time.perf_counter()
        while p.poll() is None:
            try:
                peak = max(peak, psutil.Process(p.pid).memory_info().rss)
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.01)
        _ = p.communicate()
        elapsed = time.perf_counter() - t0
    return p.returncode, elapsed, peak


def main() -> int:
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        src = os.path.join(td, "big.bin")
        comp = os.path.join(td, "big.at3d")
        dec = os.path.join(td, "big.dec")
        with open(src, "wb") as f:
            f.truncate(SIZE_MIB * 1024 * 1024)
        t0 = time.perf_counter()
        rc_c, enc_time, enc_peak = run_measured(
            [
                sys.executable,
                AT3D,
                "compress",
                src,
                comp,
                "--modes",
                "NONE_FILTER",
                "--codecs",
                "zstd",
                "--selection",
                "fast",
                "--json",
            ],
            os.path.join(td, "compress.json"),
        )
        if rc_c != 0:
            raise SystemExit(f"compress failed: {rc_c}")
        rc_d, dec_time, dec_peak = run_measured(
            [sys.executable, AT3D, "decompress", comp, dec],
            os.path.join(td, "decompress.json"),
        )
        if rc_d != 0:
            raise SystemExit(f"decompress failed: {rc_d}")
        src_hash = sha256(src)
        dec_hash = sha256(dec)
        report = {
            "input_bytes": os.path.getsize(src),
            "compressed_bytes": os.path.getsize(comp),
            "output_bytes": os.path.getsize(dec),
            "compress_seconds": enc_time,
            "decompress_seconds": dec_time,
            "compress_peak_rss_mb": enc_peak / 1048576,
            "decompress_peak_rss_mb": dec_peak / 1048576,
            "sha256_match": src_hash == dec_hash,
            "whole_file_threshold_mb": 512,
            "note": "640 MiB input is above the 512 MiB whole-file threshold, so the blockwise streaming path is used",
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        out = os.path.join(ROOT, "at3d_prototype", "stream_report.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
