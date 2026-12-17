#!/usr/bin/env python3
"""Benchmark S3D on real 3-D datasets downloaded via scikit-image.

Datasets:
  brain       (10,256,256) uint16 CT-like volume from UNC volume rendering set
  cells3d     (60,2,256,256) uint16 fluorescence microscopy, two channels
  kidney      (16,512,512,3) uint16 confocal fluorescence, three channels

Raw .npy files are expected in ../real_3d_data relative to this script.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import at3d as at
import structured_engine as s3d


def load_cases(names: list[str] | None = None):
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "real_3d_data")
    cases = []
    if not names or "brain" in names:
        arr = np.load(os.path.join(root, "brain.npy"))
        cases.append(("brain", arr, (arr.shape[1], arr.shape[2], arr.shape[0]), "uint16"))
    if not names or "cells3d" in names:
        arr = np.load(os.path.join(root, "cells3d.npy"))
        for ch in range(arr.shape[1]):
            vol = arr[:, ch, :, :]
            cases.append((f"cells3d_ch{ch}", vol, (vol.shape[1], vol.shape[2], vol.shape[0]), "uint16"))
    if not names or "kidney" in names:
        arr = np.load(os.path.join(root, "kidney.npy"))
        for ch in range(arr.shape[3]):
            vol = arr[:, :, :, ch]
            cases.append((f"kidney_ch{ch}", vol, (vol.shape[1], vol.shape[2], vol.shape[0]), "uint16"))
    return cases


def plain_best(data: bytes, codecs: tuple[int, ...]) -> int:
    options = [len(data)]
    for codec in codecs:
        options.append(len(at.encode_payload(data, codec)))
    return min(options)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", choices=None, help="brain, cells3d, kidney (default all)")
    ap.add_argument("--json-out")
    args = ap.parse_args()
    names = [n for n in args.datasets if n] or None
    codecs = tuple(c for c in (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD) if c in at.CODEC_NAMES)
    transforms = tuple(sorted(s3d.TRANSFORM_NAMES))
    results = []
    print("dataset              raw        plain      s3d        ratio  transform      codec  enc_s  dec_s  ok")
    for name, vol, shape, dtype_name in load_cases(names):
        raw = np.ascontiguousarray(vol).tobytes()
        t0 = time.perf_counter()
        blob, info = s3d.compress_raw(raw, dtype_name, shape, transforms, codecs)
        t1 = time.perf_counter()
        restored, _ = s3d.decompress_raw(blob)
        t2 = time.perf_counter()
        plain = plain_best(raw, codecs)
        ok = restored == raw
        ratio = len(raw) / len(blob) if blob else 0
        print(
            f"{name:20s} {len(raw):9d} {plain:10d} {len(blob):10d} {ratio:7.3f}  "
            f"{info['transform']:13s} {info['codec']:5s} {t1-t0:6.2f} {t2-t1:6.2f}  {ok}"
        )
        results.append(
            {
                "dataset": name,
                "raw_bytes": len(raw),
                "plain_bytes": plain,
                "s3d_bytes": len(blob),
                "ratio": ratio,
                "transform": info["transform"],
                "codec": info["codec"],
                "encode_seconds": t1 - t0,
                "decode_seconds": t2 - t1,
                "lossless": ok,
            }
        )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
