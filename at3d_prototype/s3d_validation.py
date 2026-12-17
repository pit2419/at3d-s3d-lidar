#!/usr/bin/env python3
"""Held-out validation and transform-ablation experiments for S3D."""

from __future__ import annotations

import json
import os
import time
import zlib

import numpy as np
import nibabel as nib

import at3d as at
import s3d
import structured_engine as engine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _nibabel_volumes():
    base = os.path.join(os.path.dirname(nib.__file__), "tests", "data")
    specs = [
        ("anatomical.nii", None),
        ("example4d.nii.gz", 0),
        ("reoriented_anat_moved.nii", None),
        ("resampled_anat_moved.nii", None),
    ]
    out = []
    for name, volume_index in specs:
        path = os.path.join(base, name)
        img = nib.load(path)
        arr = np.asarray(img.dataobj)
        if arr.ndim == 4 and volume_index is not None:
            arr = arr[..., volume_index]
        if arr.ndim != 3:
            continue
        dt = np.dtype(img.get_data_dtype()).newbyteorder("<")
        arr = np.ascontiguousarray(arr.astype(dt))
        out.append((name, arr))
    return out


def heldout_benchmark():
    rows = []
    for name, arr in _nibabel_volumes():
        shape = (arr.shape[1], arr.shape[2], arr.shape[0])
        raw = arr.tobytes()
        row = {"name": name, "shape": list(shape), "dtype": str(arr.dtype), "raw_bytes": len(raw)}
        for profile in ("fast", "balanced", "archive", "archive_max"):
            t0 = time.perf_counter()
            blob, info = engine.compress_raw(
                raw,
                str(arr.dtype),
                shape,
                tuple(sorted(engine.TRANSFORM_NAMES)),
                at.DEFAULT_CODECS,
                selection="fast",
                profile=profile,
                archive_preset=5,
            )
            dt = time.perf_counter() - t0
            decoded, _ = engine.decompress_raw(blob)
            row[profile] = {
                "bytes": len(blob),
                "seconds": dt,
                "lossless": decoded == raw,
                "transform": info["transform"],
                "codec": info["codec"],
            }
        rows.append(row)
    return rows


def ablation_large():
    import real_3d_stability as r3s

    vols = r3s.load_large_cases()
    transforms = tuple(sorted(engine.TRANSFORM_NAMES))
    rows = []
    for name, arr, category, dtype_name in vols:
        shape = r3s._shape_external(arr)
        raw = np.ascontiguousarray(arr).tobytes()
        dtype = engine.DTYPES[dtype_name][1]
        internal = np.frombuffer(raw, dtype=dtype).reshape(shape[2], shape[0], shape[1]).copy()
        row = {"name": name, "raw_bytes": len(raw)}
        for transform in transforms:
            t0 = time.perf_counter()
            transformed = engine.apply_transform(internal, transform)
            if transformed is None:
                continue
            payload = at.encode_payload(transformed, at.CODEC_ZSTD)
            header = engine.HEADER_STRUCT.pack(
                engine.MAGIC,
                engine.VERSION,
                engine.DTYPES[dtype_name][0],
                transform,
                at.CODEC_ZSTD,
                shape[0],
                shape[1],
                shape[2],
                len(raw),
                len(payload),
                zlib.crc32(raw) & 0xFFFFFFFF,
            )
            blob = header + payload
            decoded, _ = engine.decompress_raw(blob)
            row[engine.TRANSFORM_NAMES[transform]] = {
                "bytes": len(blob),
                "lossless": decoded == raw,
                "seconds": time.perf_counter() - t0,
            }
        rows.append(row)
    return rows


def main() -> int:
    held = heldout_benchmark()
    ablation = ablation_large()
    report = {"heldout": held, "ablation_zstd3": ablation}
    out = os.path.join(ROOT, "at3d_prototype", "s3d_validation_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
