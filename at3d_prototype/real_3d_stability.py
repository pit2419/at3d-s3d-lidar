#!/usr/bin/env python3
"""Multi-sample real 3-D stability benchmark.

Covers:
  * medical: skimage brain + OpenMind MRI NIfTI volumes
  * microscopy: cells3d and kidney channel volumes
  * 3-D scan: ModelNet32 voxelized object test samples

For each large volume it compares plain codecs, forced Byte Shuffle, and
the full S3D candidate set.  For ModelNet it reports aggregate statistics
over a deterministic sample of test volumes.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time

import numpy as np

import at3d as at
import structured_engine as s3d

try:
    import nibabel as nib
except ImportError:
    nib = None


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "real_3d_data")


def _shape_external(arr: np.ndarray) -> tuple[int, int, int]:
    # structured_engine reshapes raw C-order bytes to (nz, nx, ny); passing
    # (dim1, dim2, dim0) preserves source flat order without a transpose.
    return (arr.shape[1], arr.shape[2], arr.shape[0])


def load_large_cases():
    cases = []
    # scikit-image cached arrays: source shape (z, [c], y, x)
    brain = np.load(os.path.join(DATA, "brain.npy"))
    cases.append(("brain", brain, "medical", "uint16"))

    for name in ("sub-04_inplaneT2", "sub-04_T1w", "sub-control17_T1w"):
        if nib is None:
            break
        p = os.path.join(DATA, "extra", name + ".nii.gz")
        img = nib.load(p)
        arr = np.asanyarray(img.dataobj)
        if arr.ndim == 4 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 3:
            continue
        cases.append((name, arr, "medical", str(arr.dtype)))

    cells = np.load(os.path.join(DATA, "cells3d.npy"))
    for ch in range(cells.shape[1]):
        cases.append((f"cells3d_ch{ch}", cells[:, ch, :, :], "microscopy", "uint16"))

    kidney = np.load(os.path.join(DATA, "kidney.npy"))
    for ch in range(kidney.shape[3]):
        cases.append((f"kidney_ch{ch}", kidney[:, :, :, ch], "microscopy", "uint16"))
    return cases


def load_modelnet(limit: int, seed: int = 20261217):
    path = os.path.join(DATA, "extra", "modelnet32.npz")
    z = np.load(path, allow_pickle=True)
    grids = z["test_grids"][..., 0]  # (N, 32, 32, 32)
    labels = z["test_labels"]
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(grids), size=min(limit, len(grids)), replace=False)
    cases = []
    for i in sorted(int(x) for x in indices):
        # Use bool occupancy: this is a natural 1-bit voxel representation.
        arr = grids[i].astype(np.bool_)
        cases.append((f"modelnet32_{i:04d}", arr, "scan", "bool"))
    return cases


def plain_best(raw: bytes, codecs: tuple[int, ...]) -> int:
    options = [len(raw)] + [len(at.encode_payload(raw, c)) for c in codecs]
    return min(options)


def forced_byte_shuffle_total(raw: bytes, dtype_name: str, codecs: tuple[int, ...]) -> int:
    itemsize = np.dtype(dtype_name).itemsize
    shuffled = s3d.byte_shuffle(raw, itemsize)
    payload = min(len(at.encode_payload(shuffled, c)) for c in codecs)
    return s3d.HEADER_STRUCT.size + payload


def evaluate_volume(
    name: str,
    category: str,
    arr: np.ndarray,
    dtype_name: str,
    codecs: tuple[int, ...],
    transforms: tuple[int, ...],
):
    shape = _shape_external(arr)
    raw = np.ascontiguousarray(arr).tobytes()
    t0 = time.perf_counter()
    blob, info = s3d.compress_raw(raw, dtype_name, shape, transforms, codecs)
    t1 = time.perf_counter()
    restored, _ = s3d.decompress_raw(blob)
    t2 = time.perf_counter()
    plain = plain_best(raw, codecs)
    bs_total = forced_byte_shuffle_total(raw, dtype_name, codecs)
    result = {
        "name": name,
        "category": category,
        "dtype": dtype_name,
        "shape": list(shape),
        "raw_bytes": len(raw),
        "plain_bytes": plain,
        "byte_shuffle_bytes": bs_total,
        "byte_shuffle_gain_pct": 100.0 * (plain - bs_total) / plain if plain else 0.0,
        "s3d_bytes": len(blob),
        "s3d_gain_pct": 100.0 * (plain - len(blob)) / plain if plain else 0.0,
        "s3d_transform": info["transform"],
        "s3d_codec": info["codec"],
        "lossless": restored == raw,
        "encode_seconds": t1 - t0,
        "decode_seconds": t2 - t1,
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelnet-count", type=int, default=160)
    ap.add_argument("--json-out", default=os.path.join(ROOT, "at3d_prototype", "real_3d_stability_report.json"))
    args = ap.parse_args()

    codecs = tuple(
        c for c in (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD) if c in at.CODEC_NAMES
    )
    transforms = tuple(sorted(s3d.TRANSFORM_NAMES))

    large = load_large_cases()
    results = []
    print("=== large real volumes ===")
    print("name                     cat         raw       plain   byteshuf   s3d       bs_gain  s3d_gain  chosen")
    for name, arr, category, dtype in large:
        r = evaluate_volume(name, category, arr, dtype, codecs, transforms)
        results.append(r)
        print(
            f"{name:24s} {category:10s} {r['raw_bytes']:9d} {r['plain_bytes']:9d} "
            f"{r['byte_shuffle_bytes']:9d} {r['s3d_bytes']:9d} "
            f"{r['byte_shuffle_gain_pct']:8.2f}% {r['s3d_gain_pct']:8.2f}% "
            f"{r['s3d_transform']}+{r['s3d_codec']} "
            f"ok={r['lossless']}"
        )

    # Precompute ModelNet sample; avoid printing every row.
    model_cases = load_modelnet(args.modelnet_count)
    print(f"\n=== 3-D scan voxel sample: ModelNet32, {len(model_cases)} objects ===")
    scan_rows = []
    for name, arr, category, dtype in model_cases:
        r = evaluate_volume(name, category, arr, dtype, codecs, transforms)
        scan_rows.append(r)
    # Aggregate results: all objects have the same raw size (32^3 bytes).
    total_raw = sum(r["raw_bytes"] for r in scan_rows)
    total_plain = sum(r["plain_bytes"] for r in scan_rows)
    total_bs = sum(r["byte_shuffle_bytes"] for r in scan_rows)
    total_s3d = sum(r["s3d_bytes"] for r in scan_rows)
    chosen = collections.Counter(r["s3d_transform"] for r in scan_rows)
    bs_wins = sum(1 for r in scan_rows if r["byte_shuffle_bytes"] < r["plain_bytes"])
    s3d_wins = sum(1 for r in scan_rows if r["s3d_bytes"] < r["plain_bytes"])
    aggregate = {
        "category": "scan",
        "sample_count": len(scan_rows),
        "raw_bytes": total_raw,
        "plain_bytes": total_plain,
        "byte_shuffle_bytes": total_bs,
        "byte_shuffle_gain_pct": 100.0 * (total_plain - total_bs) / total_plain,
        "s3d_bytes": total_s3d,
        "s3d_gain_pct": 100.0 * (total_plain - total_s3d) / total_plain,
        "byte_shuffle_win_count": bs_wins,
        "s3d_win_count": s3d_wins,
        "chosen": dict(chosen),
        "all_lossless": all(r["lossless"] for r in scan_rows),
    }
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print("\nModelNet per-object transform wins:", dict(chosen))
    print(
        f"Byte Shuffle improved {bs_wins}/{len(scan_rows)} objects; "
        f"S3D improved {s3d_wins}/{len(scan_rows)} objects."
    )

    report = {
        "large_volumes": results,
        "modelnet32_sample": aggregate,
        "modelnet32_rows": scan_rows,
    }
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("report:", args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
