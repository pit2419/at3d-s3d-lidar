#!/usr/bin/env python3
"""Simple HDF5 backend for S3D-compressed 3-D chunks.

This is an application-level HDF5 integration (a vlen uint8 dataset holding
S3D blobs plus JSON attributes), not a native HDF5 filter plugin.  It is
intended to validate the dataset/chunk interface and metadata contract.
"""

from __future__ import annotations

import json

import h5py
import numpy as np

import at3d as at
import structured_engine as s3d


def write_hdf5(
    path: str,
    data: np.ndarray,
    chunk_shape: tuple[int, int, int],
    transforms: tuple[str, ...] | None = None,
    codecs: tuple[str, ...] | None = None,
    selection: str = "fast",
    fast_candidates: int = 2,
    profile: str = "fast",
) -> None:
    if data.ndim != 3:
        raise ValueError("only 3-D arrays are supported")
    if transforms is None:
        transforms = tuple(s3d.TRANSFORM_NAMES.values())
    if codecs is None:
        codecs = ("zlib", "lzma", "zstd")
    dtype_name = str(data.dtype)
    transform_ids = tuple(s3d.TRANSFORM_VALUES[x.upper()] for x in transforms)
    codec_ids = tuple(at.CODEC_IDS[x.lower()] for x in codecs)
    shape = tuple(int(x) for x in data.shape)
    chunk_shape = tuple(int(x) for x in chunk_shape)
    if any(c <= 0 for c in chunk_shape):
        raise ValueError("chunk shape must be positive")

    # Pad to whole chunks so every encoded chunk has the configured shape.
    pad_shape = tuple(
        ((shape[i] + chunk_shape[i] - 1) // chunk_shape[i]) * chunk_shape[i]
        for i in range(3)
    )
    padded = np.zeros(pad_shape, dtype=data.dtype)
    padded[: shape[0], : shape[1], : shape[2]] = data
    blobs = []
    for z in range(0, pad_shape[2], chunk_shape[2]):
        for y in range(0, pad_shape[1], chunk_shape[1]):
            for x in range(0, pad_shape[0], chunk_shape[0]):
                chunk = np.ascontiguousarray(
                    padded[x:x + chunk_shape[0], y:y + chunk_shape[1], z:z + chunk_shape[2]]
                )
                blob, _ = s3d.compress_raw(
                    chunk.tobytes(),
                    dtype_name,
                    chunk_shape,
                    transform_ids,
                    codec_ids,
                    selection=selection,
                    fast_candidates=fast_candidates,
                    profile=profile,
                )
                blobs.append(np.frombuffer(blob, dtype=np.uint8))

    meta = {
        "shape": list(shape),
        "dtype": dtype_name,
        "chunk_shape": list(chunk_shape),
        "transforms": list(transforms),
        "codecs": list(codecs),
        "selection": selection,
        "fast_candidates": fast_candidates,
        "profile": profile,
    }
    with h5py.File(path, "w") as f:
        f.attrs["s3d_meta"] = json.dumps(meta)
        ds = f.create_dataset("chunks", shape=(len(blobs),), dtype=h5py.vlen_dtype(np.uint8))
        for i, blob in enumerate(blobs):
            ds[i] = blob


def read_hdf5(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["s3d_meta"])
        shape = tuple(meta["shape"])
        dtype = np.dtype(meta["dtype"])
        chunk_shape = tuple(meta["chunk_shape"])
        blobs = [np.asarray(b, dtype=np.uint8).tobytes() for b in f["chunks"][()]]
    pad_shape = tuple(
        ((shape[i] + chunk_shape[i] - 1) // chunk_shape[i]) * chunk_shape[i]
        for i in range(3)
    )
    padded = np.zeros(pad_shape, dtype=dtype)
    index = 0
    for z in range(0, pad_shape[2], chunk_shape[2]):
        for y in range(0, pad_shape[1], chunk_shape[1]):
            for x in range(0, pad_shape[0], chunk_shape[0]):
                raw, _ = s3d.decompress_raw(blobs[index])
                index += 1
                padded[x:x + chunk_shape[0], y:y + chunk_shape[1], z:z + chunk_shape[2]] = (
                    np.frombuffer(raw, dtype=dtype).reshape(chunk_shape)
                )
    return padded[: shape[0], : shape[1], : shape[2]].copy()
