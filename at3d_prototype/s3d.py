#!/usr/bin/env python3
"""Small public API for S3D 1.0.

The public interface hides profile/transform/codec details behind a single
``mode`` argument.  Raw bytes are the canonical input; NumPy arrays are
accepted as a convenience using the internal (nz, nx, ny) memory order.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import at3d as _at
import structured_engine as _engine

__all__ = ["compress", "decompress", "compress_file", "decompress_file"]

_DTYPE_NAMES = {
    "bool": "bool",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
    "float32": "float32",
    "float64": "float64",
}


def compress(
    data: Any,
    dtype: str | None = None,
    shape: tuple[int, int, int] | None = None,
    mode: str = "fast",
    *,
    archive_preset: int = 5,
    selection: str = "fast",
    fast_candidates: int = 2,
) -> bytes:
    """Compress bytes or an ndarray into an S3D V1 blob.

    For arrays the memory order is the S3D convention ``(nz, nx, ny)`` and
    ``shape`` is derived as ``(arr.shape[1], arr.shape[2], arr.shape[0])``.
    For raw bytes both ``dtype`` and ``shape=(nx, ny, nz)`` are required.
    """
    if isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data)
        if arr.ndim != 3:
            raise ValueError("S3D arrays must be 3-D")
        if dtype is None:
            dtype = _DTYPE_NAMES.get(str(arr.dtype))
            if dtype is None:
                raise ValueError(f"unsupported dtype: {arr.dtype}")
        if shape is None:
            shape = (arr.shape[1], arr.shape[2], arr.shape[0])
        raw = arr.tobytes()
    else:
        raw = bytes(data)
        if dtype is None or shape is None:
            raise ValueError("dtype and shape are required for bytes input")
    mode = mode.lower()
    if mode not in ("fast", "balanced", "archive", "archive_max", "archive_max_legacy"):
        raise ValueError(
            "mode must be fast, balanced, archive, archive_max, "
            "or archive_max_legacy"
        )
    blob, _info = _engine.compress_raw(
        raw,
        dtype,
        tuple(int(x) for x in shape),
        tuple(sorted(_engine.TRANSFORM_NAMES)),
        _at.DEFAULT_CODECS,
        selection=selection,
        fast_candidates=fast_candidates,
        profile=mode,
        archive_preset=archive_preset,
    )
    return blob


def decompress(blob: bytes) -> bytes:
    raw, _info = _engine.decompress_raw(bytes(blob))
    return raw


def compress_file(
    input_path: str,
    output_path: str,
    dtype: str,
    shape: tuple[int, int, int],
    mode: str = "fast",
    *,
    archive_preset: int = 5,
    selection: str = "fast",
    fast_candidates: int = 2,
) -> dict:
    with open(input_path, "rb") as f:
        data = f.read()
    blob = compress(
        data,
        dtype,
        shape,
        mode,
        archive_preset=archive_preset,
        selection=selection,
        fast_candidates=fast_candidates,
    )
    with open(output_path, "wb") as f:
        f.write(blob)
    return {"input": input_path, "output": output_path, "file_bytes": len(blob)}


def decompress_file(input_path: str, output_path: str) -> dict:
    with open(input_path, "rb") as f:
        blob = f.read()
    data = decompress(blob)
    with open(output_path, "wb") as f:
        f.write(data)
    return {"input": input_path, "output": output_path, "file_bytes": len(data)}
