#!/usr/bin/env python3
"""S3D prototype: structured 3-D numeric volume compression.

This is the "structured 3-D data" engine from the dual-engine design.  It
operates on raw numeric arrays (not arbitrary file bytes) and tries:

    NONE
    BYTE_SHUFFLE
    BITSHUFFLE
    LORENZO_3D      (causal 3-D Lorenzo predictor, integer dtypes only)
    SPARSE          (coordinate list for mostly-zero arrays)

Every transform is reversible.  The smallest transformed payload after a
standard codec is selected.  This module is intentionally separate from the
main AT3D file container while the interfaces are being evaluated.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import zlib

import numpy as np

import at3d as at

try:
    from numba import njit

    @njit(cache=True)
    def _lorenzo3d_inverse_numba(residual: np.ndarray) -> np.ndarray:
        nz, nx, ny = residual.shape
        out = np.zeros((nz, nx, ny), dtype=np.int64)
        for z in range(nz):
            for x in range(nx):
                for y in range(ny):
                    p = 0
                    if x > 0:
                        p += out[z, x - 1, y]
                    if y > 0:
                        p += out[z, x, y - 1]
                    if z > 0:
                        p += out[z - 1, x, y]
                    if x > 0 and y > 0:
                        p -= out[z, x - 1, y - 1]
                    if x > 0 and z > 0:
                        p -= out[z - 1, x - 1, y]
                    if y > 0 and z > 0:
                        p -= out[z - 1, x, y - 1]
                    if x > 0 and y > 0 and z > 0:
                        p += out[z - 1, x - 1, y - 1]
                    out[z, x, y] = residual[z, x, y] + p
        return out

    @njit(cache=True)
    def _lorenzo3d_forward_numba(a: np.ndarray) -> np.ndarray:
        nz, nx, ny = a.shape
        out = np.empty((nz, nx, ny), dtype=np.int64)
        for z in range(nz):
            for x in range(nx):
                for y in range(ny):
                    p = 0
                    if x > 0:
                        p += a[z, x - 1, y]
                    if y > 0:
                        p += a[z, x, y - 1]
                    if z > 0:
                        p += a[z - 1, x, y]
                    if x > 0 and y > 0:
                        p -= a[z, x - 1, y - 1]
                    if x > 0 and z > 0:
                        p -= a[z - 1, x - 1, y]
                    if y > 0 and z > 0:
                        p -= a[z - 1, x, y - 1]
                    if x > 0 and y > 0 and z > 0:
                        p += a[z - 1, x - 1, y - 1]
                    out[z, x, y] = a[z, x, y] - p
        return out

    @njit(cache=True)
    def _bitshuffle_numba(raw: np.ndarray) -> np.ndarray:
        n, elem_size = raw.shape
        out = np.zeros(n * elem_size, dtype=np.uint8)
        for i in range(n):
            for b in range(elem_size * 8):
                if (raw[i, b >> 3] >> (b & 7)) & 1:
                    pos = b * n + i
                    out[pos >> 3] |= 1 << (pos & 7)
        return out

    @njit(cache=True)
    def _bitunshuffle_numba(data: np.ndarray, n: int, elem_size: int) -> np.ndarray:
        out = np.zeros((n, elem_size), dtype=np.uint8)
        for b in range(elem_size * 8):
            for i in range(n):
                pos = b * n + i
                if (data[pos >> 3] >> (pos & 7)) & 1:
                    out[i, b >> 3] |= 1 << (b & 7)
        return out

    HAS_NUMBA = True
except Exception:  # pragma: no cover
    _lorenzo3d_forward_numba = None
    _lorenzo3d_inverse_numba = None
    _bitshuffle_numba = None
    _bitunshuffle_numba = None
    HAS_NUMBA = False

MAGIC = b"S3D1"
VERSION = 1

# magic, version, dtype, transform, codec, nx, ny, nz, original_bytes,
# payload_len, crc32
HEADER_STRUCT = struct.Struct("<4sBBBBIIIQQI")

DTYPES = {
    "bool": (0, np.dtype(np.bool_)),
    "uint8": (1, np.dtype(np.uint8)),
    "int16": (2, np.dtype("<i2")),
    "uint16": (3, np.dtype("<u2")),
    "int32": (4, np.dtype("<i4")),
    "uint32": (5, np.dtype("<u4")),
    "int64": (6, np.dtype("<i8")),
    "uint64": (7, np.dtype("<u8")),
    "float32": (8, np.dtype("<f4")),
    "float64": (9, np.dtype("<f8")),
}
DTYPE_BY_CODE = {code: (name, dtype) for name, (code, dtype) in DTYPES.items()}
DTYPE_CODE = {name: code for name, (code, _) in DTYPES.items()}

TRANSFORM_NAMES = {
    0: "NONE",
    1: "BYTE_SHUFFLE",
    2: "BITSHUFFLE",
    3: "LORENZO_3D",
    4: "SPARSE",
}
TRANSFORM_VALUES = {name: code for code, name in TRANSFORM_NAMES.items()}

LORENZO_RESIDUAL_DTYPE = {
    1: np.dtype("<i2"),
    2: np.dtype("<i4"),
    4: np.dtype("<i8"),
}


def parse_shape(text: str) -> tuple[int, int, int]:
    parts = [
        int(p)
        for p in text.replace("X", "x").replace("x", ",").split(",")
        if p.strip()
    ]
    if len(parts) != 3 or any(v <= 0 for v in parts):
        raise argparse.ArgumentTypeError("shape must be positive NX,NY,NZ")
    return parts[0], parts[1], parts[2]


# ---------------------------------------------------------------------------
# byte shuffle / bitshuffle
# ---------------------------------------------------------------------------


def byte_shuffle(data: bytes, elem_size: int) -> bytes:
    if elem_size <= 1:
        return data
    if len(data) % elem_size:
        raise ValueError("data length is not a multiple of element size")
    arr = np.frombuffer(data, dtype=np.uint8).reshape(-1, elem_size)
    return np.ascontiguousarray(arr.T).tobytes()


def byte_unshuffle(data: bytes, elem_size: int) -> bytes:
    if elem_size <= 1:
        return data
    if len(data) % elem_size:
        raise ValueError("data length is not a multiple of element size")
    arr = np.frombuffer(data, dtype=np.uint8).reshape(elem_size, -1)
    return np.ascontiguousarray(arr.T).tobytes()


def bitshuffle(data: bytes, elem_size: int) -> bytes:
    if len(data) % elem_size:
        raise ValueError("data length is not a multiple of element size")
    if HAS_NUMBA:
        n_elements = len(data) // elem_size
        raw = np.frombuffer(data, dtype=np.uint8).reshape(n_elements, elem_size)
        return _bitshuffle_numba(raw).tobytes()
    n_elements = len(data) // elem_size
    arr = np.frombuffer(data, dtype=np.uint8).reshape(n_elements, elem_size)
    bits = np.unpackbits(arr, axis=1, bitorder="little")  # (N, E*8)
    transposed = bits.T.reshape(-1)
    return np.packbits(transposed, bitorder="little").tobytes()


def bitunshuffle(data: bytes, elem_size: int) -> bytes:
    if len(data) % elem_size:
        raise ValueError("data length is not a multiple of element size")
    n_elements = len(data) // elem_size
    if HAS_NUMBA:
        raw = np.frombuffer(data, dtype=np.uint8)
        return _bitunshuffle_numba(raw, n_elements, elem_size).tobytes()
    bit_width = elem_size * 8
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    if bits.size != bit_width * n_elements:
        raise ValueError("bitshuffle payload has wrong size")
    mat = bits.reshape(bit_width, n_elements).T
    return np.packbits(mat, axis=1, bitorder="little").tobytes()


def byte_shuffle_array(arr: np.ndarray) -> bytes:
    """Byte shuffle directly from a contiguous array without a bytes copy."""
    a = np.ascontiguousarray(arr)
    if a.dtype.itemsize <= 1:
        return a.tobytes()
    raw = a.reshape(-1).view(np.uint8).reshape(-1, a.dtype.itemsize)
    return np.ascontiguousarray(raw.T).tobytes()


def bitshuffle_array(arr: np.ndarray) -> bytes:
    """Bitshuffle from an array view; avoids an input tobytes() copy."""
    a = np.ascontiguousarray(arr)
    elem_size = a.dtype.itemsize
    n_elements = a.size
    raw = a.reshape(-1).view(np.uint8).reshape(n_elements, elem_size)
    if HAS_NUMBA:
        return _bitshuffle_numba(raw).tobytes()
    bits = np.unpackbits(raw, axis=1, bitorder="little")
    return np.packbits(bits.T.reshape(-1), bitorder="little").tobytes()


# ---------------------------------------------------------------------------
# 3-D Lorenzo predictor
# ---------------------------------------------------------------------------


def _shifted(arr: np.ndarray, axes: set[int]) -> np.ndarray:
    out = np.zeros_like(arr)
    src = []
    dst = []
    for axis in range(3):
        if axis in axes:
            src.append(slice(None, -1))
            dst.append(slice(1, None))
        else:
            src.append(slice(None))
            dst.append(slice(None))
    out[tuple(dst)] = arr[tuple(src)]
    return out


def lorenzo3d_forward(arr: np.ndarray) -> np.ndarray | None:
    """Encode a 3-D integer array into Lorenzo residuals.

    Grid shape is (nz, nx, ny); x axis is 1, y axis is 2, z axis is 0.
    Missing neighbours at the lower boundary are treated as zero.
    """
    if arr.dtype.kind not in "iu":
        return None
    if arr.dtype.itemsize not in LORENZO_RESIDUAL_DTYPE:
        return None
    if HAS_NUMBA:
        residual = _lorenzo3d_forward_numba(arr.astype(np.int64, copy=False))
        return residual.astype(LORENZO_RESIDUAL_DTYPE[arr.dtype.itemsize])
    a = arr.astype(np.int64)
    p = (
        _shifted(a, {1})
        + _shifted(a, {2})
        + _shifted(a, {0})
        - _shifted(a, {1, 2})
        - _shifted(a, {0, 1})
        - _shifted(a, {0, 2})
        + _shifted(a, {0, 1, 2})
    )
    residual = a - p
    return residual.astype(LORENZO_RESIDUAL_DTYPE[arr.dtype.itemsize])


def lorenzo3d_inverse(
    residual: np.ndarray, shape: tuple[int, int, int], dtype: np.dtype
) -> np.ndarray:
    if HAS_NUMBA and residual.shape == shape:
        r64 = residual.astype(np.int64, copy=False)
        return _lorenzo3d_inverse_numba(r64).astype(dtype)
    nz, nx, ny = shape
    r = residual.astype(np.int64)
    out = np.zeros((nz, nx, ny), dtype=np.int64)
    for z in range(nz):
        for x in range(nx):
            for y in range(ny):
                p = 0
                if x > 0:
                    p += int(out[z, x - 1, y])
                if y > 0:
                    p += int(out[z, x, y - 1])
                if z > 0:
                    p += int(out[z - 1, x, y])
                if x > 0 and y > 0:
                    p -= int(out[z, x - 1, y - 1])
                if x > 0 and z > 0:
                    p -= int(out[z - 1, x - 1, y])
                if y > 0 and z > 0:
                    p -= int(out[z - 1, x, y - 1])
                if x > 0 and y > 0 and z > 0:
                    p += int(out[z - 1, x - 1, y - 1])
                out[z, x, y] = r[z, x, y] + p
    return out.astype(dtype)


# ---------------------------------------------------------------------------
# sparse coordinate encoding
# ---------------------------------------------------------------------------


def _write_varint(value: int, out: bytearray) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    value = 0
    while pos < len(data):
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint is too long")
    raise ValueError("truncated varint")


def sparse_encode(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr).reshape(-1)
    indices = np.flatnonzero(flat)
    payload = bytearray(struct.pack("<I", int(indices.size)))
    prev = 0
    for idx in indices:
        cur = int(idx)
        _write_varint(cur - prev, payload)
        prev = cur
    if arr.dtype != np.dtype(np.bool_):
        payload.extend(flat[indices].tobytes())
    return bytes(payload)


def sparse_decode(payload: bytes, shape: tuple[int, int, int], dtype: np.dtype) -> np.ndarray:
    if len(payload) < 4:
        raise ValueError("sparse payload too short")
    count = struct.unpack_from("<I", payload, 0)[0]
    total = int(shape[0]) * int(shape[1]) * int(shape[2])
    pos = 4
    flat = np.zeros(total, dtype=dtype)
    indices = np.empty(count, dtype=np.int64)
    cur = 0
    for k in range(count):
        delta, pos = _read_varint(payload, pos)
        cur += delta
        if cur >= total:
            raise ValueError("sparse index out of range")
        indices[k] = cur
    if dtype == np.dtype(np.bool_):
        flat[indices] = True
    else:
        values = np.frombuffer(payload, dtype=dtype, count=count, offset=pos)
        if values.size != count:
            raise ValueError("sparse values are truncated")
        flat[indices] = values
    return flat.reshape(shape)


# ---------------------------------------------------------------------------
# transform dispatch
# ---------------------------------------------------------------------------


def apply_transform(arr: np.ndarray, transform: int) -> bytes | None:
    if transform == 0:
        return np.ascontiguousarray(arr).tobytes()
    if transform == 1:
        return byte_shuffle_array(arr)
    if transform == 2:
        return bitshuffle_array(arr)
    if transform == 3:
        residual = lorenzo3d_forward(arr)
        return None if residual is None else np.ascontiguousarray(residual).tobytes()
    if transform == 4:
        return sparse_encode(arr)
    raise ValueError(f"unknown transform: {transform}")


def _ranking_sample(arr: np.ndarray, target_bytes: int) -> np.ndarray | None:
    """Return bounded, spatially spread z-layers for cheap candidate ranking."""
    if target_bytes <= 0 or arr.nbytes <= target_bytes * 2:
        return None
    nz, nx, ny = arr.shape
    layer_bytes = max(1, nx * ny * arr.dtype.itemsize)
    count = max(1, min(nz, target_bytes // layer_bytes))
    if count >= nz:
        return None
    indices = np.linspace(0, nz - 1, num=count, dtype=np.int64)
    return np.ascontiguousarray(arr[indices])


def undo_transform(
    payload: bytes, transform: int, dtype: np.dtype, shape: tuple[int, int, int]
) -> bytes:
    if transform == 0:
        return payload
    if transform == 1:
        return byte_unshuffle(payload, dtype.itemsize)
    if transform == 2:
        return bitunshuffle(payload, dtype.itemsize)
    if transform == 3:
        res_dtype = LORENZO_RESIDUAL_DTYPE.get(dtype.itemsize)
        if res_dtype is None or dtype.kind not in "iu":
            raise ValueError("LORENZO_3D is not valid for this dtype")
        internal_shape = (shape[2], shape[0], shape[1])
        residual = np.frombuffer(payload, dtype=res_dtype)
        expected = int(shape[0]) * int(shape[1]) * int(shape[2])
        if residual.size != expected:
            raise ValueError("Lorenzo residual has wrong size")
        arr = lorenzo3d_inverse(residual.reshape(internal_shape), internal_shape, dtype)
        return np.ascontiguousarray(arr).tobytes()
    if transform == 4:
        arr = sparse_decode(payload, shape, dtype)
        return np.ascontiguousarray(arr).tobytes()
    raise ValueError(f"unknown transform: {transform}")


def compress_raw(
    data: bytes,
    dtype_name: str,
    shape: tuple[int, int, int],
    transforms: tuple[int, ...],
    codecs: tuple[int, ...],
    selection: str = "fast",
    fast_candidates: int = 2,
    profile: str = "archive",
    archive_preset: int = 5,
    ranking_sample_bytes: int = 1024 * 1024,
) -> tuple[bytes, dict]:
    if selection not in ("fast", "full"):
        raise ValueError("selection must be 'fast' or 'full'")
    if profile not in ("fast", "balanced", "archive", "archive_max", "archive_max_legacy"):
        raise ValueError(
            "profile must be 'fast', 'balanced', 'archive', 'archive_max' "
            "or 'archive_max_legacy'"
        )
    if dtype_name not in DTYPES:
        raise ValueError(f"unknown dtype: {dtype_name}")
    dtype_code, dtype = DTYPES[dtype_name]
    nx, ny, nz = shape
    expected = nx * ny * nz * dtype.itemsize
    if len(data) != expected:
        raise ValueError(f"raw size {len(data)} != shape*dtype size {expected}")
    crc = zlib.crc32(data) & 0xFFFFFFFF

    # Native fast path: use Blosc2's C-level shuffle + Zstd backend directly.
    # The S3D container remains the outer wrapper, with transform=NONE and
    # codec=BLOSC2; Blosc2's frame records its own filter/level.
    if profile in ("fast", "balanced"):
        if at.blosc2 is None:
            raise ValueError("blosc2 is required for the fast/balanced profile")
        filter_values = [at.blosc2.Filter.SHUFFLE]
        if profile == "balanced":
            filter_values.append(at.blosc2.Filter.BITSHUFFLE)
        best_payload = data
        best_codec = at.CODEC_STORE
        for filter_value in filter_values:
            payload = at.blosc2.compress(
                data,
                typesize=dtype.itemsize,
                clevel=3,
                filter=filter_value,
                codec=at.blosc2.Codec.ZSTD,
            )
            if len(payload) < len(best_payload):
                best_payload = payload
                best_codec = at.CODEC_BLOSC2
        header = HEADER_STRUCT.pack(
            MAGIC,
            VERSION,
            dtype_code,
            0,
            best_codec,
            nx,
            ny,
            nz,
            len(data),
            len(best_payload),
            crc,
        )
        info = {
            "dtype": dtype_name,
            "shape": list(shape),
            "transform": "NONE",
            "codec": at.CODEC_NAMES.get(best_codec, str(best_codec)),
            "raw_bytes": len(data),
            "packed_bytes": HEADER_STRUCT.size + len(best_payload),
            "payload_bytes": len(best_payload),
            "profile": profile,
        }
        return header + best_payload, info

    # Flat C order is z outer, x middle, y inner.  Use a read-only view:
    # transforms below never mutate the input, so a full copy is unnecessary.
    arr = np.frombuffer(data, dtype=dtype).reshape(nz, nx, ny)

    # Native archive path: rank transforms on a bounded sample, then use
    # 7-Zip's multithreaded LZMA2 backend.  archive_max evaluates two ranked
    # candidates with preset 9; archive evaluates one with the requested preset.
    if profile in ("archive", "archive_max") and at.seven_zip_available():
        candidate_transforms = [0]
        if profile == "archive":
            if 1 in transforms:
                candidate_transforms.append(1)
            if 4 in transforms:
                if arr.size < 100_000 or int(np.count_nonzero(arr)) <= int(arr.size * 0.05):
                    candidate_transforms.append(4)
        else:
            for transform in (1, 2, 3, 4):
                if transform not in transforms:
                    continue
                if transform == 4 and arr.size >= 100_000:
                    if int(np.count_nonzero(arr)) > int(arr.size * 0.35):
                        continue
                candidate_transforms.append(transform)
        sample = _ranking_sample(arr, ranking_sample_bytes)
        ranking_source = data if sample is None else sample.tobytes()
        ranked = [(0, len(zlib.compress(ranking_source, 1)))]
        for transform in candidate_transforms:
            if transform == 0:
                continue
            transformed = apply_transform(arr if sample is None else sample, transform)
            if transformed is None:
                continue
            ranked.append((transform, len(zlib.compress(transformed, 1))))
        ranked.sort(key=lambda item: item[1])
        if profile == "archive_max":
            chosen_transforms = [transform for transform, _ in ranked[:2]]
            preset = 9
        else:
            chosen_transforms = [ranked[0][0]]
            preset = archive_preset
        best_transform = 0
        best_codec = at.CODEC_STORE
        best_payload = data
        for transform in chosen_transforms:
            transformed = data if transform == 0 else apply_transform(arr, transform)
            if transformed is None:
                continue
            payload = at._seven_zip_compress(transformed, preset=preset)
            if len(payload) < len(best_payload):
                best_transform = transform
                best_codec = at.CODEC_7Z_LZMA2
                best_payload = payload
        header = HEADER_STRUCT.pack(
            MAGIC,
            VERSION,
            dtype_code,
            best_transform,
            best_codec,
            nx,
            ny,
            nz,
            len(data),
            len(best_payload),
            crc,
        )
        info = {
            "dtype": dtype_name,
            "shape": list(shape),
            "transform": TRANSFORM_NAMES.get(best_transform, "NONE"),
            "codec": at.CODEC_NAMES.get(best_codec, str(best_codec)),
            "raw_bytes": len(data),
            "packed_bytes": HEADER_STRUCT.size + len(best_payload),
            "payload_bytes": len(best_payload),
            "profile": profile,
        }
        return header + best_payload, info

    best_transform = 0
    best_codec = at.CODEC_STORE
    best_payload = data
    for codec in codecs:
        payload = at.encode_payload(data, codec)
        if len(payload) < len(best_payload):
            best_codec = codec
            best_payload = payload

    candidates: list[tuple[int, int, bytes]] = []
    for transform in transforms:
        if transform == 0:
            continue
        # Sparse coordinate lists only make sense for genuinely sparse data.
        # Avoid spending time and memory on a dense high-dimensional array.
        if transform == 4 and arr.size >= 100_000:
            if int(np.count_nonzero(arr)) > int(arr.size * 0.35):
                continue
        transformed = apply_transform(arr, transform)
        if transformed is None:
            continue
        estimate = len(zlib.compress(transformed, 1)) if selection == "fast" else 0
        candidates.append((estimate, transform, transformed))

    if selection == "fast" and candidates:
        candidates.sort(key=lambda item: item[0])
        candidates = candidates[:max(1, int(fast_candidates))]

    for _, transform, transformed in candidates:
        for codec in codecs:
            payload = at.encode_payload(transformed, codec)
            if len(payload) < len(best_payload):
                best_transform = transform
                best_codec = codec
                best_payload = payload

    header = HEADER_STRUCT.pack(
        MAGIC,
        VERSION,
        dtype_code,
        best_transform,
        best_codec,
        nx,
        ny,
        nz,
        len(data),
        len(best_payload),
        crc,
    )
    info = {
        "dtype": dtype_name,
        "shape": list(shape),
        "transform": TRANSFORM_NAMES[best_transform],
        "codec": at.CODEC_NAMES[best_codec],
        "raw_bytes": len(data),
        "packed_bytes": HEADER_STRUCT.size + len(best_payload),
        "payload_bytes": len(best_payload),
        "profile": profile,
    }
    return header + best_payload, info


def decompress_raw(blob: bytes) -> tuple[bytes, dict]:
    if len(blob) < HEADER_STRUCT.size:
        raise ValueError("S3D file is too short")
    (
        magic,
        version,
        dtype_code,
        transform,
        codec,
        nx,
        ny,
        nz,
        original_bytes,
        payload_len,
        crc,
    ) = HEADER_STRUCT.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError("bad S3D magic")
    if version != VERSION:
        raise ValueError(f"unsupported S3D version: {version}")
    if dtype_code not in DTYPE_BY_CODE:
        raise ValueError("bad dtype code")
    dtype_name, dtype = DTYPE_BY_CODE[dtype_code]
    shape = (nx, ny, nz)
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError("bad shape")
    if nx * ny * nz * dtype.itemsize != original_bytes:
        raise ValueError("shape/dtype does not match original byte count")
    payload = blob[HEADER_STRUCT.size:HEADER_STRUCT.size + payload_len]
    if len(payload) != payload_len:
        raise ValueError("truncated payload")
    decoded = at.decode_payload(payload, codec)
    data = undo_transform(decoded, transform, dtype, shape)
    if len(data) != original_bytes:
        raise ValueError(f"decoded size mismatch: {len(data)} != {original_bytes}")
    actual_crc = zlib.crc32(data) & 0xFFFFFFFF
    if actual_crc != crc:
        raise ValueError("CRC mismatch")
    info = {
        "dtype": dtype_name,
        "shape": list(shape),
        "transform": TRANSFORM_NAMES.get(transform, str(transform)),
        "codec": at.CODEC_NAMES.get(codec, str(codec)),
        "decoded_bytes": len(data),
    }
    return data, info


def compress_file(
    input_path: str,
    output_path: str,
    dtype_name: str,
    shape: tuple[int, int, int],
    transforms: tuple[int, ...] | None = None,
    codecs: tuple[int, ...] | None = None,
    selection: str = "fast",
    fast_candidates: int = 2,
    profile: str = "fast",
    archive_preset: int = 5,
) -> dict:
    if transforms is None:
        transforms = tuple(sorted(TRANSFORM_NAMES))
    if codecs is None:
        codecs = at.DEFAULT_CODECS
    with open(input_path, "rb") as fin:
        data = fin.read()
    blob, info = compress_raw(
        data,
        dtype_name,
        shape,
        transforms,
        codecs,
        selection=selection,
        fast_candidates=fast_candidates,
        profile=profile,
        archive_preset=archive_preset,
    )
    with open(output_path, "wb") as fout:
        fout.write(blob)
    info.update({"input": input_path, "output": output_path, "file_bytes": len(blob)})
    return info


def decompress_file(input_path: str, output_path: str) -> dict:
    with open(input_path, "rb") as fin:
        blob = fin.read()
    data, info = decompress_raw(blob)
    with open(output_path, "wb") as fout:
        fout.write(data)
    info.update({"input": input_path, "output": output_path})
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S3D structured 3-D numeric data prototype")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compress")
    pc.add_argument("input")
    pc.add_argument("output")
    pc.add_argument("--dtype", required=True, choices=tuple(DTYPES))
    pc.add_argument("--shape", required=True, help="NX,NY,NZ (flat C order: z,x,y)")
    pc.add_argument("--transforms", default="ALL")
    pc.add_argument("--codecs", default="auto")
    pc.add_argument("--selection", choices=("fast", "full"), default="fast")
    pc.add_argument("--fast-candidates", type=int, default=2)
    pc.add_argument(
        "--profile",
        choices=("fast", "balanced", "archive", "archive_max"),
        default="fast",
    )
    pc.add_argument("--archive-preset", type=int, choices=range(0, 10), default=5)

    pd = sub.add_parser("decompress")
    pd.add_argument("input")
    pd.add_argument("output")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "compress":
            shape = parse_shape(args.shape)
            if args.transforms.strip().upper() == "ALL":
                transforms = tuple(sorted(TRANSFORM_NAMES))
            else:
                transforms = tuple(
                    TRANSFORM_VALUES[p.strip().upper()]
                    for p in args.transforms.split(",")
                    if p.strip()
                )
            if args.codecs.strip().lower() == "auto":
                codecs = at.DEFAULT_CODECS
            else:
                codecs = tuple(
                    at.CODEC_IDS[p.strip().lower()]
                    for p in args.codecs.split(",")
                    if p.strip()
                )
            info = compress_file(
                args.input,
                args.output,
                args.dtype,
                shape,
                transforms,
                codecs,
                selection=args.selection,
                fast_candidates=args.fast_candidates,
                profile=args.profile,
                archive_preset=args.archive_preset,
            )
            print(json.dumps(info, ensure_ascii=False, indent=2))
        elif args.cmd == "decompress":
            info = decompress_file(args.input, args.output)
            print(json.dumps(info, ensure_ascii=False, indent=2))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
