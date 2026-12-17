#!/usr/bin/env python3
"""Independent decoder for the frozen S3D V1 format.

This module intentionally does not import structured_engine or at3d.  It is a
second implementation of the on-disk specification used to catch accidental
encoder/decoder coupling.
"""

from __future__ import annotations

import lzma as _lzma
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

MAGIC = b"S3D1"
VERSION = 1
HEADER = struct.Struct("<4sBBBBIIIQQI")
STREAM_MAGIC = b"S3S1"
STREAM_VERSION = 1
STREAM_HEADER = struct.Struct("<4sBBIIIIQI")

DTYPES = {
    0: ("bool", np.dtype(np.bool_)),
    1: ("uint8", np.dtype("u1")),
    2: ("int16", np.dtype("<i2")),
    3: ("uint16", np.dtype("<u2")),
    4: ("int32", np.dtype("<i4")),
    5: ("uint32", np.dtype("<u4")),
    6: ("int64", np.dtype("<i8")),
    7: ("uint64", np.dtype("<u8")),
    8: ("float32", np.dtype("<f4")),
    9: ("float64", np.dtype("<f8")),
}

LORENZO_RESIDUAL = {
    1: np.dtype("<i2"),
    2: np.dtype("<i4"),
    4: np.dtype("<i8"),
}


def _varint(data: bytes, pos: int) -> tuple[int, int]:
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
            raise ValueError("varint too long")
    raise ValueError("truncated varint")


def _byte_unshuffle(data: bytes, elem_size: int) -> bytes:
    if elem_size <= 1:
        return data
    if len(data) % elem_size:
        raise ValueError("byte-shuffle payload length not divisible by element size")
    arr = np.frombuffer(data, dtype=np.uint8).reshape(elem_size, -1)
    return np.ascontiguousarray(arr.T).tobytes()


def _bitunshuffle(data: bytes, elem_size: int) -> bytes:
    if len(data) % elem_size:
        raise ValueError("bitshuffle payload length not divisible by element size")
    n = len(data) // elem_size
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    if bits.size != n * elem_size * 8:
        raise ValueError("bitshuffle payload has wrong length")
    mat = bits.reshape(elem_size * 8, n).T
    return np.packbits(mat, axis=1, bitorder="little").tobytes()


def _lorenzo_inverse(residual: np.ndarray, shape: tuple[int, int, int], dtype: np.dtype) -> np.ndarray:
    nz, nx, ny = shape
    r = residual.astype(np.int64).reshape(shape)
    out = np.zeros(shape, dtype=np.int64)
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
                out[z, x, y] = int(r[z, x, y]) + p
    return out.astype(dtype)


def _sparse_decode(payload: bytes, shape: tuple[int, int, int], dtype: np.dtype) -> np.ndarray:
    if len(payload) < 4:
        raise ValueError("sparse payload too short")
    count = struct.unpack_from("<I", payload, 0)[0]
    total = shape[0] * shape[1] * shape[2]
    pos = 4
    cur = 0
    indices = np.empty(count, dtype=np.int64)
    for i in range(count):
        delta, pos = _varint(payload, pos)
        cur += delta
        if cur >= total:
            raise ValueError("sparse index out of range")
        indices[i] = cur
    out = np.zeros(total, dtype=dtype)
    if dtype == np.dtype(np.bool_):
        out[indices] = True
    else:
        values = np.frombuffer(payload, dtype=dtype, count=count, offset=pos)
        if values.size != count:
            raise ValueError("sparse values truncated")
        out[indices] = values
    return out.reshape(shape)


def _decode_7z(payload: bytes) -> bytes:
    exe = shutil.which("7zr") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "7zr.exe"
    )
    if not os.path.exists(exe):
        raise RuntimeError("7zr is unavailable")
    with tempfile.TemporaryDirectory() as td:
        archive = os.path.join(td, "payload.7z")
        with open(archive, "wb") as f:
            f.write(payload)
        r = subprocess.run([exe, "e", "-so", archive], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode != 0:
            raise ValueError(f"7zr decode failed: {r.stderr[-200:]!r}")
        return r.stdout


def _decode_codec(payload: bytes, codec: int) -> bytes:
    if codec == 0:
        return payload
    if codec == 1:
        return zlib.decompress(payload)
    if codec in (2, 4):
        return _lzma.decompress(payload)
    if codec == 3:
        import bz2
        return bz2.decompress(payload)
    if codec == 5:
        import zstandard
        return zstandard.ZstdDecompressor().decompress(payload)
    if codec == 6:
        import blosc2
        return blosc2.decompress(payload)
    if codec == 7:
        return _decode_7z(payload)
    raise ValueError(f"unknown codec ID: {codec}")


def _undo_transform(payload: bytes, transform: int, dtype: np.dtype, shape: tuple[int, int, int]) -> bytes:
    if transform == 0:
        return payload
    if transform == 1:
        return _byte_unshuffle(payload, dtype.itemsize)
    if transform == 2:
        return _bitunshuffle(payload, dtype.itemsize)
    if transform == 3:
        residual_dtype = LORENZO_RESIDUAL.get(dtype.itemsize)
        if residual_dtype is None or dtype.kind not in "iu":
            raise ValueError("invalid dtype for LORENZO_3D")
        internal_shape = (shape[2], shape[0], shape[1])
        residual = np.frombuffer(payload, dtype=residual_dtype)
        if residual.size != shape[0] * shape[1] * shape[2]:
            raise ValueError("Lorenzo residual length mismatch")
        return _lorenzo_inverse(residual, internal_shape, dtype).tobytes()
    if transform == 4:
        return _sparse_decode(payload, shape, dtype).tobytes()
    raise ValueError(f"unknown transform ID: {transform}")


def decode(blob: bytes) -> tuple[bytes, dict]:
    if len(blob) < HEADER.size:
        raise ValueError("S3D file too short")
    magic, version, dtype_code, transform, codec, nx, ny, nz, original_bytes, payload_len, crc = HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError("bad S3D magic")
    if version != VERSION:
        raise ValueError(f"unsupported S3D version: {version}")
    if dtype_code not in DTYPES:
        raise ValueError("bad dtype code")
    dtype_name, dtype = DTYPES[dtype_code]
    if nx == 0 or ny == 0 or nz == 0:
        raise ValueError("bad shape")
    shape = (nx, ny, nz)
    if nx * ny * nz * dtype.itemsize != original_bytes:
        raise ValueError("shape/dtype mismatch")
    if len(blob) != HEADER.size + payload_len:
        raise ValueError("payload length mismatch")
    transformed = _decode_codec(blob[HEADER.size:], codec)
    raw = _undo_transform(transformed, transform, dtype, shape)
    if len(raw) != original_bytes:
        raise ValueError("decoded size mismatch")
    if (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
        raise ValueError("CRC mismatch")
    return raw, {
        "dtype": dtype_name,
        "shape": list(shape),
        "transform": transform,
        "codec": codec,
        "original_bytes": original_bytes,
    }


def decode_stream(blob: bytes) -> tuple[bytes, dict]:
    """Decode the optional S3S1 chunked stream container."""
    if len(blob) < STREAM_HEADER.size:
        raise ValueError("S3S1 stream too short")
    (
        magic,
        version,
        dtype_code,
        nx,
        ny,
        nz,
        chunk_z,
        original_bytes,
        chunk_count,
    ) = STREAM_HEADER.unpack_from(blob)
    if magic != STREAM_MAGIC or version != STREAM_VERSION:
        raise ValueError("bad S3S1 header")
    if dtype_code not in DTYPES or chunk_z <= 0:
        raise ValueError("bad S3S1 dtype/chunk size")
    dtype_name, dtype = DTYPES[dtype_code]
    if nx * ny * nz * dtype.itemsize != original_bytes:
        raise ValueError("S3S1 shape/dtype mismatch")
    pos = STREAM_HEADER.size
    parts = []
    total = 0
    for index in range(chunk_count):
        if pos + 4 > len(blob):
            raise ValueError(f"S3S1 chunk {index}: truncated length")
        length = struct.unpack_from("<I", blob, pos)[0]
        pos += 4
        if pos + length > len(blob):
            raise ValueError(f"S3S1 chunk {index}: truncated blob")
        raw, _info = decode(blob[pos:pos + length])
        pos += length
        parts.append(raw)
        total += len(raw)
    if pos != len(blob):
        raise ValueError("S3S1 trailing bytes")
    if total != original_bytes:
        raise ValueError("S3S1 decoded size mismatch")
    return b"".join(parts), {
        "dtype": dtype_name,
        "shape": [nx, ny, nz],
        "chunk_z": chunk_z,
        "chunks": chunk_count,
        "original_bytes": original_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Independent S3D V1 decoder")
    p.add_argument("input")
    p.add_argument("output")
    args = p.parse_args(argv)
    with open(args.input, "rb") as f:
        blob = f.read()
    raw, info = decode(blob)
    with open(args.output, "wb") as f:
        f.write(raw)
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
