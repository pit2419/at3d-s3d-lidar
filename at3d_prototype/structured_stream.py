#!/usr/bin/env python3
"""Chunked streaming container for S3D volumes with resume support.

The volume is split along the z axis. Each chunk is an independent S3D blob;
the outer container stores only chunk lengths and metadata. This keeps memory
bounded for large files and allows resuming after an interrupted write.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

import at3d as at
import structured_engine as s3d

MAGIC = b"S3S1"
VERSION = 1
# magic, version, dtype_code, nx, ny, nz, chunk_z, original_bytes, chunk_count
HEADER = struct.Struct("<4sBBIIIIQI")
CHUNK_LEN = struct.Struct("<I")


def _parse_shape(text: str) -> tuple[int, int, int]:
    p = text.split(",")
    if len(p) != 3 or any(not x.isdigit() or int(x) <= 0 for x in p):
        raise argparse.ArgumentTypeError("shape must be NX,NY,NZ")
    return tuple(int(x) for x in p)  # type: ignore[return-value]


def compress_stream(
    input_path: str,
    output_path: str,
    dtype_name: str,
    shape: tuple[int, int, int],
    chunk_z: int | None = None,
    target_chunk_bytes: int = 8 * 1024 * 1024,
    transforms: tuple[int, ...] | None = None,
    codecs: tuple[int, ...] | None = None,
    selection: str = "fast",
    fast_candidates: int = 2,
    profile: str = "fast",
    max_new_chunks: int | None = None,
    flush_every: int = 4,
    fsync: bool = False,
) -> dict:
    if dtype_name not in s3d.DTYPES:
        raise ValueError(f"unknown dtype: {dtype_name}")
    dtype_code, dtype = s3d.DTYPES[dtype_name]
    nx, ny, nz = shape
    if chunk_z is None:
        layer_bytes = max(1, nx * ny * dtype.itemsize)
        chunk_z = max(1, min(nz, int(target_chunk_bytes) // layer_bytes))
    if chunk_z <= 0:
        raise ValueError("chunk_z must be positive")
    if flush_every < 0:
        raise ValueError("flush_every must be non-negative")
    if transforms is None:
        transforms = tuple(sorted(s3d.TRANSFORM_NAMES))
    if codecs is None:
        codecs = (at.CODEC_ZLIB, at.CODEC_LZMA, at.CODEC_ZSTD)
    block_bytes = nx * ny * chunk_z * dtype.itemsize
    original_size = nx * ny * nz * dtype.itemsize
    actual_size = os.path.getsize(input_path)
    if actual_size != original_size:
        raise ValueError(f"input size {actual_size} != shape*dtype {original_size}")
    chunk_count = (nz + chunk_z - 1) // chunk_z
    part_path = output_path + ".part"
    completed = 0
    if os.path.exists(part_path):
        try:
            with open(part_path, "rb") as pf:
                hdr = HEADER.unpack(pf.read(HEADER.size))
                if hdr != (MAGIC, VERSION, dtype_code, nx, ny, nz, chunk_z, original_size, chunk_count):
                    raise ValueError("partial stream header mismatch")
                valid_end = pf.tell()
                while completed < chunk_count:
                    raw_len = pf.read(CHUNK_LEN.size)
                    if len(raw_len) != CHUNK_LEN.size:
                        break
                    blob_len = CHUNK_LEN.unpack(raw_len)[0]
                    blob = pf.read(blob_len)
                    if len(blob) != blob_len:
                        break
                    valid_end += CHUNK_LEN.size + blob_len
                    completed += 1
            with open(part_path, "r+b") as pf:
                pf.truncate(valid_end)
        except Exception:
            completed = 0
            try:
                os.remove(part_path)
            except OSError:
                pass
    if not os.path.exists(part_path):
        with open(part_path, "wb") as pf:
            pf.write(HEADER.pack(MAGIC, VERSION, dtype_code, nx, ny, nz, chunk_z, original_size, chunk_count))
    new_chunks = 0
    with open(input_path, "rb") as fin, open(part_path, "r+b") as pf:
        fin.seek(completed * block_bytes)
        pf.seek(0, os.SEEK_END)
        for index in range(completed, chunk_count):
            if max_new_chunks is not None and new_chunks >= max_new_chunks:
                break
            z0 = index * chunk_z
            az = min(chunk_z, nz - z0)
            count = nx * ny * az * dtype.itemsize
            raw = fin.read(count)
            if len(raw) != count:
                raise IOError("input changed while streaming")
            blob, _ = s3d.compress_raw(
                raw,
                dtype_name,
                (nx, ny, az),
                transforms,
                codecs,
                selection=selection,
                fast_candidates=fast_candidates,
                profile=profile,
            )
            pf.write(CHUNK_LEN.pack(len(blob)))
            pf.write(blob)
            completed = index + 1
            new_chunks += 1
            if flush_every and completed % flush_every == 0:
                pf.flush()
                if fsync:
                    os.fsync(pf.fileno())
        pf.flush()
        if fsync:
            os.fsync(pf.fileno())
    complete = completed == chunk_count
    if complete:
        os.replace(part_path, output_path)
        packed = os.path.getsize(output_path)
    else:
        packed = os.path.getsize(part_path)
    return {
        "input": input_path,
        "output": output_path,
        "partial_path": part_path,
        "original_bytes": original_size,
        "packed_bytes": packed,
        "chunks": completed,
        "total_chunks": chunk_count,
        "complete": complete,
        "profile": profile,
    }


def decompress_stream(input_path: str, output_path: str) -> dict:
    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        hdr = fin.read(HEADER.size)
        if len(hdr) != HEADER.size:
            raise ValueError("truncated S3D stream header")
        magic, version, dtype_code, nx, ny, nz, chunk_z, original_size, chunk_count = HEADER.unpack(hdr)
        if magic != MAGIC or version != VERSION:
            raise ValueError("bad S3D stream header")
        if dtype_code not in s3d.DTYPE_BY_CODE:
            raise ValueError("bad dtype code")
        dtype_name, dtype = s3d.DTYPE_BY_CODE[dtype_code]
        if nx * ny * nz * dtype.itemsize != original_size:
            raise ValueError("stream shape/dtype does not match size")
        total = 0
        for index in range(chunk_count):
            raw_len = fin.read(CHUNK_LEN.size)
            if len(raw_len) != CHUNK_LEN.size:
                raise ValueError(f"chunk {index}: truncated length")
            blob_len = CHUNK_LEN.unpack(raw_len)[0]
            blob = fin.read(blob_len)
            if len(blob) != blob_len:
                raise ValueError(f"chunk {index}: truncated blob")
            data, _ = s3d.decompress_raw(blob)
            fout.write(data)
            total += len(data)
        if total != original_size:
            raise ValueError(f"decoded size {total} != {original_size}")
    return {
        "input": input_path,
        "output": output_path,
        "decoded_bytes": total,
        "chunks": chunk_count,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Chunked S3D stream container")
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("compress")
    pc.add_argument("input")
    pc.add_argument("output")
    pc.add_argument("--dtype", required=True, choices=tuple(s3d.DTYPES))
    pc.add_argument("--shape", required=True, type=_parse_shape)
    pc.add_argument("--chunk-z", type=int, default=None)
    pc.add_argument("--target-chunk-mb", type=float, default=8.0)
    pc.add_argument("--profile", choices=("fast", "balanced", "archive"), default="fast")
    pc.add_argument("--flush-every", type=int, default=4)
    pc.add_argument("--fsync", action="store_true")
    pc.add_argument("--resume", action="store_true")
    pd = sub.add_parser("decompress")
    pd.add_argument("input")
    pd.add_argument("output")
    args = p.parse_args(argv)
    try:
        if args.cmd == "compress":
            info = compress_stream(
                args.input,
                args.output,
                args.dtype,
                args.shape,
                chunk_z=args.chunk_z,
                target_chunk_bytes=int(args.target_chunk_mb * 1024 * 1024),
                profile=args.profile,
                flush_every=args.flush_every,
                fsync=args.fsync,
            )
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(decompress_stream(args.input, args.output), ensure_ascii=False, indent=2))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
