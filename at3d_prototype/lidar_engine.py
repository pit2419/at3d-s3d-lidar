#!/usr/bin/env python3
"""LiDAR-specific prototype: KITTI XYZI AoS -> SoA + per-field reversible coding."""

from __future__ import annotations

import argparse
import json
import lzma
import os
import struct
import sys
import zlib

import numpy as np

try:
    import zstandard as zstd
except ImportError:
    zstd = None
try:
    import lz4.block
except ImportError:
    lz4 = None

MAGIC = b"LDR1"
VERSION = 1
HEADER = struct.Struct("<4sBII")  # magic, version, N, crc32
FIELD_HEADER = struct.Struct("<BBI")  # transform, codec, payload_len

CODEC_STORE = 0
CODEC_ZSTD3 = 1
CODEC_ZSTD19 = 2
CODEC_LZMA = 3
CODEC_LZ4 = 4
CODEC_NAMES = {
    CODEC_STORE: "STORE",
    CODEC_ZSTD3: "zstd3",
    CODEC_ZSTD19: "zstd19",
    CODEC_LZMA: "lzma",
    CODEC_LZ4: "lz4",
}
TRANSFORM_NAMES = {0: "PLAIN", 1: "FLOAT_XOR_DELTA"}

PROFILE_CODECS = {
    "fast": (CODEC_LZ4, CODEC_STORE),
    "balanced": (CODEC_ZSTD3, CODEC_STORE),
    "archive": (CODEC_LZMA, CODEC_STORE),
}


def xor_delta_field(data: bytes) -> bytes:
    u = np.frombuffer(data, dtype="<u4").astype(np.uint32, copy=False)
    d = np.empty_like(u)
    if u.size:
        d[0] = u[0]
        np.bitwise_xor(u[1:], u[:-1], out=d[1:])
    return d.astype("<u4").tobytes()


def xor_undo_field(data: bytes) -> bytes:
    u = np.frombuffer(data, dtype="<u4").astype(np.uint32, copy=False)
    return np.bitwise_xor.accumulate(u).astype("<u4").tobytes()


def _field_sample(data: bytes, target_bytes: int) -> bytes:
    """Take three spread contiguous blocks from a field for cheap ranking."""
    if target_bytes <= 0 or len(data) <= target_bytes * 2:
        return data
    points = len(data) // 4
    block_points = max(1, (target_bytes // 4) // 3)
    starts = [
        0,
        max(0, points // 2 - block_points // 2),
        max(0, points - block_points),
    ]
    return b"".join(
        data[start * 4 : (start + block_points) * 4] for start in starts
    )


def encode_one(data: bytes, codec: int) -> bytes:
    if codec == CODEC_STORE:
        return data
    if codec == CODEC_ZSTD3:
        if zstd is None:
            raise ValueError("zstandard not installed")
        return zstd.ZstdCompressor(level=3).compress(data)
    if codec == CODEC_ZSTD19:
        if zstd is None:
            raise ValueError("zstandard not installed")
        return zstd.ZstdCompressor(level=19).compress(data)
    if codec == CODEC_LZMA:
        return lzma.compress(data, preset=6)
    if codec == CODEC_LZ4:
        if lz4 is None:
            raise ValueError("lz4 not installed")
        return lz4.block.compress(data, store_size=False)
    raise ValueError(f"unknown codec: {codec}")


def decode_block(data: bytes, codec: int, size: int) -> bytes:
    if codec == CODEC_STORE:
        return data
    if codec == CODEC_ZSTD3 or codec == CODEC_ZSTD19:
        if zstd is None:
            raise ValueError("zstandard not installed")
        return zstd.ZstdDecompressor().decompress(data)
    if codec == CODEC_LZMA:
        return lzma.decompress(data)
    if codec == CODEC_LZ4:
        if lz4 is None:
            raise ValueError("lz4 not installed")
        return lz4.block.decompress(data, uncompressed_size=size)
    raise ValueError(f"unknown codec: {codec}")


def compress_file(
    input_path: str,
    output_path: str,
    profile: str = "balanced",
    sample_bytes: int = 64 * 1024,
) -> dict:
    if profile not in PROFILE_CODECS:
        raise ValueError(f"unknown profile: {profile}")
    codecs = PROFILE_CODECS[profile]
    with open(input_path, "rb") as f:
        raw = f.read()
    if len(raw) % 16:
        raise ValueError("input is not a KITTI float32 XYZI file")
    n = len(raw) // 16
    a = np.frombuffer(raw, dtype="<f4").reshape(n, 4)
    fields = [np.ascontiguousarray(a[:, k]).tobytes() for k in range(4)]
    records = []
    total_payload = 0
    for field in fields:
        if sample_bytes > 0 and len(field) > sample_bytes * 2:
            sample = _field_sample(field, sample_bytes)
            sample_scores = []
            for transform, transformed in (
                (0, sample),
                (1, xor_delta_field(sample)),
            ):
                for codec in codecs:
                    sample_scores.append((len(encode_one(transformed, codec)), transform))
            chosen_transform = min(sample_scores, key=lambda item: (item[0], item[1]))[1]
            candidates = [(len(field), 0, CODEC_STORE, field)]
            transformed = field if chosen_transform == 0 else xor_delta_field(field)
            for codec in codecs:
                payload = encode_one(transformed, codec)
                candidates.append((len(payload), chosen_transform, codec, payload))
        else:
            candidates = []
            for transform, transformed in (
                (0, field),
                (1, xor_delta_field(field)),
            ):
                for codec in codecs:
                    payload = encode_one(transformed, codec)
                    candidates.append((len(payload), transform, codec, payload))
        size, transform, codec, payload = min(candidates, key=lambda x: x[0])
        records.append((transform, codec, payload))
        total_payload += size
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    with open(output_path, "wb") as f:
        f.write(HEADER.pack(MAGIC, VERSION, n, crc))
        for transform, codec, payload in records:
            f.write(FIELD_HEADER.pack(transform, codec, len(payload)))
            f.write(payload)
    out_size = os.path.getsize(output_path)
    return {
        "input": input_path,
        "output": output_path,
        "points": n,
        "profile": profile,
        "raw_bytes": len(raw),
        "packed_bytes": out_size,
        "payload_bytes": total_payload,
        "fields": [
            {"transform": TRANSFORM_NAMES[t], "codec": CODEC_NAMES[c], "bytes": len(p)}
            for t, c, p in records
        ],
    }


def decompress_file(input_path: str, output_path: str) -> dict:
    with open(input_path, "rb") as f:
        head = f.read(HEADER.size)
        if len(head) != HEADER.size:
            raise ValueError("truncated header")
        magic, version, n, crc = HEADER.unpack(head)
        if magic != MAGIC or version != VERSION:
            raise ValueError("bad LiDAR container")
        field_size = n * 4
        fields = []
        for _ in range(4):
            h = f.read(FIELD_HEADER.size)
            if len(h) != FIELD_HEADER.size:
                raise ValueError("truncated field header")
            transform, codec, payload_len = FIELD_HEADER.unpack(h)
            payload = f.read(payload_len)
            if len(payload) != payload_len:
                raise ValueError("truncated field payload")
            data = decode_block(payload, codec, field_size)
            if transform == 1:
                data = xor_undo_field(data)
            elif transform != 0:
                raise ValueError("unknown transform")
            if len(data) != field_size:
                raise ValueError("field size mismatch")
            fields.append(data)
        raw = np.frombuffer(b"".join(fields), dtype="<f4").reshape(4, n).T.copy().tobytes()
        actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
        if actual_crc != crc:
            raise ValueError("CRC mismatch")
        with open(output_path, "wb") as f:
            f.write(raw)
    return {
        "input": input_path,
        "output": output_path,
        "points": n,
        "decoded_bytes": len(raw),
        "crc_ok": True,
        "fields": 4,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LiDAR-specific KITTI XYZI prototype")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("compress")
    pc.add_argument("input")
    pc.add_argument("output")
    pc.add_argument("--profile", choices=tuple(PROFILE_CODECS), default="balanced")
    pc.add_argument("--sample-kb", type=float, default=64.0)
    pd = sub.add_parser("decompress")
    pd.add_argument("input")
    pd.add_argument("output")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "compress":
            print(
                json.dumps(
                    compress_file(
                        args.input,
                        args.output,
                        profile=args.profile,
                        sample_bytes=int(args.sample_kb * 1024),
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(json.dumps(decompress_file(args.input, args.output), ensure_ascii=False, indent=2))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
