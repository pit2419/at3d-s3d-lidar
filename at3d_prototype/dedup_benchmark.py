#!/usr/bin/env python3
"""Folder-level dedup / CDC / shared-dictionary benchmark.

It does not modify source files.  Given a file list (or the JSON report from
folder_benchmark.py), it measures:

  1. full-file SHA-256 dedup;
  2. content-defined chunking (CDC) with exact chunk dedup and reconstruction;
  3. optional Zstandard shared-dictionary compression of unique chunks;
  4. optional 7-Zip Solid archive size through py7zr.

All dedup candidates are verified with actual bytes, not just hashes.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import tempfile

try:
    import zstandard as zstd
except ImportError:  # pragma: no cover
    zstd = None

try:
    import py7zr
except ImportError:  # pragma: no cover
    py7zr = None


# Deterministic gear table for the content-defined chunker.
_rng = random.Random(0x51A7D3)
GEAR = tuple(_rng.getrandbits(64) for _ in range(256))
MASK64 = (1 << 64) - 1


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def full_file_dedup(files: list[str]) -> dict:
    seen: dict[str, int] = {}
    raw = 0
    unique = 0
    duplicate_files = 0
    duplicate_bytes = 0
    for path in files:
        with open(path, "rb") as f:
            data = f.read()
        raw += len(data)
        digest = sha256(data)
        if digest in seen:
            duplicate_files += 1
            duplicate_bytes += len(data)
        else:
            seen[digest] = len(data)
            unique += len(data)
    return {
        "files": len(files),
        "raw_bytes": raw,
        "unique_bytes": unique,
        "duplicate_files": duplicate_files,
        "duplicate_bytes": duplicate_bytes,
        "saved_bytes": duplicate_bytes,
    }


def cdc_chunks(data: bytes, min_size: int = 2048, avg_size: int = 8192, max_size: int = 32768) -> list[bytes]:
    """Simple FastCDC-style gear chunker with min/avg/max sizes."""
    if len(data) <= min_size:
        return [data] if data else []
    if avg_size <= min_size or max_size < avg_size:
        raise ValueError("invalid CDC sizes")
    mask = (1 << (avg_size.bit_length() - 1)) - 1
    chunks: list[bytes] = []
    start = 0
    h = 0
    for i, byte in enumerate(data):
        h = ((h << 1) + GEAR[byte]) & MASK64
        size = i + 1 - start
        if size >= min_size and ((h & mask) == 0 or size >= max_size):
            chunks.append(data[start:i + 1])
            start = i + 1
            h = 0
    if start < len(data):
        chunks.append(data[start:])
    return chunks


def cdc_dedup(files: list[str], **chunk_params) -> tuple[dict, list[bytes], list[tuple[str, list[str]]]]:
    store: dict[str, bytes] = {}
    manifest: list[tuple[str, list[str]]] = []
    raw = 0
    total_chunks = 0
    unique_chunks = 0
    duplicate_chunks = 0
    duplicate_bytes = 0
    unique_bytes = 0
    all_roundtrip = True
    hash_mismatch = 0

    for path in files:
        with open(path, "rb") as f:
            data = f.read()
        raw += len(data)
        seq: list[str] = []
        for chunk in cdc_chunks(data, **chunk_params):
            digest = sha256(chunk)
            total_chunks += 1
            if digest in store:
                if store[digest] != chunk:
                    hash_mismatch += 1
                else:
                    duplicate_chunks += 1
                    duplicate_bytes += len(chunk)
            else:
                store[digest] = chunk
                unique_chunks += 1
                unique_bytes += len(chunk)
            seq.append(digest)
        # Verify actual reconstruction from the chunk store.
        restored = b"".join(store[h] for h in seq)
        if restored != data:
            all_roundtrip = False
        manifest.append((path, seq))

    stats = {
        "files": len(files),
        "raw_bytes": raw,
        "total_chunks": total_chunks,
        "unique_chunks": unique_chunks,
        "duplicate_chunks": duplicate_chunks,
        "duplicate_bytes": duplicate_bytes,
        "unique_bytes": unique_bytes,
        "saved_bytes": duplicate_bytes,
        "hash_mismatch": hash_mismatch,
        "reconstruction_ok": all_roundtrip,
    }
    return stats, list(store.values()), manifest


def shared_dict_stats(unique_chunks: list[bytes], dict_size: int = 65536, level: int = 3) -> dict:
    if zstd is None:
        return {"available": False, "reason": "zstandard not installed"}
    if len(unique_chunks) < 8 or sum(len(c) for c in unique_chunks) < dict_size * 2:
        return {"available": False, "reason": "not enough sample data"}
    try:
        dictionary = zstd.train_dictionary(dict_size, unique_chunks)
    except Exception as exc:
        return {"available": False, "reason": f"training failed: {exc}"}
    plain = zstd.ZstdCompressor(level=level)
    with_dict = zstd.ZstdCompressor(level=level, dict_data=dictionary)
    plain_total = sum(len(plain.compress(c)) for c in unique_chunks)
    dict_total = sum(len(with_dict.compress(c)) for c in unique_chunks)
    dict_bytes = len(dictionary.as_bytes())
    return {
        "available": True,
        "dict_size": dict_bytes,
        "chunks": len(unique_chunks),
        "plain_zstd_bytes": plain_total,
        "with_dict_bytes": dict_total + dict_bytes,
        "with_dict_payload_bytes": dict_total,
    }


def sevenzip_solid_size(files: list[str]) -> int | None:
    if py7zr is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "solid.7z")
        with py7zr.SevenZipFile(out, "w") as archive:
            for index, path in enumerate(files):
                archive.write(path, arcname=f"{index:06d}_{os.path.basename(path)}")
        return os.path.getsize(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--report", help="folder_sample_report JSON containing a 'files' list")
    ap.add_argument("--json-out", help="write detailed results as JSON")
    ap.add_argument("--no-7z", action="store_true")
    ap.add_argument("--dict-size", type=int, default=65536)
    args = ap.parse_args()

    files = list(args.files)
    if args.report:
        with open(args.report, "r", encoding="utf-8") as f:
            report = json.load(f)
        files.extend(item["path"] for item in report.get("files", []))
    if not files:
        raise SystemExit("no files given; pass files or --report")

    ff = full_file_dedup(files)
    cdc, chunks, _manifest = cdc_dedup(files)
    sd = shared_dict_stats(chunks, dict_size=args.dict_size)
    seven = None if args.no_7z else sevenzip_solid_size(files)

    result = {
        "files": len(files),
        "full_file_dedup": ff,
        "cdc": cdc,
        "shared_dictionary": sd,
        "sevenzip_solid_bytes": seven,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
