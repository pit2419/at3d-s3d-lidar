#!/usr/bin/env python3
"""AT3D prototype: adaptive, lossless, three-dimensional block compressor.

The original three-view projection idea was not invertible.  This prototype
keeps the 3-D data layout but only uses reversible transforms:

    no-filter block
    |-- XOR delta along X / Y / Z / XY / XZ / YZ / XYZ
    |-- 3-D cube dictionary (optional)
    `-- store fallback

Each block is compressed with Zstandard/zlib/LZMA/bzip2 (or stored) and the
smallest candidate is selected.  A whole-file baseline is also tried as a
container-level candidate (optionally with LZMA's x86 BCJ filter for PE
files).  The format records everything needed to undo the transform, so
decompression is bit-exact.

Layout conventions:
    shape = (NX, NY, NZ), unit = byte or bit
    flat order (C order): z outer, x middle, y inner
    x axis: adjacent rows, y axis: adjacent columns, z axis: layers
"""

from __future__ import annotations

import argparse
import bz2
import collections
import concurrent.futures
import json
import lzma
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

try:  # optional dependency
    import zstandard as zstd
except ImportError:  # pragma: no cover - exercised only without the package
    zstd = None

try:  # optional native fast backend
    import blosc2
except ImportError:  # pragma: no cover
    blosc2 = None

MAGIC = b"AT3D"
VERSION = 2

# V1 header (kept for reading old files):
# magic, version, unit, nx, ny, nz, cube_size, block_bytes, original_size, block_count
HEADER_STRUCT_V1 = struct.Struct("<4sBBIIIBIQI")
# V2 header adds: container_mode, whole_codec, whole_crc, whole_payload_len
HEADER_STRUCT_V2 = struct.Struct("<4sBBBIIIBIQIBIQ")
HEADER_STRUCT = HEADER_STRUCT_V2
# mode, codec, raw_len, payload_len, crc32
BLOCK_STRUCT = struct.Struct("<BBIII")

UNIT_BYTE = 0
UNIT_BIT = 1

CONTAINER_BLOCKS = 0
CONTAINER_WHOLE = 1

CODEC_STORE = 0
CODEC_NONE = CODEC_STORE  # legacy alias
CODEC_ZLIB = 1
CODEC_LZMA = 2
CODEC_BZ2 = 3
CODEC_LZMA_X86 = 4
CODEC_ZSTD = 5
CODEC_BLOSC2 = 6
CODEC_7Z_LZMA2 = 7

CODEC_NAMES = {
    CODEC_STORE: "STORE",
    CODEC_ZLIB: "zlib",
    CODEC_LZMA: "lzma",
    CODEC_BZ2: "bz2",
    CODEC_LZMA_X86: "lzma_x86",
    CODEC_ZSTD: "zstd",
    CODEC_BLOSC2: "blosc2",
    CODEC_7Z_LZMA2: "7z_lzma2",
}

CODEC_IDS = {
    "store": CODEC_STORE,
    "none": CODEC_STORE,
    "raw": CODEC_STORE,
    "zlib": CODEC_ZLIB,
    "lzma": CODEC_LZMA,
    "bz2": CODEC_BZ2,
    "lzma_x86": CODEC_LZMA_X86,
    "bcj_x86": CODEC_LZMA_X86,
    "zstd": CODEC_ZSTD,
    "blosc2": CODEC_BLOSC2,
    "7z": CODEC_7Z_LZMA2,
    "7z_lzma2": CODEC_7Z_LZMA2,
    "lzma2_7z": CODEC_7Z_LZMA2,
}

# Modes 1..7 are bitmasks of directions: x=1, y=2, z=4.
MODE_NONE_FILTER = 0
MODE_RAW = MODE_NONE_FILTER  # legacy alias
MODE_DICT = 8
MODE_NAMES = {
    MODE_NONE_FILTER: "NONE_FILTER",
    1: "XOR_X",
    2: "XOR_Y",
    3: "XOR_XY",
    4: "XOR_Z",
    5: "XOR_XZ",
    6: "XOR_YZ",
    7: "XOR_XYZ",
    MODE_DICT: "DICT_3D",
}

MODE_VALUES = {}
for _value, _canonical in MODE_NAMES.items():
    MODE_VALUES[_canonical] = _value
    MODE_VALUES[_canonical.lower()] = _value
MODE_VALUES.update(
    {
        "raw": MODE_NONE_FILTER,
        "none": MODE_NONE_FILTER,
        "raw_filter": MODE_NONE_FILTER,
        "x": 1,
        "y": 2,
        "xy": 3,
        "z": 4,
        "xz": 5,
        "yz": 6,
        "xyz": 7,
        "dict": MODE_DICT,
    }
)

DEFAULT_MODES = (
    "NONE_FILTER",
    "XOR_X",
    "XOR_Y",
    "XOR_Z",
    "XOR_XYZ",
    "DICT_3D",
)
DEFAULT_CODECS = (
    CODEC_STORE,
    CODEC_ZLIB,
    CODEC_LZMA,
    CODEC_BZ2,
) + ((CODEC_ZSTD,) if zstd is not None else ())

AT3D_PROFILE_CODECS = {
    "fast": (CODEC_STORE, CODEC_ZSTD, CODEC_ZLIB),
    "balanced": (CODEC_STORE, CODEC_ZSTD, CODEC_ZLIB, CODEC_LZMA),
    "archive": DEFAULT_CODECS,
}

# grid shape is (nz, nx, ny)
AXIS_INDEX = {"x": 1, "y": 2, "z": 0}


@dataclass(frozen=True)
class Config:
    unit: int
    shape: tuple[int, int, int]  # (nx, ny, nz)
    cube_size: int = 8
    modes: tuple[str, ...] = DEFAULT_MODES
    codecs: tuple[int, ...] = DEFAULT_CODECS

    @property
    def block_bytes(self) -> int:
        return computed_block_bytes(self.unit, self.shape)


def computed_block_bytes(unit: int, shape: Sequence[int]) -> int:
    product = int(shape[0]) * int(shape[1]) * int(shape[2])
    if unit == UNIT_BYTE:
        return product
    if unit == UNIT_BIT:
        if product % 8:
            raise ValueError(
                "For unit=bit, NX*NY*NZ must be divisible by 8, "
                "otherwise a block is not a whole number of bytes."
            )
        return product // 8
    raise ValueError(f"unknown unit: {unit}")


def validate_config(cfg: Config) -> None:
    if cfg.unit not in (UNIT_BYTE, UNIT_BIT):
        raise ValueError("unit must be byte or bit")
    if any(int(v) <= 0 for v in cfg.shape):
        raise ValueError("all shape dimensions must be positive")
    if cfg.cube_size <= 0:
        raise ValueError("cube size must be positive")
    if cfg.unit == UNIT_BIT:
        computed_block_bytes(cfg.unit, cfg.shape)  # checks divisibility
    for name in cfg.modes:
        if name not in MODE_VALUES:
            raise ValueError(f"unknown mode: {name}")
    for codec in cfg.codecs:
        if codec not in CODEC_NAMES:
            raise ValueError(f"unknown codec: {codec}")


def bytes_to_grid(data: bytes, unit: int, shape: Sequence[int]) -> np.ndarray:
    nx, ny, nz = (int(v) for v in shape)
    if unit == UNIT_BYTE:
        expected = nx * ny * nz
        if len(data) != expected:
            raise ValueError(f"byte grid expects {expected} bytes, got {len(data)}")
        return np.frombuffer(data, dtype=np.uint8).reshape(nz, nx, ny).copy()
    if unit == UNIT_BIT:
        expected_bits = nx * ny * nz
        if len(data) * 8 != expected_bits:
            raise ValueError(
                f"bit grid expects {expected_bits // 8} bytes, got {len(data)}"
            )
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
        if bits.size != expected_bits:
            raise ValueError("unexpected bit count")
        return bits.reshape(nz, nx, ny).copy()
    raise ValueError(f"unknown unit: {unit}")


def grid_to_bytes(grid: np.ndarray, unit: int) -> bytes:
    flat = np.ascontiguousarray(grid).reshape(-1)
    if unit == UNIT_BYTE:
        return flat.astype(np.uint8, copy=False).tobytes()
    if unit == UNIT_BIT:
        return np.packbits(flat.astype(np.uint8, copy=False), bitorder="little").tobytes()
    raise ValueError(f"unknown unit: {unit}")


def mode_axes(mode: int) -> list[str]:
    return [name for name, bit in (("x", 1), ("y", 2), ("z", 4)) if mode & bit]


def apply_xor_delta(grid: np.ndarray, axes: Sequence[str]) -> np.ndarray:
    """Forward XOR delta: first element on each line kept, later ^= previous."""
    out = grid.copy()
    for name in axes:
        axis = AXIS_INDEX[name]
        old = out.copy()
        sl_hi = [slice(None)] * 3
        sl_lo = [slice(None)] * 3
        sl_hi[axis] = slice(1, None)
        sl_lo[axis] = slice(None, -1)
        out[tuple(sl_hi)] = np.bitwise_xor(old[tuple(sl_hi)], old[tuple(sl_lo)])
    return out


def invert_xor_delta(grid: np.ndarray, axes: Sequence[str]) -> np.ndarray:
    """Inverse of apply_xor_delta: cumulative XOR along each axis."""
    out = grid.copy()
    for name in reversed(list(axes)):
        axis = AXIS_INDEX[name]
        out = np.bitwise_xor.accumulate(out, axis=axis)
    return out


def pack_ids(ids: np.ndarray, bits: int) -> bytes:
    if bits == 0:
        return b""
    out = bytearray()
    buf = 0
    nbits = 0
    for value in ids:
        buf |= int(value) << nbits
        nbits += bits
        while nbits >= 8:
            out.append(buf & 0xFF)
            buf >>= 8
            nbits -= 8
    if nbits:
        out.append(buf & 0xFF)
    return bytes(out)


def unpack_ids(data: bytes, count: int, bits: int) -> np.ndarray:
    ids = np.zeros(count, dtype=np.uint32)
    if bits == 0:
        return ids
    needed = (count * bits + 7) // 8
    if len(data) < needed:
        raise ValueError("not enough bytes for dictionary indices")
    bitpos = 0
    for i in range(count):
        value = 0
        for b in range(bits):
            value |= ((data[bitpos >> 3] >> (bitpos & 7)) & 1) << b
            bitpos += 1
        ids[i] = value
    return ids


def _cube_layout(shape_nzyx: Sequence[int], cube_size: int):
    nz, nx, ny = (int(v) for v in shape_nzyx)
    c = int(cube_size)
    if nx % c or ny % c or nz % c:
        return None
    return nz // c, nx // c, ny // c, c


def encode_dict(grid: np.ndarray, unit: int, cube_size: int) -> Optional[bytes]:
    """Encode the 3-D grid as unique aligned cubes + packed cube ids."""
    layout = _cube_layout(grid.shape, cube_size)
    if layout is None:
        return None
    nzb, nxb, nyb, c = layout
    if unit == UNIT_BIT and (c ** 3) % 8:
        return None

    mapping: dict[bytes, int] = {}
    entries: list[bytes] = []
    num_cubes = nzb * nxb * nyb
    ids = np.empty(num_cubes, dtype=np.uint32)
    pos = 0

    for iz in range(nzb):
        z0 = iz * c
        for ix in range(nxb):
            x0 = ix * c
            for iy in range(nyb):
                y0 = iy * c
                cube = grid[
                    z0:z0 + c,
                    x0:x0 + c,
                    y0:y0 + c,
                ]
                if unit == UNIT_BYTE:
                    key = np.ascontiguousarray(cube).tobytes()
                else:
                    key = np.packbits(
                        np.ascontiguousarray(cube).reshape(-1), bitorder="little"
                    ).tobytes()
                index = mapping.get(key)
                if index is None:
                    index = len(entries)
                    mapping[key] = index
                    entries.append(key)
                ids[pos] = index
                pos += 1

    dict_count = len(entries)
    id_bits = (dict_count - 1).bit_length() if dict_count > 1 else 0
    payload = struct.pack("<IBI", dict_count, id_bits, num_cubes)
    payload += b"".join(entries)
    payload += pack_ids(ids, id_bits)
    return payload


def decode_dict(payload: bytes, unit: int, shape: Sequence[int], cube_size: int) -> np.ndarray:
    if len(payload) < 9:
        raise ValueError("dictionary payload too short")
    dict_count, id_bits, num_cubes = struct.unpack_from("<IBI", payload, 0)
    if dict_count <= 0:
        raise ValueError("dictionary must contain at least one entry")
    expected_id_bits = (dict_count - 1).bit_length() if dict_count > 1 else 0
    if id_bits != expected_id_bits:
        raise ValueError("dictionary index width is inconsistent")
    nx, ny, nz = (int(v) for v in shape)
    layout = _cube_layout((nz, nx, ny), cube_size)
    if layout is None:
        raise ValueError("shape is not divisible by cube size")
    nzb, nxb, nyb, c = layout
    expected_cubes = nzb * nxb * nyb
    if num_cubes != expected_cubes:
        raise ValueError("dictionary cube count does not match shape")
    if unit == UNIT_BIT and (c ** 3) % 8:
        raise ValueError("bit cube is not byte aligned")

    cube_bytes = (c ** 3) // 8 if unit == UNIT_BIT else c ** 3
    dict_end = 9 + dict_count * cube_bytes
    if len(payload) < dict_end:
        raise ValueError("dictionary entries are truncated")
    entries = [
        payload[9 + i * cube_bytes: 9 + (i + 1) * cube_bytes]
        for i in range(dict_count)
    ]
    ids_data = payload[dict_end:]
    used_bits = num_cubes * id_bits
    required = (used_bits + 7) // 8
    if len(ids_data) < required:
        raise ValueError("dictionary indices are truncated")
    ids = unpack_ids(ids_data, num_cubes, id_bits)
    if ids.size and int(ids.max()) >= dict_count:
        raise ValueError("dictionary index out of range")

    decoded: list[np.ndarray] = []
    for entry in entries:
        if unit == UNIT_BYTE:
            arr = np.frombuffer(entry, dtype=np.uint8)
            if arr.size != c ** 3:
                raise ValueError("invalid byte cube size")
            decoded.append(arr.reshape(c, c, c))
        else:
            bits = np.unpackbits(np.frombuffer(entry, dtype=np.uint8), bitorder="little")
            if bits.size != c ** 3:
                raise ValueError("invalid bit cube size")
            decoded.append(bits.reshape(c, c, c))

    grid = np.zeros((nz, nx, ny), dtype=np.uint8)
    pos = 0
    for iz in range(nzb):
        z0 = iz * c
        for ix in range(nxb):
            x0 = ix * c
            for iy in range(nyb):
                y0 = iy * c
                grid[
                    z0:z0 + c,
                    x0:x0 + c,
                    y0:y0 + c,
                ] = decoded[int(ids[pos])]
                pos += 1
    return grid


def _seven_zip_path() -> str:
    candidates = [
        shutil.which("7zr"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "7zr.exe"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "7zr"),
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    raise RuntimeError("7zr executable was not found")


def seven_zip_available() -> bool:
    try:
        _seven_zip_path()
        return True
    except RuntimeError:
        return False


def _seven_zip_compress(data: bytes, preset: int = 9) -> bytes:
    """Compress through 7-Zip's multithreaded LZMA2 encoder."""
    exe = _seven_zip_path()
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "payload.bin")
        archive = os.path.join(td, "payload.7z")
        with open(src, "wb") as f:
            f.write(data)
        r = subprocess.run(
            [
                exe,
                "a",
                "-t7z",
                "-m0=LZMA2",
                f"-mx={preset}",
                f"-mmt={os.cpu_count() or 1}",
                "-bso0",
                "-bsp0",
                archive,
                src,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if r.returncode != 0:
            raise ValueError(f"7zr encode failed: {r.stderr[-300:]!r}")
        with open(archive, "rb") as f:
            return f.read()


def _seven_zip_decompress(data: bytes) -> bytes:
    exe = _seven_zip_path()
    with tempfile.TemporaryDirectory() as td:
        archive = os.path.join(td, "payload.7z")
        with open(archive, "wb") as f:
            f.write(data)
        r = subprocess.run(
            [exe, "e", "-so", archive],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if r.returncode != 0:
            raise ValueError(f"7zr decode failed: {r.stderr[-300:]!r}")
        return r.stdout


def encode_payload(data: bytes, codec: int) -> bytes:
    if codec == CODEC_STORE:
        return data
    if codec == CODEC_ZLIB:
        return zlib.compress(data, 6)
    if codec == CODEC_LZMA:
        return lzma.compress(data, preset=6)
    if codec == CODEC_BZ2:
        return bz2.compress(data, 9)
    if codec == CODEC_LZMA_X86:
        filters = [
            {"id": lzma.FILTER_X86},
            {"id": lzma.FILTER_LZMA2, "preset": 6},
        ]
        return lzma.compress(data, format=lzma.FORMAT_XZ, filters=filters)
    if codec == CODEC_ZSTD:
        if zstd is None:
            raise ValueError("zstandard is not installed in this Python environment")
        return zstd.ZstdCompressor(level=3).compress(data)
    if codec == CODEC_BLOSC2:
        if blosc2 is None:
            raise ValueError("blosc2 is not installed in this Python environment")
        return blosc2.compress(
            data,
            typesize=1,
            clevel=3,
            filter=blosc2.Filter.SHUFFLE,
            codec=blosc2.Codec.ZSTD,
        )
    if codec == CODEC_7Z_LZMA2:
        return _seven_zip_compress(data)
    raise ValueError(f"unknown codec: {codec}")


def decode_payload(data: bytes, codec: int) -> bytes:
    try:
        if codec == CODEC_STORE:
            return data
        if codec == CODEC_ZLIB:
            return zlib.decompress(data)
        if codec == CODEC_LZMA:
            return lzma.decompress(data)
        if codec == CODEC_BZ2:
            return bz2.decompress(data)
        if codec == CODEC_LZMA_X86:
            return lzma.decompress(data)
        if codec == CODEC_ZSTD:
            if zstd is None:
                raise ValueError("zstandard is not installed in this Python environment")
            return zstd.ZstdDecompressor().decompress(data)
        if codec == CODEC_BLOSC2:
            if blosc2 is None:
                raise ValueError("blosc2 is not installed in this Python environment")
            return blosc2.decompress(data)
        if codec == CODEC_7Z_LZMA2:
            return _seven_zip_decompress(data)
    except Exception as exc:
        raise ValueError(f"failed to decode payload with codec {CODEC_NAMES.get(codec, codec)}: {exc}") from exc
    raise ValueError(f"unknown codec: {codec}")


def _quick_estimate(data: bytes) -> int:
    """Cheap ranking estimate for two-stage candidate selection."""
    return len(zlib.compress(data, 1))


def compress_block(
    raw_block: bytes,
    cfg: Config,
    selection: str = "fast",
    fast_candidates: int = 1,
    min_gain_pct: float = 2.0,
) -> tuple[bytes, dict]:
    if selection not in ("full", "fast"):
        raise ValueError("selection must be 'full' or 'fast'")
    raw_len = len(raw_block)
    if raw_len > cfg.block_bytes:
        raise ValueError("block is larger than configured block size")
    crc = zlib.crc32(raw_block) & 0xFFFFFFFF
    padded = raw_block + b"\x00" * (cfg.block_bytes - raw_len)

    # Baseline: no three-dimensional filter, but still compressed by codecs.
    baseline_mode = MODE_NONE_FILTER
    baseline_codec = CODEC_STORE
    baseline_payload = raw_block
    for codec in cfg.codecs:
        payload = encode_payload(raw_block, codec)
        if len(payload) < len(baseline_payload):
            baseline_mode = MODE_NONE_FILTER
            baseline_codec = codec
            baseline_payload = payload

    best_mode = baseline_mode
    best_codec = baseline_codec
    best_payload = baseline_payload

    grid: Optional[np.ndarray] = None
    candidates: list[tuple[int, int, bytes]] = []

    for mode_name in cfg.modes:
        mode = MODE_VALUES[mode_name]
        if mode == MODE_NONE_FILTER:
            continue
        if grid is None:
            grid = bytes_to_grid(padded, cfg.unit, cfg.shape)
        if mode == MODE_DICT:
            transformed = encode_dict(grid, cfg.unit, cfg.cube_size)
            if transformed is None:
                continue
        else:
            axes = mode_axes(mode)
            arr = apply_xor_delta(grid, axes)
            transformed = grid_to_bytes(arr, cfg.unit)
        estimate = _quick_estimate(transformed) if selection == "fast" else 0
        candidates.append((estimate, mode, transformed))

    if selection == "fast" and candidates:
        candidates.sort(key=lambda item: item[0])
        candidates = candidates[:max(1, int(fast_candidates))]

    for _, mode, transformed in candidates:
        for codec in cfg.codecs:
            payload = encode_payload(transformed, codec)
            if len(payload) < len(best_payload):
                best_mode = mode
                best_codec = codec
                best_payload = payload

    # Only accept a transform when it beats the direct baseline by the
    # configured margin (2% by default).  This avoids spending CPU time on
    # negligible gains and matches the experimental threshold in the notes.
    if (
        best_mode != MODE_NONE_FILTER
        and min_gain_pct > 0
        and len(best_payload) > len(baseline_payload) * (1.0 - min_gain_pct / 100.0)
    ):
        best_mode = baseline_mode
        best_codec = baseline_codec
        best_payload = baseline_payload

    header = BLOCK_STRUCT.pack(
        best_mode,
        best_codec,
        raw_len,
        len(best_payload),
        crc,
    )
    info = {
        "mode": MODE_NAMES.get(best_mode, str(best_mode)),
        "codec": CODEC_NAMES.get(best_codec, str(best_codec)),
        "raw_len": raw_len,
        "payload_len": len(best_payload),
    }
    return header + best_payload, info


def decompress_block(
    mode: int,
    codec: int,
    raw_len: int,
    payload: bytes,
    cfg: Config,
) -> bytes:
    if raw_len < 0 or raw_len > cfg.block_bytes:
        raise ValueError("invalid raw block length")
    data = decode_payload(payload, codec)

    if mode == MODE_NONE_FILTER:
        block = data
    elif mode in (1, 2, 3, 4, 5, 6, 7):
        if len(data) != cfg.block_bytes:
            raise ValueError(
                f"transformed block should be {cfg.block_bytes} bytes, got {len(data)}"
            )
        grid = bytes_to_grid(data, cfg.unit, cfg.shape)
        grid = invert_xor_delta(grid, mode_axes(mode))
        block = grid_to_bytes(grid, cfg.unit)[:raw_len]
    elif mode == MODE_DICT:
        grid = decode_dict(data, cfg.unit, cfg.shape, cfg.cube_size)
        block = grid_to_bytes(grid, cfg.unit)[:raw_len]
    else:
        raise ValueError(f"unknown block mode: {mode}")

    if len(block) != raw_len:
        raise ValueError(f"decoded block length mismatch: {len(block)} != {raw_len}")
    return block


def write_header(
    f,
    cfg: Config,
    original_size: int,
    block_count: int,
    container_mode: int = CONTAINER_BLOCKS,
    whole_codec: int = CODEC_STORE,
    whole_crc: int = 0,
    whole_payload_len: int = 0,
) -> None:
    nx, ny, nz = cfg.shape
    f.write(
        HEADER_STRUCT_V2.pack(
            MAGIC,
            VERSION,
            container_mode,
            cfg.unit,
            nx,
            ny,
            nz,
            cfg.cube_size,
            cfg.block_bytes,
            original_size,
            block_count,
            whole_codec,
            whole_crc,
            whole_payload_len,
        )
    )


def read_header(f) -> dict:
    prefix = f.read(5)
    if len(prefix) != 5:
        raise ValueError("file is too short for an AT3D header")
    magic = prefix[:4]
    version = prefix[4]
    if magic != MAGIC:
        raise ValueError("bad AT3D magic")
    if version == 1:
        rest = f.read(HEADER_STRUCT_V1.size - 5)
        if len(rest) != HEADER_STRUCT_V1.size - 5:
            raise ValueError("file is too short for an AT3D v1 header")
        (
            magic,
            version,
            unit,
            nx,
            ny,
            nz,
            cube_size,
            block_bytes,
            original_size,
            block_count,
        ) = HEADER_STRUCT_V1.unpack(prefix + rest)
        container_mode = CONTAINER_BLOCKS
        whole_codec = CODEC_STORE
        whole_crc = 0
        whole_payload_len = 0
    elif version == 2:
        rest = f.read(HEADER_STRUCT_V2.size - 5)
        if len(rest) != HEADER_STRUCT_V2.size - 5:
            raise ValueError("file is too short for an AT3D v2 header")
        (
            magic,
            version,
            container_mode,
            unit,
            nx,
            ny,
            nz,
            cube_size,
            block_bytes,
            original_size,
            block_count,
            whole_codec,
            whole_crc,
            whole_payload_len,
        ) = HEADER_STRUCT_V2.unpack(prefix + rest)
    else:
        raise ValueError(f"unsupported AT3D version: {version}")
    if magic != MAGIC:
        raise ValueError("bad AT3D magic")
    if container_mode not in (CONTAINER_BLOCKS, CONTAINER_WHOLE):
        raise ValueError("bad container mode in header")
    if unit not in (UNIT_BYTE, UNIT_BIT):
        raise ValueError("bad unit in header")
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError("bad shape in header")
    if cube_size <= 0:
        raise ValueError("bad cube size in header")
    expected_block_bytes = computed_block_bytes(unit, (nx, ny, nz))
    if block_bytes != expected_block_bytes:
        raise ValueError("block size does not match shape/unit")
    if block_count < 0:
        raise ValueError("bad block count")
    if container_mode == CONTAINER_WHOLE:
        if block_count != 0:
            raise ValueError("whole-file container should have zero blocks")
        if whole_codec not in CODEC_NAMES:
            raise ValueError("bad whole-file codec in header")
    else:
        if original_size == 0:
            if block_count != 0:
                raise ValueError("empty file should have zero blocks")
        else:
            expected_blocks = (original_size + block_bytes - 1) // block_bytes
            if block_count != expected_blocks:
                raise ValueError("block count does not match original size")
    return {
        "version": version,
        "container_mode": container_mode,
        "unit": unit,
        "shape": (nx, ny, nz),
        "cube_size": cube_size,
        "block_bytes": block_bytes,
        "original_size": original_size,
        "block_count": block_count,
        "whole_codec": whole_codec,
        "whole_crc": whole_crc,
        "whole_payload_len": whole_payload_len,
    }


def compress_whole_file(data: bytes, cfg: Config) -> tuple[int, bytes]:
    codecs = list(dict.fromkeys(cfg.codecs))
    if data[:2] == b"MZ" and CODEC_LZMA_X86 not in codecs:
        codecs.append(CODEC_LZMA_X86)
    best_codec = CODEC_STORE
    best_payload = data
    for codec in codecs:
        if codec == CODEC_ZSTD and zstd is not None:
            levels = (3, 19) if len(data) <= 64 * 1024 * 1024 else (3,)
            for level in levels:
                payload = zstd.ZstdCompressor(level=level).compress(data)
                if len(payload) < len(best_payload):
                    best_codec = codec
                    best_payload = payload
        else:
            payload = encode_payload(data, codec)
            if len(payload) < len(best_payload):
                best_codec = codec
                best_payload = payload
    return best_codec, best_payload


def compress_file(
    input_path: str,
    output_path: str,
    cfg: Config,
    enable_whole: bool = True,
    whole_max_bytes: int = 512 * 1024 * 1024,
    selection: str = "fast",
    fast_candidates: int = 1,
    min_gain_pct: float = 2.0,
    jobs: int = 1,
) -> dict:
    validate_config(cfg)
    if selection not in ("full", "fast"):
        raise ValueError("selection must be 'full' or 'fast'")
    if jobs <= 0:
        jobs = min(4, os.cpu_count() or 1)
    original_size = os.path.getsize(input_path)
    block_bytes = cfg.block_bytes
    block_count = (original_size + block_bytes - 1) // block_bytes if original_size else 0
    whole_candidate: Optional[tuple[int, bytes, int]] = None
    if enable_whole and original_size <= whole_max_bytes:
        with open(input_path, "rb") as fin:
            whole_data = fin.read()
        if len(whole_data) != original_size:
            raise IOError("input changed while reading for whole-file candidate")
        whole_codec, whole_payload = compress_whole_file(whole_data, cfg)
        whole_candidate = (
            whole_codec,
            whole_payload,
            zlib.crc32(whole_data) & 0xFFFFFFFF,
        )

    mode_counts: dict[str, int] = {}
    codec_counts: dict[str, int] = {}
    block_infos: list[dict] = []

    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        write_header(
            fout,
            cfg,
            original_size,
            block_count,
            container_mode=CONTAINER_BLOCKS,
        )

        def read_block(index: int) -> bytes:
            raw = fin.read(block_bytes)
            expected = (
                block_bytes
                if index < block_count - 1
                else original_size - (block_count - 1) * block_bytes
            )
            if len(raw) != expected:
                raise IOError(
                    f"input changed while reading: block {index} had {len(raw)} bytes, "
                    f"expected {expected}"
                )
            return raw

        def record(index: int, encoded: bytes, info: dict) -> None:
            fout.write(encoded)
            mode_counts[info["mode"]] = mode_counts.get(info["mode"], 0) + 1
            codec_counts[info["codec"]] = codec_counts.get(info["codec"], 0) + 1
            info["index"] = index
            block_infos.append(info)

        if jobs <= 1:
            for index in range(block_count):
                raw = read_block(index)
                encoded, info = compress_block(
                    raw, cfg, selection, fast_candidates, min_gain_pct
                )
                record(index, encoded, info)
        else:
            pending: collections.deque = collections.deque()

            def receive_one() -> None:
                future_index, future = pending.popleft()
                encoded, info = future.result()
                record(future_index, encoded, info)

            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                for index in range(block_count):
                    raw = read_block(index)
                    future = pool.submit(
                        compress_block,
                        raw,
                        cfg,
                        selection,
                        fast_candidates,
                        min_gain_pct,
                    )
                    pending.append((index, future))
                    if len(pending) >= jobs * 2:
                        receive_one()
                while pending:
                    receive_one()

    packed_size = os.path.getsize(output_path)
    stats = {
        "input": input_path,
        "output": output_path,
        "original_bytes": original_size,
        "packed_bytes": packed_size,
        "ratio": (original_size / packed_size) if packed_size else 0.0,
        "saved_pct": (100.0 * (1 - packed_size / original_size)) if original_size else 0.0,
        "container": "blocks",
        "blocks": block_count,
        "block_bytes": block_bytes,
        "selection": selection,
        "fast_candidates": fast_candidates,
        "min_gain_pct": min_gain_pct,
        "jobs": jobs,
        "modes": mode_counts,
        "codecs": codec_counts,
        "block_infos": block_infos,
    }
    if whole_candidate is not None:
        whole_codec, whole_payload, whole_crc = whole_candidate
        whole_total = HEADER_STRUCT_V2.size + len(whole_payload)
        if whole_total < packed_size:
            with open(output_path, "wb") as fout:
                write_header(
                    fout,
                    cfg,
                    original_size,
                    0,
                    container_mode=CONTAINER_WHOLE,
                    whole_codec=whole_codec,
                    whole_crc=whole_crc,
                    whole_payload_len=len(whole_payload),
                )
                fout.write(whole_payload)
            stats.update(
                {
                    "packed_bytes": whole_total,
                    "ratio": (original_size / whole_total) if whole_total else 0.0,
                    "saved_pct": (100.0 * (1 - whole_total / original_size)) if original_size else 0.0,
                    "container": "whole",
                    "blocks": 0,
                    "modes": {"WHOLE": 1},
                    "codecs": {CODEC_NAMES.get(whole_codec, str(whole_codec)): 1},
                    "block_infos": [],
                }
            )
    return stats


def decompress_file(input_path: str, output_path: str) -> dict:
    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        header = read_header(fin)
        cfg = Config(
            unit=header["unit"],
            shape=header["shape"],
            cube_size=header["cube_size"],
            modes=(),
            codecs=(),
        )
        if header["container_mode"] == CONTAINER_WHOLE:
            payload = fin.read(header["whole_payload_len"])
            if len(payload) != header["whole_payload_len"]:
                raise ValueError("whole-file payload is truncated")
            data = decode_payload(payload, header["whole_codec"])
            if len(data) != header["original_size"]:
                raise ValueError(
                    f"decoded size mismatch: {len(data)} != {header['original_size']}"
                )
            actual_crc = zlib.crc32(data) & 0xFFFFFFFF
            if actual_crc != header["whole_crc"]:
                raise ValueError(
                    f"whole-file CRC mismatch (expected {header['whole_crc']:08x}, "
                    f"got {actual_crc:08x})"
                )
            fout.write(data)
            return {
                "input": input_path,
                "output": output_path,
                "decoded_bytes": len(data),
                "blocks": 0,
                "container": "whole",
            }
        total = 0
        for index in range(header["block_count"]):
            raw = fin.read(BLOCK_STRUCT.size)
            if len(raw) != BLOCK_STRUCT.size:
                raise ValueError(f"block {index}: truncated block header")
            mode, codec, raw_len, payload_len, crc = BLOCK_STRUCT.unpack(raw)
            payload = fin.read(payload_len)
            if len(payload) != payload_len:
                raise ValueError(f"block {index}: truncated payload")
            block = decompress_block(mode, codec, raw_len, payload, cfg)
            actual_crc = zlib.crc32(block) & 0xFFFFFFFF
            if actual_crc != crc:
                raise ValueError(
                    f"block {index}: CRC mismatch (expected {crc:08x}, got {actual_crc:08x})"
                )
            fout.write(block)
            total += len(block)
        if total != header["original_size"]:
            raise ValueError(
                f"decoded size mismatch: {total} != {header['original_size']}"
            )
    return {
        "input": input_path,
        "output": output_path,
        "decoded_bytes": total,
        "blocks": header["block_count"],
        "container": "blocks",
    }
def compress_file_resumable(
    input_path: str,
    output_path: str,
    cfg: Config,
    selection: str = "fast",
    fast_candidates: int = 1,
    min_gain_pct: float = 2.0,
    max_new_blocks: Optional[int] = None,
) -> dict:
    """Blockwise compressor with a durable .part checkpoint and resume.

    The whole-file candidate is intentionally not used here. On a crash the
    output is left as output_path + '.part'; a later call scans and keeps only
    complete blocks, truncates any partial tail, and continues from there.
    """
    validate_config(cfg)
    if selection not in ("full", "fast"):
        raise ValueError("selection must be 'full' or 'fast'")
    original_size = os.path.getsize(input_path)
    block_bytes = cfg.block_bytes
    block_count = (original_size + block_bytes - 1) // block_bytes if original_size else 0
    part_path = output_path + ".part"
    data_start = HEADER_STRUCT_V2.size
    completed = 0
    if os.path.exists(part_path):
        try:
            with open(part_path, "rb") as pf:
                hdr = read_header(pf)
                if not (
                    hdr["container_mode"] == CONTAINER_BLOCKS
                    and hdr["unit"] == cfg.unit
                    and hdr["shape"] == tuple(cfg.shape)
                    and hdr["cube_size"] == cfg.cube_size
                    and hdr["block_bytes"] == block_bytes
                    and hdr["original_size"] == original_size
                    and hdr["block_count"] == block_count
                ):
                    raise ValueError("partial header does not match current job")
                data_start = pf.tell()
                valid_end = data_start
                while completed < block_count:
                    bh = pf.read(BLOCK_STRUCT.size)
                    if len(bh) != BLOCK_STRUCT.size:
                        break
                    _mode, _codec, _raw_len, payload_len, _crc = BLOCK_STRUCT.unpack(bh)
                    payload = pf.read(payload_len)
                    if len(payload) != payload_len:
                        break
                    valid_end += BLOCK_STRUCT.size + payload_len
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
            write_header(
                pf,
                cfg,
                original_size,
                block_count,
                container_mode=CONTAINER_BLOCKS,
            )
    resumed_from = completed
    mode_counts: dict[str, int] = {}
    codec_counts: dict[str, int] = {}
    new_blocks = 0
    with open(input_path, "rb") as fin, open(part_path, "r+b") as pf:
        fin.seek(completed * block_bytes)
        pf.seek(0, os.SEEK_END)
        while completed < block_count:
            if max_new_blocks is not None and new_blocks >= max_new_blocks:
                break
            raw = fin.read(block_bytes)
            expected = (
                block_bytes
                if completed < block_count - 1
                else original_size - (block_count - 1) * block_bytes
            )
            if len(raw) != expected:
                raise IOError("input changed while reading")
            encoded, info = compress_block(
                raw, cfg, selection, fast_candidates, min_gain_pct
            )
            pf.write(encoded)
            pf.flush()
            mode_counts[info["mode"]] = mode_counts.get(info["mode"], 0) + 1
            codec_counts[info["codec"]] = codec_counts.get(info["codec"], 0) + 1
            completed += 1
            new_blocks += 1
    complete = completed == block_count
    if complete:
        os.replace(part_path, output_path)
        packed_size = os.path.getsize(output_path)
    else:
        packed_size = os.path.getsize(part_path)
    return {
        "input": input_path,
        "output": output_path,
        "partial_path": part_path,
        "original_bytes": original_size,
        "packed_bytes": packed_size,
        "container": "blocks",
        "blocks": completed,
        "total_blocks": block_count,
        "resumed_from_blocks": resumed_from,
        "complete": complete,
        "modes": mode_counts,
        "codecs": codec_counts,
    }


def info_file(path: str) -> dict:
    with open(path, "rb") as fin:
        header = read_header(fin)
        if header["container_mode"] == CONTAINER_WHOLE:
            return {
                "file": path,
                "container": "whole",
                "unit": "bit" if header["unit"] == UNIT_BIT else "byte",
                "shape": list(header["shape"]),
                "cube_size": header["cube_size"],
                "block_bytes": header["block_bytes"],
                "original_bytes": header["original_size"],
                "file_bytes": os.path.getsize(path),
                "blocks": 0,
                "whole_codec": CODEC_NAMES.get(header["whole_codec"], str(header["whole_codec"])),
                "whole_payload_bytes": header["whole_payload_len"],
                "mode_counts": {"WHOLE": 1},
                "codec_counts": {
                    CODEC_NAMES.get(header["whole_codec"], str(header["whole_codec"])): 1
                },
                "payload_bytes": header["whole_payload_len"],
            }
        mode_counts: dict[str, int] = {}
        codec_counts: dict[str, int] = {}
        total_payload = 0
        for index in range(header["block_count"]):
            raw = fin.read(BLOCK_STRUCT.size)
            if len(raw) != BLOCK_STRUCT.size:
                raise ValueError(f"block {index}: truncated block header")
            mode, codec, raw_len, payload_len, crc = BLOCK_STRUCT.unpack(raw)
            total_payload += payload_len
            mode_counts[MODE_NAMES.get(mode, str(mode))] = (
                mode_counts.get(MODE_NAMES.get(mode, str(mode)), 0) + 1
            )
            codec_counts[CODEC_NAMES.get(codec, str(codec))] = (
                codec_counts.get(CODEC_NAMES.get(codec, str(codec)), 0) + 1
            )
            fin.seek(payload_len, os.SEEK_CUR)
    return {
        "file": path,
        "container": "blocks",
        "unit": "bit" if header["unit"] == UNIT_BIT else "byte",
        "shape": list(header["shape"]),
        "cube_size": header["cube_size"],
        "block_bytes": header["block_bytes"],
        "original_bytes": header["original_size"],
        "file_bytes": os.path.getsize(path),
        "blocks": header["block_count"],
        "mode_counts": mode_counts,
        "codec_counts": codec_counts,
        "payload_bytes": total_payload,
    }


def parse_shape(text: Optional[str], unit: int) -> tuple[int, int, int]:
    if text is None:
        return (64, 64, 64) if unit == UNIT_BYTE else (128, 128, 128)
    parts = [p for p in text.replace("X", "x").replace("x", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("shape must be NX,NY,NZ")
    shape = tuple(int(p) for p in parts)
    if any(v <= 0 for v in shape):
        raise argparse.ArgumentTypeError("shape dimensions must be positive")
    return shape  # type: ignore[return-value]


def parse_modes(text: str) -> tuple[str, ...]:
    if text.strip().lower() == "all":
        return tuple(MODE_NAMES[value] for value in sorted(MODE_NAMES))
    names = tuple(p.strip().lower() for p in text.split(",") if p.strip())
    bad = [n for n in names if n not in MODE_VALUES]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown modes: {', '.join(bad)}")
    canonical = [MODE_NAMES[MODE_VALUES[name]] for name in names]
    return tuple(dict.fromkeys(canonical))


def parse_codecs(text: str) -> tuple[int, ...]:
    if text.strip().lower() == "auto":
        return DEFAULT_CODECS
    names = tuple(p.strip().lower() for p in text.split(",") if p.strip())
    bad = [n for n in names if n not in CODEC_IDS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown codecs: {', '.join(bad)}")
    return tuple(dict.fromkeys(CODEC_IDS[n] for n in names))


def build_config(args) -> Config:
    unit = UNIT_BYTE if args.unit == "byte" else UNIT_BIT
    shape = parse_shape(args.shape, unit)
    modes = parse_modes(args.modes)
    codecs = parse_codecs(args.codecs)
    profile = getattr(args, "profile", "archive")
    if profile not in AT3D_PROFILE_CODECS:
        raise ValueError(f"unknown profile: {profile}")
    allowed = set(AT3D_PROFILE_CODECS[profile])
    codecs = tuple(c for c in codecs if c in allowed) or (CODEC_STORE,)
    return Config(
        unit=unit,
        shape=shape,
        cube_size=args.cube_size,
        modes=modes,
        codecs=codecs,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="AT3D prototype: adaptive 3-D block lossless compression"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_compress = sub.add_parser("compress", help="compress a file")
    p_compress.add_argument("input")
    p_compress.add_argument("output")
    p_compress.add_argument("--unit", choices=("byte", "bit"), default="byte")
    p_compress.add_argument(
        "--shape",
        default=None,
        help="NX,NY,NZ in units (default: 64,64,64 byte or 128,128,128 bit)",
    )
    p_compress.add_argument("--cube-size", type=int, default=8)
    p_compress.add_argument(
        "--modes",
        default=",".join(DEFAULT_MODES),
        help="comma-separated: NONE_FILTER,XOR_X,XOR_Y,XOR_Z,XOR_XY,XOR_XZ,XOR_YZ,XOR_XYZ,DICT_3D,all",
    )
    p_compress.add_argument(
        "--codecs",
        default="auto",
        help="auto or comma-separated: STORE,zlib,lzma,bz2,lzma_x86,zstd",
    )
    p_compress.add_argument(
        "--profile",
        choices=("fast", "balanced", "archive"),
        default="archive",
        help="limit encoder candidates: fast (store/zstd/zlib), balanced (+lzma), archive (all)",
    )
    p_compress.add_argument(
        "--no-whole-file",
        action="store_true",
        help="disable the container-level whole-file baseline candidate",
    )
    p_compress.add_argument(
        "--whole-max-mb",
        type=float,
        default=512.0,
        help="only try whole-file candidate for files up to this size (default 512 MiB)",
    )
    p_compress.add_argument(
        "--selection",
        choices=("fast", "full"),
        default="fast",
        help="candidate selection: fast=quick estimate top candidates, full=try everything",
    )
    p_compress.add_argument(
        "--fast-candidates",
        type=int,
        default=1,
        help="number of non-baseline transforms kept by fast selection (default 1)",
    )
    p_compress.add_argument(
        "--min-gain-pct",
        type=float,
        default=2.0,
        help="accept a transform only if it beats baseline by this percent (default 2.0)",
    )
    p_compress.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="number of block worker threads (default 1; 0 = auto up to 4)",
    )
    p_compress.add_argument(
        "--resume",
        action="store_true",
        help="use output.part checkpoint and resume completed blocks after interruption",
    )
    p_compress.add_argument("--json", action="store_true", help="print stats as JSON")

    p_decompress = sub.add_parser("decompress", help="decompress an AT3D file")
    p_decompress.add_argument("input")
    p_decompress.add_argument("output")

    p_info = sub.add_parser("info", help="show header/block statistics")
    p_info.add_argument("input")
    p_info.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    try:
        if args.command == "compress":
            if os.path.abspath(args.input) == os.path.abspath(args.output):
                raise ValueError("input and output must be different files")
            cfg = build_config(args)
            if args.resume:
                stats = compress_file_resumable(
                    args.input,
                    args.output,
                    cfg,
                    selection=args.selection,
                    fast_candidates=args.fast_candidates,
                    min_gain_pct=args.min_gain_pct,
                )
            else:
                stats = compress_file(
                    args.input,
                    args.output,
                    cfg,
                    enable_whole=not args.no_whole_file,
                    whole_max_bytes=int(args.whole_max_mb * 1024 * 1024),
                    selection=args.selection,
                    fast_candidates=args.fast_candidates,
                    min_gain_pct=args.min_gain_pct,
                    jobs=args.jobs,
                )
            if args.json:
                print(json.dumps(stats, ensure_ascii=False, indent=2))
            else:
                print(
                    f"OK  {stats['original_bytes']} -> {stats['packed_bytes']} bytes  "
                    f"container={stats['container']}  blocks={stats['blocks']}  "
                    f"modes={stats['modes']}  codecs={stats['codecs']}"
                )
        elif args.command == "decompress":
            stats = decompress_file(args.input, args.output)
            print(
                f"OK  decoded {stats['decoded_bytes']} bytes  "
                f"blocks={stats['blocks']}"
            )
        elif args.command == "info":
            info = info_file(args.input)
            if args.json:
                print(json.dumps(info, ensure_ascii=False, indent=2))
            else:
                print(json.dumps(info, ensure_ascii=False, indent=2))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
