# S3D V1 Format Specification

Status: frozen working specification for the 1.0 engineering line.

## 1. Scope

S3D V1 stores one 3-D typed numeric array as a lossless compressed blob.
The outer header records everything needed to decode the payload without
external metadata. A separate chunked stream container (`S3S1`, section 9)
stores multiple S3D V1 blobs for large or resumable volumes.

All multi-byte integers in headers, metadata, and numeric payloads are
little-endian. The only exception is codec payloads that define their own
container format (zlib, xz/LZMA, bzip2, Zstandard, Blosc2, and 7-Zip).

## 2. Data model

`shape = (NX, NY, NZ)`.

The raw byte order is C order `(z, x, y)`: `z` is the outermost axis, `x` the
middle axis, and `y` the fastest-changing axis. A stream with the given
shape contains exactly `NX * NY * NZ * itemsize(dtype)` bytes.

The payload is decoded to the original bytes; no implicit normalization,
scaling, type conversion, or point reordering is allowed.

## 3. S3D V1 header

The fixed header is 40 bytes, packed as:

```text
"<4sBBBBIIIQQI"
```

| Offset | Size | Type | Field | Meaning |
|---:|---:|---|---|---|
| 0 | 4 | bytes | magic | `S3D1` (`0x31 0x44 0x33 0x53`) |
| 4 | 1 | uint8 | version | `1` for this specification |
| 5 | 1 | uint8 | dtype_code | dtype table in section 4 |
| 6 | 1 | uint8 | transform | transform table in section 5 |
| 7 | 1 | uint8 | codec | codec table in section 6 |
| 8 | 4 | uint32 | nx | `NX` |
| 12 | 4 | uint32 | ny | `NY` |
| 16 | 4 | uint32 | nz | `NZ` |
| 20 | 8 | uint64 | original_bytes | `NX*NY*NZ*itemsize` |
| 28 | 8 | uint64 | payload_len | compressed payload byte length |
| 36 | 4 | uint32 | crc32 | CRC-32 of the original raw bytes |

The file length is exactly `40 + payload_len`. A reader must reject:

- unknown magic or version;
- unknown dtype, transform, or codec IDs;
- zero shape dimensions;
- `original_bytes` inconsistent with shape and dtype;
- truncated or trailing bytes;
- CRC mismatch after decoding.

`crc32` is zlib CRC-32 (`zlib.crc32(raw) & 0xffffffff`) over the original
bytes, not over the transformed or compressed payload.

## 4. Dtype codes

| Code | Name | Byte width | Raw representation |
|---:|---|---:|---|
| 0 | bool | 1 | numpy bool byte (`0`/`1`) |
| 1 | uint8 | 1 | unsigned integer |
| 2 | int16 | 2 | signed two's complement |
| 3 | uint16 | 2 | unsigned integer |
| 4 | int32 | 4 | signed two's complement |
| 5 | uint32 | 4 | unsigned integer |
| 6 | int64 | 8 | signed two's complement |
| 7 | uint64 | 8 | unsigned integer |
| 8 | float32 | 4 | IEEE-754 binary32 bit pattern |
| 9 | float64 | 8 | IEEE-754 binary64 bit pattern |

Float payloads are preserved bit-for-bit, including signed zero, infinities,
NaN payloads, and signaling/quiet NaN bit patterns. No float arithmetic is
performed by S3D transforms or by the decoder.

## 5. Transform IDs

| ID | Name | Meaning |
|---:|---|---|
| 0 | `NONE` | payload is the raw byte sequence |
| 1 | `BYTE_SHUFFLE` | byte-plane transpose per element |
| 2 | `BITSHUFFLE` | bit-plane transpose per element |
| 3 | `LORENZO_3D` | reversible 3-D Lorenzo residual |
| 4 | `SPARSE` | sparse index/value list |

The transform is applied to the raw array before codec compression; the
decoder performs the inverse after decompression.

### 5.1 BYTE_SHUFFLE

For item size `E`, interpret the bytes as `N` rows of `E` bytes. Output is
the transpose: all byte 0 of every element, then all byte 1, and so on.
For `E = 1` the transform is the identity.

### 5.2 BITSHUFFLE

For item size `E`, unpack each element byte into 8 little-endian bits,
forming a matrix of `N` rows and `E*8` bit columns. Transpose that matrix
and pack the transposed bits back into bytes with little-endian bit order.
The inverse is the transpose of the bit matrix.

### 5.3 LORENZO_3D

Valid only for signed/unsigned integer types whose item size is 1, 2, or 4
bytes. Let `P` be the 3-D Lorenzo prediction using zero padding outside the
volume:

```text
P[z,x,y] =
    a[z,x-1,y] + a[z,x,y-1] + a[z-1,x,y]
  - a[z,x-1,y-1] - a[z-1,x-1,y] - a[z-1,x,y-1]
  + a[z-1,x-1,y-1]
```

with each out-of-range term treated as zero. Residual is
`a[z,x,y] - P[z,x,y]`, stored in signed little-endian width:

```text
input itemsize 1 -> residual int16
input itemsize 2 -> residual int32
input itemsize 4 -> residual int64
```

The residual byte order follows the data model: C order `(z, x, y)` with
`z` outermost and `y` fastest. Its dimensions are the physical array
dimensions `(NZ, NX, NY)` even though the header stores `(NX, NY, NZ)`.

The inverse reconstructs in `z`, then `x`, then `y` order using the same
prediction. Inputs are interpreted as integer values in the listed width;
float types are not valid for this transform.

### 5.4 SPARSE

Flat index is the C-order index in `(z,x,y)`. Format:

```text
uint32 count
varint delta_0, varint delta_1, ..., varint delta_(count-1)
[count values in original dtype, little-endian, unless dtype is bool]
```

`delta_0 = index_0`; `delta_k = index_k - index_(k-1)` for `k > 0`.
Indices are strictly increasing and identify nonzero elements. Varints use
7-bit groups with the high bit set on all but the final byte. For `bool`
no value section follows; those indices represent `true`. For other dtypes
the values section contains the nonzero values in the same order.

## 6. Codec IDs

| ID | Name | Payload |
|---:|---|---|
| 0 | `STORE` | raw transformed bytes |
| 1 | `zlib` | a zlib stream |
| 2 | `lzma` | an xz stream (Python `lzma` default FORMAT_XZ) |
| 3 | `bz2` | a bzip2 stream |
| 4 | `lzma_x86` | xz stream with x86 BCJ + LZMA2 filters |
| 5 | `zstd` | a Zstandard frame |
| 6 | `blosc2` | a Blosc2 frame; its internal filter is self-described |
| 7 | `7z_lzma2` | a 7-Zip archive containing one payload file |

The codec is chosen by the encoder; the decoder must use the ID in the
header. Unknown codec IDs are errors. `blosc2` and `7z_lzma2` are optional
native backends and must fail cleanly if their runtime is unavailable.

## 7. Encoding profiles

Profiles are selection policies, not separate file formats:

- `fast`: one native Blosc2 shuffle+Zstd candidate; outer transform `NONE`.
- `balanced`: native Blosc2 shuffle and bitshuffle candidates; choose smaller.
- `archive`: cheap transform ranking (NONE, byte shuffle, sparse when
  genuinely sparse), then multithreaded 7-Zip LZMA2.
- `archive_max`: exhaustive legacy transform/codec candidate search.

The selected profile is not stored; the header already identifies the final
transform and codec.

## 8. Compatibility rules

1. The byte layout of version 1 is frozen.
2. Version 1 readers must accept every valid V1 combination in this
   specification; they must reject unknown IDs and malformed headers.
3. Adding a new transform or codec ID requires a documented format revision
   and a test-vector update. Existing IDs must never change meaning.
4. Future format versions should be additive where possible; a V1 decoder
   should continue to read V1 files unchanged.
5. Any change to dtype byte order, transform semantics, CRC coverage, or
   payload framing requires a new version number.

## 9. Chunked stream container (`S3S1`, experimental extension)

The stream container splits along `z`. It is not part of the S3D V1 single
volume header, but its chunks are complete S3D V1 blobs.

Header, 34 bytes:

```text
"<4sBBIIIIQI"
```

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | magic `S3S1` |
| 4 | 1 | version `1` |
| 5 | 1 | dtype_code |
| 6 | 4 | nx |
| 10 | 4 | ny |
| 14 | 4 | nz |
| 18 | 4 | chunk_z |
| 22 | 8 | original_bytes |
| 30 | 4 | chunk_count |

`chunk_count = ceil(NZ / chunk_z)`. Each chunk is encoded as
`uint32 blob_len` followed by one complete S3D V1 blob. Chunks are stored
in increasing `z` order; the last chunk may have fewer than `chunk_z`
layers. A `.part` file is not a specified format and may be discarded on
crash.

## 10. Required test vectors and decoder checks

At minimum, a conforming decoder must be tested with:

- every dtype and every valid transform/codec combination;
- byte, bit, and sparse boundary cases;
- shapes that are not multiples of chunk size;
- signed zero, NaN payloads, infinities, and arbitrary float bit patterns;
- truncated headers, bad magic/version/IDs, malformed sparse indices, bad
  CRC, and invalid payload lengths;
- both little-endian and simulated cross-endian byte interpretation.
