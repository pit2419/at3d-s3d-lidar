#!/usr/bin/env python3
"""Numcodecs/Zarr codec wrapper around the S3D structured 3-D codec."""

from __future__ import annotations

from typing import Any

import numpy as np
from numcodecs.abc import Codec
from numcodecs.registry import register_codec

import at3d as at
import structured_engine as s3d


class S3DCodec(Codec):
    codec_id = "s3d"

    def __init__(
        self,
        dtype: str = "float32",
        shape: tuple[int, ...] | list[int] = (8, 8, 8),
        transforms: tuple[str, ...] | list[str] | None = None,
        codecs: tuple[str, ...] | list[str] | None = None,
        selection: str = "fast",
        fast_candidates: int = 2,
        profile: str = "fast",
    ):
        self.dtype = str(dtype)
        self.shape = tuple(int(x) for x in shape)
        if transforms is None:
            transforms = tuple(s3d.TRANSFORM_NAMES.values())
        if codecs is None:
            codecs = ("zlib", "lzma", "zstd")
        self.transforms = tuple(transforms)
        self.codecs = tuple(codecs)
        self.selection = selection
        self.fast_candidates = int(fast_candidates)
        self.profile = profile

    def _transform_ids(self):
        return tuple(s3d.TRANSFORM_VALUES[str(x).upper()] for x in self.transforms)

    def _codec_ids(self):
        return tuple(at.CODEC_IDS[str(x).lower()] for x in self.codecs)

    def encode(self, buf: Any) -> bytes:
        raw = memoryview(buf).cast("B").tobytes()
        blob, _ = s3d.compress_raw(
            raw,
            self.dtype,
            self.shape,
            self._transform_ids(),
            self._codec_ids(),
            selection=self.selection,
            fast_candidates=self.fast_candidates,
            profile=self.profile,
        )
        return blob

    def decode(self, buf: Any, out: Any = None) -> Any:
        blob = memoryview(buf).cast("B").tobytes()
        raw, _ = s3d.decompress_raw(blob)
        if out is not None:
            view = memoryview(out).cast("B")
            if len(view) < len(raw):
                raise ValueError("output buffer is too small")
            view[: len(raw)] = raw
            return out
        return raw

    def get_config(self) -> dict[str, Any]:
        return {
            "id": self.codec_id,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "transforms": list(self.transforms),
            "codecs": list(self.codecs),
            "selection": self.selection,
            "fast_candidates": self.fast_candidates,
            "profile": self.profile,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "S3DCodec":
        return cls(
            dtype=config["dtype"],
            shape=tuple(config["shape"]),
            transforms=tuple(config["transforms"]),
            codecs=tuple(config["codecs"]),
            selection=config.get("selection", "fast"),
            fast_candidates=int(config.get("fast_candidates", 2)),
            profile=config.get("profile", "fast"),
        )


register_codec(S3DCodec)
