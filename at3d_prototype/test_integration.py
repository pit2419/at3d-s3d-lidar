#!/usr/bin/env python3
"""HDF5 and Zarr/OME-Zarr integration tests for S3D."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import zarr

import hdf5_s3d
from s3d_zarr_codec import S3DCodec


class TestIntegration(unittest.TestCase):
    def test_hdf5_roundtrip_with_edge_chunks(self):
        rng = np.random.default_rng(201)
        a = rng.normal(size=(10, 12, 14)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "s3d.h5")
            hdf5_s3d.write_hdf5(
                path,
                a,
                chunk_shape=(4, 4, 4),
                transforms=("NONE", "BYTE_SHUFFLE", "BITSHUFFLE"),
                codecs=("zlib", "lzma", "zstd"),
            )
            b = hdf5_s3d.read_hdf5(path)
            np.testing.assert_array_equal(a, b)

    def test_zarr_v2_s3d_codec_roundtrip(self):
        rng = np.random.default_rng(202)
        a = rng.normal(size=(16, 16, 16)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            store = os.path.join(td, "s3d.zarr")
            codec = S3DCodec(
                dtype="float32",
                shape=(8, 8, 8),
                transforms=("NONE", "BYTE_SHUFFLE", "BITSHUFFLE"),
                codecs=("zlib", "lzma", "zstd"),
            )
            z = zarr.create(
                shape=a.shape,
                chunks=(8, 8, 8),
                dtype=a.dtype,
                compressor=codec,
                zarr_format=2,
                store=store,
            )
            z[:] = a
            z2 = zarr.open(store)
            np.testing.assert_array_equal(a, z2[:])

    def test_ome_zarr_style_multiscales_group(self):
        rng = np.random.default_rng(203)
        a = rng.normal(size=(8, 8, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            store = os.path.join(td, "ome.zarr")
            root = zarr.open_group(store, mode="w", zarr_format=2)
            root.attrs["multiscales"] = [
                {
                    "version": "0.4",
                    "name": "s3d-test",
                    "axes": [
                        {"name": "z", "type": "space"},
                        {"name": "y", "type": "space"},
                        {"name": "x", "type": "space"},
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [1.0, 1.0, 1.0]}
                            ],
                        }
                    ],
                }
            ]
            arr = root.create_array(
                "0",
                shape=a.shape,
                chunks=(8, 8, 8),
                dtype=a.dtype,
                compressor=S3DCodec(
                    dtype="float32",
                    shape=(8, 8, 8),
                    transforms=("NONE", "BYTE_SHUFFLE", "BITSHUFFLE"),
                    codecs=("zlib", "lzma", "zstd"),
                ),
            )
            arr[:] = a
            root2 = zarr.open_group(store)
            np.testing.assert_array_equal(a, root2["0"][:])
            self.assertIn("multiscales", root2.attrs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
