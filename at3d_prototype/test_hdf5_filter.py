#!/usr/bin/env python3
"""Tests for the native HDF5 S3D filter plugin."""

from __future__ import annotations

import os
import tempfile
import unittest

import h5py
import numpy as np

import hdf5_filter


class TestHDF5Filter(unittest.TestCase):
    @unittest.skipUnless(
        os.path.exists(hdf5_filter.PLUGIN_DLL), "native HDF5 plugin not built"
    )
    def test_native_hdf5_filter_roundtrip(self):
        hdf5_filter.register_plugin()
        self.assertTrue(h5py.h5z.filter_avail(hdf5_filter.HDF5_S3D_FILTER_ID))
        arr = np.arange(16 * 16 * 16, dtype=np.float32).reshape(16, 16, 16)
        for mode in ("fast", "balanced"):
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, "s3d.h5")
                with h5py.File(path, "w") as f:
                    hdf5_filter.create_dataset(
                        f, "volume", arr, chunks=(8, 8, 8), mode=mode
                    )
                with h5py.File(path, "r") as f:
                    self.assertIn("volume", f)
                    np.testing.assert_array_equal(f["volume"][:], arr)
                self.assertLess(os.path.getsize(path), arr.nbytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
