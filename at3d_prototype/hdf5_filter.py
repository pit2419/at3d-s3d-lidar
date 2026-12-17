#!/usr/bin/env python3
"""Python helper for the native S3D HDF5 filter plugin.

The plugin DLL implements the fast/balanced Blosc2 backend as a real HDF5
chunk filter.  HDF5 stores the filter id 32001 and the cd_values
``(element_size, mode)`` where mode 0=SHUFFLE and 1=BITSHUFFLE.
"""

from __future__ import annotations

import ctypes
import os
from typing import Any

HDF5_S3D_FILTER_ID = 32001
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN_DLL = os.path.join(ROOT, "tools", "hdf5_plugin", "s3d_hdf5_filter.dll")


def register_plugin() -> None:
    """Load and register the compiled plugin in the current process."""
    import blosc2  # noqa: F401  (ensures libblosc2.dll is discoverable)
    import h5py

    if h5py.h5z.filter_avail(HDF5_S3D_FILTER_ID):
        return
    # h5py's wheel bundles hdf5.dll; the plugin also imports libblosc2.dll.
    blosc_dir = os.path.dirname(blosc2.__file__)
    for dll_dir in (
        os.path.dirname(PLUGIN_DLL),
        blosc_dir,
        os.path.join(blosc_dir, "lib"),
        os.path.dirname(h5py.__file__),
    ):
        try:
            os.add_dll_directory(dll_dir)
        except (AttributeError, FileNotFoundError):
            pass
    plugin = ctypes.CDLL(PLUGIN_DLL)
    plugin.H5PLget_plugin_info.restype = ctypes.c_void_p
    h5py.h5z.register_filter(plugin.H5PLget_plugin_info())


def compression_opts(dtype: Any, mode: str = "fast") -> tuple[int, int]:
    if mode not in ("fast", "balanced"):
        raise ValueError("native HDF5 filter supports only fast and balanced modes")
    import numpy as np

    return int(np.dtype(dtype).itemsize), (1 if mode == "balanced" else 0)


def create_dataset(
    group: Any,
    name: str,
    data: Any,
    *,
    chunks: tuple[int, ...] | None = None,
    mode: str = "fast",
) -> Any:
    """Create an HDF5 dataset using the S3D native filter."""
    register_plugin()
    if chunks is None:
        chunks = data.shape
    return group.create_dataset(
        name,
        data=data,
        chunks=chunks,
        compression=HDF5_S3D_FILTER_ID,
        compression_opts=compression_opts(data.dtype, mode),
    )
