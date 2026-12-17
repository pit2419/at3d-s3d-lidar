#!/usr/bin/env python3
"""Collect environment facts used by the S3D cross-platform test matrix."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    deps = {}
    for name in (
        "numpy",
        "zstandard",
        "lz4",
        "blosc2",
        "h5py",
        "zarr",
        "numcodecs",
        "numba",
        "blake3",
        "psutil",
    ):
        deps[name] = importlib.util.find_spec(name) is not None
    sys.path.insert(0, os.path.join(ROOT, "at3d_prototype"))
    import at3d
    import hdf5_filter
    native_filter = False
    try:
        hdf5_filter.register_plugin()
        native_filter = True
    except Exception:
        pass
    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "system": platform.system(),
        "python": sys.version.split()[0],
        "byteorder": sys.byteorder,
        "cpu_count": os.cpu_count(),
        "dependencies": deps,
        "seven_zip_available": at3d.seven_zip_available(),
        "hdf5_native_filter_available": native_filter,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    with open(os.path.join(ROOT, "at3d_prototype", "platform_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
