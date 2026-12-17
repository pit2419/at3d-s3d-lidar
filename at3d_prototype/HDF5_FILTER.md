# Native HDF5 S3D Filter

File filter ID: `32001`.

The initial native plugin implements the S3D fast/balanced Blosc2 backend
directly inside HDF5's chunk pipeline. The filter's `cd_values` are:

```text
cd_values[0] = element size in bytes
cd_values[1] = 0 for SHUFFLE, 1 for BITSHUFFLE
```

The plugin source is `hdf5_s3d_filter.c`; the compiled Windows DLL is
`tools/hdf5_plugin/s3d_hdf5_filter.dll`. `hdf5_filter.py` registers the DLL
with h5py and creates filtered datasets.

Build prerequisites on Windows:

- HDF5 2.0.0 public headers (configured `H5pubconf.h`);
- Blosc2 headers and import library;
- MinGW-w64 gcc/dlltool.

The plugin uses `H5allocate_memory`/`H5free_memory` and Blosc2's
`blosc2_compress_ctx`/`blosc2_decompress`/`blosc2_cbuffer_sizes`.

This plugin covers native fast/balanced HDF5 chunks. Archive/archive_max
remain available through the application-level chunk wrapper
`hdf5_s3d.py`; a native archive filter is future work.
