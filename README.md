# AT3D / S3D / LiDAR

This repository contains the full development work behind three related
lossless compression engines:

- **AT3D** — general-purpose file/block compressor: byte/bit 3-D grid,
  XOR directions, 3-D repeated-cube dictionary, multiple codecs, whole-file
  candidate and block streaming.
- **S3D** — structured 3-D numerical array compressor: Byte Shuffle,
  Bitshuffle, 3-D Lorenzo, sparse coding, four profiles, HDF5/Zarr adapters,
  independent decoder and native HDF5 filter source.
- **LiDAR** — point-cloud field-split engine for KITTI/Ouster/nuScenes,
  per-field float32 XOR and fast/balanced/archive profiles.

The focused S3D-only repository is:
<https://github.com/pit2419/s3d-lossless>.

Project page: <https://pit2419.github.io/s3d-lossless/>  
Benchmarks: <https://github.com/pit2419/s3d-lossless/blob/main/BENCHMARKS.md>

## Layout

```text
at3d_prototype/  source code, tests, benchmarks and reports
real_3d_data/    dataset notes (large datasets are not committed)
```

Large datasets and downloaded tools are deliberately excluded. The
reproducible dataset notes are in
[`real_3d_data/README.md`](real_3d_data/README.md).

## Quick start

```bash
git clone https://github.com/pit2419/at3d-s3d-lidar.git
cd at3d-s3d-lidar
python -m pip install numpy zstandard lz4 blosc2 h5py zarr numcodecs numba blake3 psutil
cd at3d_prototype
python test_at3d.py
python test_structured.py
python test_public_api.py
```

If you are only interested in the S3D compressor, start with the focused
repository <https://github.com/pit2419/s3d-lossless>; this repository is for
the complete AT3D/S3D/LiDAR research and comparison work.

The S3D public API is described in
[`at3d_prototype/s3d.py`](at3d_prototype/s3d.py); the S3D V1 format is in
[`at3d_prototype/S3D_FORMAT_V1.md`](at3d_prototype/S3D_FORMAT_V1.md).

## Current state

The code is research/engineering Beta. S3D has the most complete validation;
AT3D is a generic baseline; LiDAR has preliminary comparisons against LASzip
and G-PCC/TMC13. See the detailed README in `at3d_prototype/` for all
measurements and limitations.

## License

Apache-2.0. Third-party libraries and tools remain under their own licenses.
