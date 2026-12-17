# Real 3-D data used for testing

The `.npy` arrays in this directory were downloaded through `skimage.data`
(scikit-image) on 2026-12-17.

- `brain.npy`: `skimage.data.brain()` — subset of the University of North
  Carolina Volume Rendering Test Data Set (10 × 256 × 256 uint16).
  Full dataset: https://graphics.stanford.edu/data/voldata/
- `cells3d.npy`: `skimage.data.cells3d()` — 3-D fluorescence microscopy
  volume of cells from the Allen Institute for Cell Science
  (60 × 2 × 256 × 256 uint16, z, channel, y, x).
- `kidney.npy`: `skimage.data.kidney()` — mouse kidney tissue confocal
  fluorescence volume (16 × 512 × 512 × 3 uint16), acquired by Genevieve
  Buckley at Monash Micro Imaging in 2018 (CC0 per scikit-image docs).
- `extra/sub-04_inplaneT2.nii.gz`, `extra/sub-04_T1w.nii.gz`,
  `extra/sub-control17_T1w.nii.gz`: OpenMind MRI dataset
  (MIC-DKFZ/OpenMind on Hugging Face), downloaded from the public
  `OpenMind/ds000007/sub-04/anat` and
  `OpenMind/ds000171/sub-control17/anat` paths.
- `extra/modelnet20.npz`, `extra/modelnet32.npz`: ModelNet voxel grids
  (20³ and 32³), from the npfl138 course dataset mirror:
  https://ufal.mff.cuni.cz/~straka/courses/npfl138/2425/datasets/modelnet{20,32}.npz
- `lidar/kitti_odometry_*.bin`: 52 KITTI odometry Velodyne scans
  (all sequences 00–10), extracted remotely from the public
  HuggingFace mirror `sangramrout/velodyne` (`data_odometry_velodyne.zip`).
  Each file is KITTI float32 format `(N, 4)` = `(x, y, z, intensity)`.
- `ouster/1-to-SW.pcap`, `1-to-SW.json` and `ouster_frames/*`: Ouster OS2-32
  sample recording from Zenodo record 17775238 (CC BY 4.0):
  https://zenodo.org/records/17775238
  `ouster_extract.py` converts it to range/reflectivity arrays and float32
  point-cloud `.bin` files.
- `extra/nuscenes-qa-mini-00000.arrow`: one public shard of the
  `KevinNotSmile/nuscenes-qa-mini` dataset on Hugging Face; its `LIDAR_TOP`
  column was used for the third-sensor check (nuScenes/Velodyne 32-line data).

Source references:
- https://scikit-image.org/docs/0.25.x/auto_examples/data/plot_3d.html
- https://scikit-image.org/docs/0.21.x/api/skimage.data.html

The arrays were saved as `.npy` for reproducible testing. The original
files are cached by scikit-image under the user's cache directory.
