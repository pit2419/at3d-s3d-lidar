# LiDAR Professional Comparison Summary

This is the independent LiDAR track; it is not part of S3D's numeric-volume
container.

## KITTI odometry, 52 frames

- Input: 52 KITTI Velodyne float32 `(x, y, z, intensity)` frames,
  `102,250,400` bytes, all sequences 00–10.
- Our `lidar_engine` archive: `55,018,828` bytes.
- LASzip exact mode (float32 XYZI preserved in LAS extra dimensions):
  `60,071,157` bytes. Our archive is about 8.4% smaller.
- LASzip standard quantized mode: `27,162,308` bytes, but this is lossy
  (1e-4 m coordinate quantization and uint16 intensity).
- G-PCC/TMC13 reference with original-float PLY quantized at 1 mm and
  uint16 reflectance: `29,833,268` bytes; this is a lossy reference, not a
  bit-exact comparison.
- Same-quantization experiment: both methods operate on integer XYZ at
  1 mm and uint16 reflectance. G-PCC: `29,824,548` bytes; S3D field-wise
  method: `23,801,664` bytes (about 20.2% smaller). G-PCC may reorder points;
  our method preserves the original point order. This is one TMC13
  configuration, not a claim about every G-PCC preset.

## Additional sensors

- Ouster OS2-32 (147-frame public recording, 14 extracted point clouds):
  per-field adaptive `3,704,644` bytes vs AoS best `4,129,932` bytes
  (about 10.3% smaller) and SoA `3,815,536` bytes (about 2.9% smaller).
- nuScenes `LIDAR_TOP` (10 frames from the public QA-mini Arrow shard):
  AoS best `3,723,252`; SoA `3,636,604`; per-field `3,652,516`. Field
  splitting beats AoS by about 1.9%, but per-field is 0.44% larger than
  plain SoA on this sample.

## What is still needed

LASzip and one G-PCC/TMC13 configuration are now covered, but the LiDAR
engine still needs more sensors, more TMC13 configurations, and a formal
independent point-cloud benchmark before it can be called industry-ready.
