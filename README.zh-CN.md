# AT3D / S3D / LiDAR

这个仓库保存三个相关无损压缩引擎的完整研发内容：

- **AT3D**：通用文件/区块压缩器，按字节或比特组成三维网格，支持
  XOR、重复立方体字典、多编码器、整文件候选和块流式处理；
- **S3D**：三维数值数组专用压缩器，支持 Byte Shuffle、Bitshuffle、
  三维 Lorenzo、Sparse、四档速度/压缩率、HDF5/Zarr 适配、独立解码器
  和原生 HDF5 过滤器源码；
- **LiDAR**：针对 KITTI/Ouster/nuScenes 点云的字段拆分、逐字段
  float32 XOR 和 fast/balanced/archive 三档。

只包含 S3D 的独立仓库：
<https://github.com/pit2419/s3d-lossless>。

## 目录

```text
at3d_prototype/  源码、测试、基准脚本和结果
real_3d_data/    数据说明（大体积数据不提交）
```

大体积数据和下载的工具不放进仓库；数据来源见
[`real_3d_data/README.md`](real_3d_data/README.md)。

## 当前状态

这是研究/工程 Beta。S3D 的验证最完整；AT3D 主要作为通用基线；LiDAR 已经
完成 LASzip 精确模式、G-PCC/TMC13 同量化对照和多传感器实验。更详细的
数字和限制见 `at3d_prototype/README.md`。

## 许可证

Apache-2.0；第三方库和工具遵循各自许可证。
